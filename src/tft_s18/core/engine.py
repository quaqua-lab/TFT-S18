"""Headless TFT Set 18 main game engine with full 65-champ roster, 36 augments, and 35 wisps (incl. Polymorph)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .combat import CombatResolver, TickCombatResolver
from .economy import EconomyRules
from .pool import SharedPool
from .traits import active_blossom_tier, board_slots_used, compute_trait_counts, max_wisps_per_round
from .types import (
    Action,
    ActionType,
    CombatResult,
    GameState,
    Phase,
    PlayerState,
    UnitDef,
    UnitInstance,
)

AUGMENT_ROUNDS = {(2, 1), (3, 2), (4, 2)}
CAROUSEL_ROUNDS = {(1, 1), (2, 4), (3, 4), (4, 4), (5, 4)}
PVE_ROUNDS = {(1, 2), (1, 3), (1, 4), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7)}


class TFTGameEngine:
    def __init__(
        self,
        config_path: str | Path,
        seed: int = 42,
        combat_resolver: CombatResolver | None = None,
        record_replay: bool = False,
    ) -> None:
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.avatar_origins: list[str] = list(
            self.config.get(
                "avatar_origins",
                ["Blackthorn", "Blossom", "Coven", "Elderwood", "Fae", "Inferno", "Lunar", "Primal", "Solar"],
            )
        )
        self.unit_defs: dict[str, UnitDef] = {
            c["id"]: UnitDef(
                id=c["id"],
                name=c["name"],
                cost=c["cost"],
                traits=tuple(c["traits"]),
                hp=float(c["hp"]),
                ad=float(c["ad"]),
                ap=float(c["ap"]),
                armor=float(c["armor"]),
                mr=float(c["mr"]),
                attack_speed=float(c["as"]),
                attack_range=int(c["range"]),
                max_mana=float(c["max_mana"]),
                start_mana=float(c["start_mana"]),
                skill_type=c["skill_type"],
                skill_power=float(c["skill_power"]),
                skill_radius=int(c["skill_radius"]),
                skill_damage_type=str(c.get("skill_damage_type", "magic")),
                team_slots=int(c.get("team_slots", 1)),
                extra_trait_counts=dict(c.get("extra_trait_counts", {})),
                is_avatar=bool(c.get("is_avatar", False)),
            )
            for c in self.config["champions"]
        }
        self.item_defs: dict[str, dict[str, Any]] = self.config["items"]
        self.recipes: dict[tuple[str, str], str] = {}
        self.completed_ids: list[str] = []
        self.emblem_ids: list[str] = []
        for iid, idef in self.item_defs.items():
            itype = idef.get("type")
            if itype == "completed" and "recipe" in idef:
                a, b = sorted(idef["recipe"])
                self.recipes[(a, b)] = iid
                self.completed_ids.append(iid)
            elif itype == "emblem":
                self.emblem_ids.append(iid)

        self.component_ids = [
            iid for iid, idef in self.item_defs.items() if idef.get("type") == "component"
        ]
        self.augments = list(self.config["augments"])
        self.wisps = list(self.config["wisps"])

        self.pool = SharedPool(
            champ_costs={cid: u.cost for cid, u in self.unit_defs.items()},
            pool_sizes=self.config["pool_sizes"],
            shop_odds=self.config["shop_odds"],
        )
        self.economy = EconomyRules(self.config["xp_to_level"])
        self.combat: CombatResolver = combat_resolver or TickCombatResolver(
            unit_defs=self.unit_defs,
            trait_defs=self.config["traits"],
            item_defs=self.item_defs,
            tick_dt=0.25,
        )

        self.record_replay = record_replay
        self.replay_log: list[dict[str, Any]] = []
        self._next_uid = 1
        self.rng = random.Random(seed)
        self.state = GameState()
        self.last_combats: list[tuple[int, int, CombatResult]] = []
        self.reset(seed)

    def reset(self, seed: int | None = None) -> GameState:
        if seed is not None:
            self.rng = random.Random(seed)
        self.pool.reset()
        self._next_uid = 1
        self.replay_log.clear()
        self.last_combats.clear()

        players = [PlayerState(player_id=i, hp=100, gold=2, level=3) for i in range(8)]
        self.state = GameState(stage=1, round_in_stage=1, phase=Phase.CAROUSEL, players=players)
        self._setup_carousel()
        return self.state

    def player_trait_counts(self, p: PlayerState) -> dict[str, int]:
        return compute_trait_counts(p.board, self.unit_defs, self.item_defs)

    def player_slots_used(self, p: PlayerState) -> int:
        return board_slots_used(p.board, self.unit_defs)

    def can_buy_wisp(self, p: PlayerState) -> bool:
        wisp = p.active_wisp_offer
        if wisp is None or p.gold < wisp["cost"]:
            return False
        limit = max_wisps_per_round(self.player_trait_counts(p))
        return p.wisps_bought_this_round < limit

    def step(self, player_id: int, action: Action) -> bool:
        p = self.state.players[player_id]
        if not p.alive or self.state.phase == Phase.GAME_OVER:
            return False

        ok = False
        if self.state.phase == Phase.CAROUSEL and action.kind == ActionType.PICK_CAROUSEL:
            ok = self._handle_carousel_pick(p, action.arg1)
        elif self.state.phase == Phase.AUGMENT and action.kind in (
            ActionType.PICK_AUGMENT,
            ActionType.REROLL_AUGMENT,
        ):
            ok = self._handle_augment(p, action)
        elif self.state.phase == Phase.PLANNING:
            ok = self._handle_planning(p, action)

        if ok and self.record_replay:
            self.replay_log.append(
                {
                    "turn": self.state.turn_count,
                    "stage": f"{self.state.stage}-{self.state.round_in_stage}",
                    "phase": self.state.phase.value,
                    "player_id": player_id,
                    "action": [int(action.kind), action.arg1, action.arg2],
                }
            )

        if ok:
            self._maybe_advance_phase()
        return ok

    # ------------------------------------------------------------------
    # Pool-conserving unit grant & S18 Polymorph helpers
    # ------------------------------------------------------------------
    def _draw_by_exact_cost(self, cost: int, copies: int = 1) -> str | None:
        cands = [cid for cid in self.pool.by_cost.get(cost, []) if self.pool.counts[cid] >= copies]
        if not cands:
            return None
        cid = self.rng.choice(cands)
        self.pool.counts[cid] -= copies
        return cid

    def _grant_unit_from_pool(self, p: PlayerState, cid: str, star: int = 1) -> UnitInstance | None:
        copies = 3 ** (star - 1)
        inst = self._spawn_unit_instance(cid, p)
        inst.star = star
        if self._add_to_bench_or_board(p, inst):
            self._try_star_up(p, cid)
            return inst
        if star == 1 and self._can_merge_immediately(p, cid):
            self._try_star_up(p, cid, pending=inst)
            return inst
        # Refund if full so pool stays conserved
        p.gold += self.economy.sell_value(self.unit_defs[cid].cost, star)
        self.pool.return_copies(cid, copies)
        return None

    def _apply_polymorph(self, p: PlayerState, from_cost: int, to_cost: int, blossom_upgraded: bool) -> None:
        """Transform one owned unit of `from_cost` into a random unit of `to_cost` (pool-conserving)."""
        owned: list[UnitInstance] = [
            u for u in list(p.board.values()) + [x for x in p.bench if x is not None]
            if self.unit_defs[u.def_id].cost == from_cost
        ]
        if not owned:
            return
        target = max(owned, key=lambda u: u.star) if blossom_upgraded else self.rng.choice(owned)
        copies = 3 ** (target.star - 1)
        new_cid = self._draw_by_exact_cost(to_cost, copies=copies)
        if new_cid is None:
            return
        self.pool.return_copies(target.def_id, copies)
        target.def_id = new_cid
        if self.unit_defs[new_cid].is_avatar:
            target.avatar_origin = self.rng.choice(self.avatar_origins)
        self._try_star_up(p, new_cid)

    # ------------------------------------------------------------------
    # Carousel & Augment phases
    # ------------------------------------------------------------------
    def _setup_carousel(self) -> None:
        self.state.phase = Phase.CAROUSEL
        self.state.carousel_pool = []
        tier_lvl = min(9, self.state.stage + 2)
        for _ in range(9):
            cid = self.pool.draw_one(tier_lvl, self.rng)
            if cid is not None:
                item = self.rng.choice(self.component_ids)
                self.state.carousel_pool.append((cid, item))
        for p in self.state.players:
            p.planning_done = not p.alive

    def _handle_carousel_pick(self, p: PlayerState, idx: int) -> bool:
        if p.planning_done or not (0 <= idx < len(self.state.carousel_pool)):
            return False
        cid, item_id = self.state.carousel_pool.pop(idx)
        inst = self._spawn_unit_instance(cid, p)
        inst.items.append(item_id)
        if self._add_to_bench_or_board(p, inst):
            self._try_star_up(p, cid)
        elif self._can_merge_immediately(p, cid):
            self._try_star_up(p, cid, pending=inst)
        else:
            p.gold += self.unit_defs[cid].cost
            p.items.append(item_id)
            self.pool.return_copies(cid, 1)
        p.planning_done = True
        return True

    def _setup_augment_phase(self) -> None:
        self.state.phase = Phase.AUGMENT
        # Roll one lobby augment tier per augment round (silver / gold / prismatic)
        tier = self.rng.choices(["silver", "gold", "prismatic"], weights=[0.35, 0.45, 0.20], k=1)[0]
        tier_pool = [a for a in self.augments if a["tier"] == tier] or self.augments
        for p in self.state.players:
            if not p.alive:
                p.planning_done = True
                continue
            p.planning_done = False
            eligible = [a for a in tier_pool if a["id"] not in p.augments]
            pool_for_p = eligible if len(eligible) >= 3 else tier_pool
            k = min(3, len(pool_for_p))
            p.augment_offers = self.rng.sample(pool_for_p, k=k)

    def _handle_augment(self, p: PlayerState, action: Action) -> bool:
        if p.planning_done:
            return False
        if action.kind == ActionType.REROLL_AUGMENT:
            idx = action.arg1
            if 0 <= idx < len(p.augment_offers):
                tier = p.augment_offers[idx]["tier"]
                tier_pool = [a for a in self.augments if a["tier"] == tier] or self.augments
                excluded = set(p.augments) | {o["id"] for o in p.augment_offers}
                candidates = [a for a in tier_pool if a["id"] not in excluded]
                p.augment_offers[idx] = self.rng.choice(candidates or tier_pool)
                return True
            return False
        idx = action.arg1
        if not (0 <= idx < len(p.augment_offers)):
            return False
        aug = p.augment_offers[idx]
        p.augments.append(aug["id"])
        self._apply_augment_effect(p, aug["effect"])
        p.augment_offers.clear()
        p.planning_done = True
        return True

    def _apply_augment_effect(self, p: PlayerState, effect: str) -> None:
        if effect == "gold_8_xp_1":
            p.gold += 8
            self.economy.add_xp(p, 1)
        elif effect == "gold_12":
            p.gold += 12
        elif effect == "gold_12_xp_3":
            p.gold += 12
            self.economy.add_xp(p, 3)
        elif effect == "gold_22":
            p.gold += 22
        elif effect == "xp_8":
            self.economy.add_xp(p, 8)
        elif effect == "xp_16":
            self.economy.add_xp(p, 16)
        elif effect == "streak_4_gold_4":
            p.streak = max(4, p.streak)
            p.gold += 4
        elif effect == "team_hp_120":
            p.round_buffs["perm_hp"] = p.round_buffs.get("perm_hp", 0.0) + 120.0
        elif effect == "team_hp_140":
            p.round_buffs["perm_hp"] = p.round_buffs.get("perm_hp", 0.0) + 140.0
        elif effect == "team_hp_180":
            p.round_buffs["perm_hp"] = p.round_buffs.get("perm_hp", 0.0) + 180.0
        elif effect == "team_hp_360":
            p.round_buffs["perm_hp"] = p.round_buffs.get("perm_hp", 0.0) + 360.0
        elif effect == "team_ap_15":
            p.round_buffs["perm_ap"] = p.round_buffs.get("perm_ap", 0.0) + 15.0
        elif effect == "team_ad_18_ap_18":
            p.round_buffs["perm_ad"] = p.round_buffs.get("perm_ad", 0.0) + 18.0
            p.round_buffs["perm_ap"] = p.round_buffs.get("perm_ap", 0.0) + 18.0
        elif effect == "team_hp_280_ap_25":
            p.round_buffs["perm_hp"] = p.round_buffs.get("perm_hp", 0.0) + 280.0
            p.round_buffs["perm_ap"] = p.round_buffs.get("perm_ap", 0.0) + 25.0
        elif effect == "team_as_25pct":
            p.round_buffs["perm_as_pct"] = p.round_buffs.get("perm_as_pct", 0.0) + 0.25
        elif effect == "heal_hp_15":
            p.hp += 15
        elif effect == "heal_hp_25_gold_8":
            p.hp += 25
            p.gold += 8
        elif effect == "free_reroll_5":
            p.free_rerolls += 5
        elif effect == "grant_bow":
            p.items.append("recurve_bow")
        elif effect == "grant_bf":
            p.items.append("bf_sword")
        elif effect == "grant_4_belts":
            p.items.extend(["giant_belt"] * 4)
        elif effect == "grant_thieves_gloves":
            p.items.append("thieves_gloves")
        elif effect == "grant_2_thieves_gloves":
            p.items.extend(["thieves_gloves", "thieves_gloves"])
        elif effect == "grant_2_components":
            p.items.extend(self.rng.choice(self.component_ids) for _ in range(2))
        elif effect == "grant_3_components":
            p.items.extend(self.rng.choice(self.component_ids) for _ in range(3))
        elif effect == "grant_random_emblem" and self.emblem_ids:
            p.items.append(self.rng.choice(self.emblem_ids))
        elif effect.startswith("grant_") and effect.endswith("_emblem"):
            emblem_id = effect.removeprefix("grant_")
            if emblem_id in self.item_defs:
                p.items.append(emblem_id)
        elif effect == "grant_lux_shojin":
            if self.pool.counts.get("lux", 0) >= 1:
                self.pool.counts["lux"] -= 1
                self._grant_unit_from_pool(p, "lux", star=1)
            p.items.append("spear_of_shojin")
        elif effect == "grant_3star_1cost_gold9":
            cid = self._draw_by_exact_cost(1, copies=9)
            if cid is not None:
                self._grant_unit_from_pool(p, cid, star=3)
            p.gold += 9
        elif effect in ("grant_3_cost2", "grant_3_cost3"):
            cost = 2 if effect == "grant_3_cost2" else 3
            for _ in range(3):
                cid = self._draw_by_exact_cost(cost, copies=1)
                if cid is not None:
                    self._grant_unit_from_pool(p, cid, star=1)

    # ------------------------------------------------------------------
    # Planning phase, Shop & Wisps
    # ------------------------------------------------------------------
    def _start_planning_phase(self) -> None:
        self.state.phase = Phase.PLANNING
        self.state.turn_count += 1
        for p in self.state.players:
            if not p.alive:
                p.planning_done = True
                continue
            p.planning_done = False
            p.wisps_bought_this_round = 0
            p.round_buffs = {k: v for k, v in p.round_buffs.items() if k.startswith("perm_")}
            base = self.economy.base_income(self.state.stage, self.state.round_in_stage)
            interest = self.economy.interest(p.gold)
            streak = self.economy.streak_bonus(p.streak)
            p.gold += base + interest + streak
            self.economy.add_xp(p, 2)
            self._refresh_shop(p, free=True)

    def _refresh_shop(self, p: PlayerState, free: bool = False) -> bool:
        if not free:
            if p.free_rerolls > 0:
                p.free_rerolls -= 1
            elif p.gold >= 2:
                p.gold -= 2
            else:
                return False

        for cid in p.shop:
            if cid is not None:
                self.pool.return_copies(cid, 1)

        p.shop = [self.pool.draw_one(p.level, self.rng) for _ in range(5)]
        p.shops_seen += 1

        t_counts = self.player_trait_counts(p)
        blossom_tier = active_blossom_tier(t_counts)
        wisp_limit = max_wisps_per_round(t_counts)
        every_shop = blossom_tier >= 5

        p.active_wisp_offer = None
        if (
            self.state.stage >= 2
            and p.wisps_bought_this_round < wisp_limit
            and (every_shop or (p.shops_seen % 2 == 0))
        ):
            eligible = [w for w in self.wisps if w["min_stage"] <= self.state.stage]
            if self.state.stage >= 5 and (p.shops_seen % 4 == 0):
                combat_wisps = [w for w in eligible if w["category"] == "combat"]
                if combat_wisps:
                    eligible = combat_wisps
            if eligible:
                p.active_wisp_offer = self.rng.choice(eligible)
        return True

    def _handle_planning(self, p: PlayerState, action: Action) -> bool:
        if p.planning_done:
            return False

        kind = action.kind
        if kind == ActionType.END_PLANNING:
            p.active_wisp_offer = None
            self._auto_fill_board(p)
            p.planning_done = True
            return True

        if kind == ActionType.REROLL:
            return self._refresh_shop(p, free=False)

        if kind == ActionType.BUY_XP:
            if p.gold < 4 or p.level >= 10:
                return False
            p.gold -= 4
            self.economy.add_xp(p, 4)
            return True

        if kind == ActionType.BUY_SHOP:
            idx = action.arg1
            if not (0 <= idx < 5):
                return False
            if idx == 4 and p.active_wisp_offer is not None:
                return False
            cid = p.shop[idx]
            if cid is None:
                return False
            udef = self.unit_defs[cid]
            if p.gold < udef.cost:
                return False
            has_space = (None in p.bench) or (self.player_slots_used(p) + udef.team_slots <= p.level)
            can_merge = self._can_merge_immediately(p, cid)
            if not has_space and not can_merge:
                return False
            p.gold -= udef.cost
            p.shop[idx] = None
            inst = self._spawn_unit_instance(cid, p)
            if self._add_to_bench_or_board(p, inst):
                self._try_star_up(p, cid)
            else:
                self._try_star_up(p, cid, pending=inst)
            return True

        if kind == ActionType.BUY_WISP:
            if not self.can_buy_wisp(p):
                return False
            wisp = p.active_wisp_offer
            assert wisp is not None
            p.gold -= wisp["cost"]
            p.wisps_bought_this_round += 1
            blossom_tier = active_blossom_tier(self.player_trait_counts(p))
            self._apply_wisp_effect(p, wisp["effect"], blossom_tier)
            if blossom_tier >= 7:
                p.gold += 4
            p.active_wisp_offer = None
            return True

        if kind == ActionType.SELL_UNIT:
            return self._sell_unit(p, action.arg1, action.arg2)

        if kind == ActionType.MOVE_UNIT:
            return self._move_unit(p, action.arg1, action.arg2)

        if kind == ActionType.EQUIP_ITEM:
            return self._equip_item(p, action.arg1, action.arg2)

        if kind == ActionType.USE_REMOVER:
            return self._use_magnetic_remover(p, action.arg1)

        return False

    def _apply_wisp_effect(self, p: PlayerState, effect: str, blossom_tier: int) -> None:
        mult = 1.5 if blossom_tier >= 11 else (1.25 if blossom_tier >= 3 else 1.0)

        if effect == "gain_gold_2":
            p.gold += 2
        elif effect == "gain_gold_4":
            p.gold += 4
        elif effect == "gain_gold_7":
            p.gold += 7
        elif effect == "die_roll_gold":
            p.gold += self.rng.randint(1, 6)
        elif effect == "gain_xp_6":
            self.economy.add_xp(p, 6)
        elif effect == "gain_xp_10":
            self.economy.add_xp(p, 10)
        elif effect == "round_hp_160":
            p.round_buffs["hp"] = p.round_buffs.get("hp", 0.0) + 160.0 * mult
        elif effect == "round_hp_260":
            p.round_buffs["hp"] = p.round_buffs.get("hp", 0.0) + 260.0 * mult
        elif effect == "round_hp_400":
            p.round_buffs["hp"] = p.round_buffs.get("hp", 0.0) + 400.0 * mult
        elif effect == "round_as_15pct":
            p.round_buffs["as_pct"] = p.round_buffs.get("as_pct", 0.0) + 0.15 * mult
        elif effect == "round_as_25pct":
            p.round_buffs["as_pct"] = p.round_buffs.get("as_pct", 0.0) + 0.25 * mult
        elif effect == "round_ap_20":
            p.round_buffs["ap"] = p.round_buffs.get("ap", 0.0) + 20.0 * mult
        elif effect == "round_ap_35":
            p.round_buffs["ap"] = p.round_buffs.get("ap", 0.0) + 35.0 * mult
        elif effect == "round_hp_220_ap_20":
            p.round_buffs["hp"] = p.round_buffs.get("hp", 0.0) + 220.0 * mult
            p.round_buffs["ap"] = p.round_buffs.get("ap", 0.0) + 20.0 * mult
        elif effect == "round_baron_buff":
            p.round_buffs["hp"] = p.round_buffs.get("hp", 0.0) + 250.0 * mult
            p.round_buffs["ad"] = p.round_buffs.get("ad", 0.0) + 25.0 * mult
            p.round_buffs["ap"] = p.round_buffs.get("ap", 0.0) + 25.0 * mult
        elif effect == "free_reroll_2":
            p.free_rerolls += 2
        elif effect == "free_reroll_3":
            p.free_rerolls += 3
        elif effect == "free_reroll_4":
            p.free_rerolls += 4
        elif effect == "grant_component":
            p.items.append(self.rng.choice(self.component_ids))
        elif effect == "grant_completed_item" and self.completed_ids:
            p.items.append(self.rng.choice(self.completed_ids))
        elif effect == "risky_hp5_gold6":
            p.hp = max(1, p.hp - 5)
            p.gold += 6
        elif effect == "risky_hp6_xp10":
            p.hp = max(1, p.hp - 6)
            self.economy.add_xp(p, 10)
        elif effect == "risky_hp8_item":
            p.hp = max(1, p.hp - 8)
            p.items.append(self.rng.choice(self.component_ids))
        elif effect == "minor_polymorph":
            self._apply_polymorph(p, 1, 2, blossom_tier >= 3)
        elif effect == "polymorph":
            self._apply_polymorph(p, 2, 3, blossom_tier >= 3)
        elif effect == "major_polymorph":
            self._apply_polymorph(p, 4, 5, blossom_tier >= 3)
        elif effect == "grant_champ_2":
            cid = self._draw_by_exact_cost(2, copies=1)
            if cid:
                self._grant_unit_from_pool(p, cid, star=1)
        elif effect == "grant_champ_4":
            cid = self._draw_by_exact_cost(4, copies=1)
            if cid:
                self._grant_unit_from_pool(p, cid, star=1)
        elif effect == "grant_champ_5":
            cid = self._draw_by_exact_cost(5, copies=1)
            if cid:
                self._grant_unit_from_pool(p, cid, star=1)
        elif effect == "grant_2_cost4":
            for _ in range(2):
                cid = self._draw_by_exact_cost(4, copies=1)
                if cid:
                    self._grant_unit_from_pool(p, cid, star=1)
        elif effect == "grant_2star_1cost":
            cid = self._draw_by_exact_cost(1, copies=3)
            if cid:
                self._grant_unit_from_pool(p, cid, star=2)
        elif effect == "grant_2star_2cost":
            cid = self._draw_by_exact_cost(2, copies=3)
            if cid:
                self._grant_unit_from_pool(p, cid, star=2)
        elif effect == "grant_2star_3cost":
            cid = self._draw_by_exact_cost(3, copies=3)
            if cid:
                self._grant_unit_from_pool(p, cid, star=2)
        elif effect == "grant_rival":
            cid = self.rng.choice(["rengar", "khazix"])
            if self.pool.counts.get(cid, 0) >= 1:
                self.pool.counts[cid] -= 1
                self._grant_unit_from_pool(p, cid, star=1)

    # ------------------------------------------------------------------
    # Unit, bench, board, and combat progression
    # ------------------------------------------------------------------
    def _spawn_unit_instance(self, champ_id: str, p: PlayerState) -> UnitInstance:
        uid = self._next_uid
        self._next_uid += 1
        avatar_origin: str | None = None
        if self.unit_defs[champ_id].is_avatar:
            existing = next(
                (
                    u.avatar_origin
                    for u in list(p.board.values()) + [x for x in p.bench if x is not None]
                    if u.avatar_origin is not None
                ),
                None,
            )
            avatar_origin = existing or self.rng.choice(self.avatar_origins)
        return UnitInstance(uid=uid, def_id=champ_id, star=1, avatar_origin=avatar_origin)

    def _add_to_bench_or_board(self, p: PlayerState, inst: UnitInstance) -> bool:
        for i, slot in enumerate(p.bench):
            if slot is None:
                p.bench[i] = inst
                return True
        need = self.unit_defs[inst.def_id].team_slots
        if self.player_slots_used(p) + need <= p.level:
            for r in range(4):
                for c in range(7):
                    if (r, c) not in p.board:
                        p.board[(r, c)] = inst
                        return True
        return False

    def _can_merge_immediately(self, p: PlayerState, cid: str) -> bool:
        ones = sum(1 for u in p.bench if u and u.def_id == cid and u.star == 1)
        ones += sum(1 for u in p.board.values() if u.def_id == cid and u.star == 1)
        return ones >= 2

    def _try_star_up(
        self,
        p: PlayerState,
        cid: str,
        pending: UnitInstance | None = None,
    ) -> None:
        for star in (1, 2):
            board_matches = [
                ("board", pos, u)
                for pos, u in p.board.items()
                if u.def_id == cid and u.star == star
            ]
            bench_matches = [
                ("bench", idx, u)
                for idx, u in enumerate(p.bench)
                if u and u.def_id == cid and u.star == star
            ]
            combined: list[tuple[str, Any, UnitInstance]] = board_matches + bench_matches
            if pending is not None and pending.star == star:
                combined.append(("pending", None, pending))

            if len(combined) < 3:
                break

            _, _, keeper = combined[0]
            keeper.star += 1
            for loc, key, sacrificed in combined[1:3]:
                for item_id in sacrificed.items:
                    if self.can_equip_item(keeper, item_id, allow_combine=False):
                        keeper.items.append(item_id)
                    else:
                        p.items.append(item_id)
                if loc == "board":
                    del p.board[key]
                elif loc == "bench":
                    p.bench[key] = None
                elif loc == "pending":
                    pending = None

    def _sell_unit(self, p: PlayerState, location: int, slot_idx: int) -> bool:
        unit: UnitInstance | None = None
        if location == 0 and 0 <= slot_idx < 9:
            unit = p.bench[slot_idx]
            if unit is None:
                return False
            p.bench[slot_idx] = None
        elif location == 1 and 0 <= slot_idx < 28:
            pos = (slot_idx // 7, slot_idx % 7)
            unit = p.board.pop(pos, None)
            if unit is None:
                return False
        else:
            return False

        p.gold += self.economy.sell_value(self.unit_defs[unit.def_id].cost, unit.star)
        p.items.extend(unit.items)
        self.pool.return_copies(unit.def_id, 3 ** (unit.star - 1))
        return True

    def _move_unit(self, p: PlayerState, src: int, dst: int) -> bool:
        if src == dst or not (0 <= src < 37 and 0 <= dst < 37):
            return False
        src_u = self._get_slot(p, src)
        if src_u is None:
            return False
        dst_u = self._get_slot(p, dst)

        src_on_board = src >= 9
        dst_on_board = dst >= 9
        delta = 0
        if not src_on_board and dst_on_board:
            delta += self.unit_defs[src_u.def_id].team_slots
            if dst_u is not None:
                delta -= self.unit_defs[dst_u.def_id].team_slots
        elif src_on_board and not dst_on_board:
            delta -= self.unit_defs[src_u.def_id].team_slots
            if dst_u is not None:
                delta += self.unit_defs[dst_u.def_id].team_slots

        if self.player_slots_used(p) + delta > p.level:
            return False

        self._set_slot(p, dst, src_u)
        self._set_slot(p, src, dst_u)
        return True

    def can_equip_item(
        self,
        unit: UnitInstance,
        item_id: str,
        allow_combine: bool = True,
    ) -> bool:
        idef = self.item_defs.get(item_id)
        if idef is None:
            return False
        # Thief's Gloves occupies all 3 item slots exclusively
        if "thieves_gloves" in unit.items:
            return False
        if item_id == "thieves_gloves":
            return len(unit.items) == 0

        # Emblems cannot be equipped on a unit that already has that trait
        granted = idef.get("grants_trait")
        if granted:
            udef = self.unit_defs[unit.def_id]
            unit_traits = set(udef.traits)
            if udef.is_avatar and unit.avatar_origin:
                unit_traits.add(unit.avatar_origin)
            for held in unit.items:
                hg = self.item_defs.get(held, {}).get("grants_trait")
                if hg:
                    unit_traits.add(hg)
            if granted in unit_traits:
                return False

        if allow_combine and idef.get("type") == "component":
            for held in unit.items:
                if self.item_defs.get(held, {}).get("type") == "component":
                    recipe_key = tuple(sorted((held, item_id)))
                    crafted = self.recipes.get(recipe_key)
                    if crafted is not None:
                        if crafted == "thieves_gloves" and len(unit.items) > 1:
                            continue
                        return True

        return len(unit.items) < 3

    def _equip_item(self, p: PlayerState, item_idx: int, target_code: int) -> bool:
        if not (0 <= item_idx < len(p.items)):
            return False
        unit = self._get_slot(p, target_code)
        if unit is None:
            return False
        item_id = p.items[item_idx]
        if not self.can_equip_item(unit, item_id, allow_combine=True):
            return False

        if self.item_defs[item_id].get("type") == "component":
            for i, held in enumerate(unit.items):
                if self.item_defs[held].get("type") == "component":
                    recipe_key = tuple(sorted((held, item_id)))
                    crafted = self.recipes.get(recipe_key)
                    if crafted is not None:
                        if crafted == "thieves_gloves" and len(unit.items) > 1:
                            continue
                        unit.items[i] = crafted
                        p.items.pop(item_idx)
                        return True

        if len(unit.items) >= 3:
            return False
        unit.items.append(p.items.pop(item_idx))
        return True

    def _use_magnetic_remover(self, p: PlayerState, slot_code: int) -> bool:
        if p.magnetic_removers <= 0:
            return False
        unit = self._get_slot(p, slot_code)
        if unit is None or not unit.items:
            return False
        p.items.extend(unit.items)
        unit.items.clear()
        p.magnetic_removers -= 1
        return True

    @staticmethod
    def _get_slot(p: PlayerState, code: int) -> UnitInstance | None:
        if 0 <= code < 9:
            return p.bench[code]
        if 9 <= code < 37:
            idx = code - 9
            return p.board.get((idx // 7, idx % 7))
        return None

    @staticmethod
    def _set_slot(p: PlayerState, code: int, unit: UnitInstance | None) -> None:
        if 0 <= code < 9:
            p.bench[code] = unit
        elif 9 <= code < 37:
            idx = code - 9
            pos = (idx // 7, idx % 7)
            if unit is None:
                p.board.pop(pos, None)
            else:
                p.board[pos] = unit

    def _auto_fill_board(self, p: PlayerState) -> None:
        for i, u in enumerate(p.bench):
            if u is None:
                continue
            udef = self.unit_defs[u.def_id]
            need = udef.team_slots
            if self.player_slots_used(p) + need > p.level:
                continue
            if udef.attack_range <= 1:
                rows, cols = (0, 1, 2, 3), (3, 2, 4, 1, 5, 0, 6)
            elif udef.attack_range == 2:
                rows, cols = (1, 2, 0, 3), (2, 4, 1, 5, 3, 0, 6)
            else:
                rows, cols = (3, 2, 1, 0), (6, 0, 5, 1, 4, 2, 3)
            placed = False
            for r in rows:
                for c in cols:
                    if (r, c) not in p.board:
                        p.board[(r, c)] = u
                        p.bench[i] = None
                        placed = True
                        break
                if placed:
                    break

    def _maybe_advance_phase(self) -> None:
        if not all(p.planning_done for p in self.state.players if p.alive):
            return

        if self.state.phase == Phase.CAROUSEL:
            for cid, _ in self.state.carousel_pool:
                self.pool.return_copies(cid, 1)
            self.state.carousel_pool.clear()
            self._start_planning_phase()
        elif self.state.phase == Phase.AUGMENT:
            self._start_planning_phase()
        elif self.state.phase == Phase.PLANNING:
            self._resolve_combat_phase()

    def _resolve_combat_phase(self) -> None:
        self.state.phase = Phase.COMBAT
        self.last_combats.clear()
        alive = [p for p in self.state.players if p.alive]

        if (self.state.stage, self.state.round_in_stage) in PVE_ROUNDS:
            for p in alive:
                p.gold += 2
                p.items.append(self.rng.choice(self.component_ids))
                p.magnetic_removers += 1
        else:
            self.rng.shuffle(alive)
            pairs: list[tuple[PlayerState, PlayerState, bool]] = []
            for i in range(0, len(alive) - 1, 2):
                pairs.append((alive[i], alive[i + 1], False))
            if len(alive) % 2 == 1:
                ghost_opp = self.rng.choice(alive[:-1])
                pairs.append((alive[-1], ghost_opp, True))

            for pa, pb, is_ghost in pairs:
                buffs_a = self._merge_buffs(pa)
                buffs_b = self._merge_buffs(pb)
                res = self.combat.resolve(
                    pa.board, pb.board, buffs_a, buffs_b, self.state.stage, self.rng
                )
                self.last_combats.append((pa.player_id, pb.player_id, res))
                self._apply_combat_outcome(pa, res.winner == 0, res.damage_to_a)
                if not is_ghost:
                    self._apply_combat_outcome(pb, res.winner == 1, res.damage_to_b)

        remaining_alive = [p for p in self.state.players if p.alive]
        eliminated = [p for p in remaining_alive if p.hp <= 0]
        if eliminated:
            eliminated.sort(key=lambda p: p.hp)
            rank = len(remaining_alive)
            for p in eliminated:
                p.alive = False
                p.placement = rank
                rank -= 1
                self._return_player_units_to_pool(p)

        survivors = [p for p in self.state.players if p.alive]
        if len(survivors) <= 1 or self.state.stage >= 8:
            for idx, p in enumerate(sorted(survivors, key=lambda x: x.hp, reverse=True), start=1):
                p.placement = idx
            self.state.phase = Phase.GAME_OVER
            return

        self._advance_round_counter()

    @staticmethod
    def _merge_buffs(p: PlayerState) -> dict[str, float]:
        return {
            "hp": p.round_buffs.get("hp", 0.0) + p.round_buffs.get("perm_hp", 0.0),
            "ad": p.round_buffs.get("ad", 0.0) + p.round_buffs.get("perm_ad", 0.0),
            "ap": p.round_buffs.get("ap", 0.0) + p.round_buffs.get("perm_ap", 0.0),
            "as_pct": p.round_buffs.get("as_pct", 0.0) + p.round_buffs.get("perm_as_pct", 0.0),
        }

    @staticmethod
    def _apply_combat_outcome(p: PlayerState, won: bool, dmg_taken: int) -> None:
        if won:
            p.gold += 1
            p.streak = p.streak + 1 if p.streak > 0 else 1
        else:
            p.hp -= dmg_taken
            p.streak = p.streak - 1 if p.streak < 0 else -1

    def _return_player_units_to_pool(self, p: PlayerState) -> None:
        for u in list(p.board.values()):
            self.pool.return_copies(u.def_id, 3 ** (u.star - 1))
        p.board.clear()
        for i, u in enumerate(p.bench):
            if u is not None:
                self.pool.return_copies(u.def_id, 3 ** (u.star - 1))
                p.bench[i] = None
        for i, cid in enumerate(p.shop):
            if cid is not None:
                self.pool.return_copies(cid, 1)
                p.shop[i] = None

    def _advance_round_counter(self) -> None:
        max_round = 4 if self.state.stage == 1 else 7
        if self.state.round_in_stage < max_round:
            self.state.round_in_stage += 1
        else:
            self.state.stage += 1
            self.state.round_in_stage = 1

        key = (self.state.stage, self.state.round_in_stage)
        if key in CAROUSEL_ROUNDS:
            self._setup_carousel()
        elif key in AUGMENT_ROUNDS:
            self._setup_augment_phase()
        else:
            self._start_planning_phase()
