"""Rule-based opponent bots and full-featured TFT Set 18 Expert Policy for BC & evaluation."""

from __future__ import annotations

from typing import Optional
import numpy as np

from tft_s18.core.engine import TFTGameEngine
from tft_s18.core.types import Action, ActionType, Phase, PlayerState, UnitDef, UnitInstance
from .action_space import ActionCodec


# ---------------------------------------------------------------------------
# Item & Role Classification Tables (aligned with data/s18/sample_config.json)
# ---------------------------------------------------------------------------
_S_TIER_COMPONENTS = {"bf_sword", "recurve_bow", "needlessly_large_rod", "giant_belt", "tear"}

_ITEM_ROLE_PREFS: dict[str, set[str]] = {
    # AD / Attack Speed Carry items
    "deathblade": {"ad_carry", "fighter"},
    "giant_slayer": {"ad_carry", "ap_carry"},
    "infinity_edge": {"ad_carry", "fighter"},
    "last_whisper": {"ad_carry"},
    "red_buff": {"ad_carry", "ap_carry"},
    "guinsoo": {"ad_carry", "ap_carry"},
    "runaans_hurricane": {"ad_carry"},
    # AP / Mana Caster items
    "rabadons_deathcap": {"ap_carry"},
    "archangels_staff": {"ap_carry"},
    "jeweled_gauntlet": {"ap_carry"},
    "blue_buff": {"ap_carry"},
    "spear_of_shojin": {"ap_carry", "ad_carry"},
    "nashors_tooth": {"ap_carry"},
    "morellonomicon": {"ap_carry", "tank"},
    "statikk_shiv": {"ap_carry", "ad_carry"},
    "hextech_gunblade": {"ap_carry", "ad_carry"},
    "adaptive_helm": {"ap_carry", "tank"},
    # Fighter / Bruiser items
    "bloodthirster": {"fighter", "tank"},
    "titans_resolve": {"fighter", "tank"},
    "steraks_gage": {"fighter", "tank"},
    "edge_of_night": {"fighter", "ad_carry"},
    "hand_of_justice": {"fighter", "ad_carry", "ap_carry"},
    "quicksilver": {"fighter", "ad_carry"},
    "guardbreaker": {"ad_carry", "ap_carry", "fighter"},
    # Tank / Frontline items
    "warmog": {"tank", "fighter"},
    "gargoyle": {"tank"},
    "bramble_vest": {"tank"},
    "dragons_claw": {"tank"},
    "sunfire_cape": {"tank", "fighter"},
    "redemption": {"tank"},
    "steadfast_heart": {"tank"},
    "protectors_vow": {"tank"},
    "crownguard": {"tank", "ap_carry"},
    "ionic_spark": {"tank", "fighter"},
    "evenshroud": {"tank", "fighter"},
    # Flex
    "thieves_gloves": {"fighter", "tank", "ad_carry", "ap_carry"},
}

_COMPONENT_ROLE_PREFS: dict[str, set[str]] = {
    "bf_sword": {"ad_carry", "fighter"},
    "recurve_bow": {"ad_carry", "ap_carry"},
    "needlessly_large_rod": {"ap_carry"},
    "tear": {"ap_carry", "tank"},
    "chain_vest": {"tank", "fighter"},
    "negatron_cloak": {"tank", "fighter"},
    "giant_belt": {"tank", "fighter"},
    "sparring_gloves": {"ad_carry", "ap_carry", "fighter"},
}

_PURE_AD_ITEMS = {
    "deathblade", "infinity_edge", "last_whisper", "runaans_hurricane", "steraks_gage",
}
_PURE_AP_ITEMS = {
    "rabadons_deathcap", "archangels_staff", "jeweled_gauntlet", "blue_buff",
    "nashors_tooth", "morellonomicon", "statikk_shiv", "ionic_spark",
}

_CANON_AD_CARRIES = {
    "aphelios", "ashe", "caitlyn", "cinderling", "draven", "elder_dragon",
    "ezreal", "kayle", "mama_beak", "sivir", "tristana", "varus", "xayah", "yunara",
}
_CANON_AP_CARRIES = {
    "ahri", "alune", "azir", "cassiopeia", "karma", "kennen", "kogmaw",
    "leblanc", "lux", "morgana", "pebbles", "soraka", "teemo", "veigar", "zyra",
}
_CANON_FIGHTERS = {
    "akali", "camille", "khazix", "rengar", "masteryi", "warwick",
    "murkwolf", "brambleback", "nidalee", "hecarim", "sett", "vi", "reksai",
}

_UTILITY_GROUPS: dict[str, set[str]] = {
    "burn": {"sunfire_cape", "morellonomicon", "red_buff"},
    "sunder": {"last_whisper", "evenshroud"},
    "shred": {"ionic_spark", "statikk_shiv"},
}

_TANK_COMPLETED_ITEMS = {
    "warmog", "gargoyle", "bramble_vest", "dragons_claw", "sunfire_cape",
    "redemption", "steadfast_heart", "protectors_vow", "crownguard",
    "ionic_spark", "evenshroud", "adaptive_helm",
}
_CARRY_COMPLETED_ITEMS = {
    "deathblade", "giant_slayer", "infinity_edge", "last_whisper", "red_buff",
    "guinsoo", "runaans_hurricane", "rabadons_deathcap", "archangels_staff",
    "jeweled_gauntlet", "blue_buff", "spear_of_shojin", "nashors_tooth",
    "morellonomicon", "statikk_shiv", "hextech_gunblade", "guardbreaker",
}

_TANK_TRAITS = {"Vanguard", "Juggernaut", "Brawler", "Defender", "Monolith", "Old Growth"}
_AD_TRAITS = {"Hunter", "Rapidfire", "Executioner", "Ravager", "Apex Predator"}
_AP_TRAITS = {"Spellweaver", "Invoker", "Coven", "Blossom", "Avatar", "Summoner", "Attuned"}

_CREST_EFFECT_TO_TRAIT: dict[str, str] = {
    "grant_blossom_emblem": "Blossom",
    "grant_elderwood_emblem": "Elderwood",
    "grant_inferno_emblem": "Inferno",
    "grant_coven_emblem": "Coven",
    "grant_blackthorn_emblem": "Blackthorn",
    "grant_lunar_emblem": "Lunar",
}


class HeuristicBot:
    """Simple econ-and-level opponent bot using the unified Action protocol."""

    def __init__(self, econ_floor: int = 30) -> None:
        self.econ_floor = econ_floor

    def act_full_phase(self, engine: TFTGameEngine, player_id: int) -> None:
        state = engine.state
        p = state.players[player_id]
        if not p.alive or p.planning_done:
            return

        if state.phase == Phase.CAROUSEL:
            engine.step(player_id, Action(ActionType.PICK_CAROUSEL, 0))
            return

        if state.phase == Phase.AUGMENT:
            engine.step(player_id, Action(ActionType.PICK_AUGMENT, 0))
            return

        if state.phase == Phase.PLANNING:
            if engine.can_buy_wisp(p):
                engine.step(player_id, Action(ActionType.BUY_WISP))

            stage = state.stage
            on_board_ids = {u.def_id for u in p.board.values()}
            # Prune dead low-cost bench units that won't be deployed; keep 4-cost and 5-cost units
            for b_idx, bu in enumerate(list(p.bench)):
                if bu is None:
                    continue
                b_cost = engine.unit_defs[bu.def_id].cost
                if b_cost >= 4:
                    continue
                if bu.def_id in on_board_ids and bu.star == 1 and b_cost >= 2:
                    continue
                if (stage >= 3 and b_cost == 1) or (stage >= 4 and b_cost <= 2) or (stage >= 5 and b_cost <= 3 and bu.star == 1):
                    engine.step(player_id, Action(ActionType.SELL_UNIT, 0, b_idx))

            owned = {u.def_id for u in p.board.values()} | {
                u.def_id for u in p.bench if u is not None
            }
            def _hb_shop_key(i: int) -> tuple[int, int]:
                cid = p.shop[i]
                if cid is None:
                    return (9, 0)
                c = engine.unit_defs[cid].cost
                return (0 if c >= 4 else (1 if cid in owned else 2), -c)
            slot_order = sorted(range(5), key=_hb_shop_key)
            for idx in slot_order:
                cid = p.shop[idx]
                if cid is None:
                    continue
                c = engine.unit_defs[cid].cost
                empty_b = sum(1 for u in p.bench if u is None)
                need_board = engine.player_slots_used(p) < p.level
                # Skip dead low-cost buys in mid/late game unless upgrading an on-board unit or filling open board slot
                if not need_board and cid not in on_board_ids:
                    if (stage >= 3 and c == 1) or (stage >= 4 and c <= 2):
                        continue
                    if empty_b <= 2 and c <= 3:
                        continue
                engine.step(player_id, Action(ActionType.BUY_SHOP, idx))

            while p.gold >= self.econ_floor + 4 and p.level < 9:
                if not engine.step(player_id, Action(ActionType.BUY_XP)):
                    break

            for b_idx, unit in enumerate(p.bench):
                if unit is None:
                    continue
                udef = engine.unit_defs[unit.def_id]
                if engine.player_slots_used(p) + udef.team_slots > p.level:
                    continue
                rows = (0, 1, 2, 3) if udef.attack_range <= 1 else (3, 2, 1, 0)
                placed = False
                for r in rows:
                    for c in (3, 2, 4, 1, 5, 0, 6):
                        if (r, c) not in p.board:
                            engine.step(player_id, Action(ActionType.MOVE_UNIT, b_idx, 9 + r * 7 + c))
                            placed = True
                            break
                    if placed:
                        break

            # Swap weaker low-cost board unit if a clearly stronger bench unit is waiting
            for _ in range(2):
                if engine.player_slots_used(p) < p.level or not p.board:
                    break
                bench_units = [(b_idx, u) for b_idx, u in enumerate(p.bench) if u is not None]
                if not bench_units:
                    break
                best_b_idx, best_bu = max(
                    bench_units,
                    key=lambda kv: (kv[1].star * 2.2 + engine.unit_defs[kv[1].def_id].cost * 1.6),
                )
                worst_pos, worst_u = min(
                    p.board.items(),
                    key=lambda kv: (kv[1].star * 2.2 + engine.unit_defs[kv[1].def_id].cost * 1.6),
                )
                b_def = engine.unit_defs[best_bu.def_id]
                w_def = engine.unit_defs[worst_u.def_id]
                if worst_u.star >= 3:
                    break
                b_val = best_bu.star * 2.2 + b_def.cost * 1.6
                w_val = worst_u.star * 2.2 + w_def.cost * 1.6
                if b_val >= w_val + 1.4 and engine.player_slots_used(p) - w_def.team_slots + b_def.team_slots <= p.level:
                    r, c = worst_pos
                    engine.step(player_id, Action(ActionType.SELL_UNIT, 1, r * 7 + c))
                    rows = (0, 1, 2, 3) if b_def.attack_range <= 1 else (3, 2, 1, 0)
                    placed = False
                    for nr in rows:
                        for nc in (3, 2, 4, 1, 5, 0, 6):
                            if (nr, nc) not in p.board:
                                engine.step(player_id, Action(ActionType.MOVE_UNIT, best_b_idx, 9 + nr * 7 + nc))
                                placed = True
                                break
                        if placed:
                            break
                else:
                    break

            # Distribute ALL items across board units (prefer combining components & highest-value units)
            for _ in range(len(p.items) + 4):
                if not p.items or not p.board:
                    break
                item_id = p.items[0]
                is_comp = engine.item_defs.get(item_id, {}).get("type") == "component"
                candidates = sorted(
                    p.board.items(),
                    key=lambda kv: (
                        -(1 if (is_comp and any(engine.item_defs.get(x, {}).get("type") == "component" for x in kv[1].items)) else 0),
                        -(kv[1].star * 2 + engine.unit_defs[kv[1].def_id].cost),
                        len(kv[1].items),
                    ),
                )
                equipped = False
                for (r, c), _u in candidates:
                    if engine.step(player_id, Action(ActionType.EQUIP_ITEM, 0, 9 + r * 7 + c)):
                        equipped = True
                        break
                if not equipped:
                    break

            engine.step(player_id, Action(ActionType.END_PLANNING))


class EconExpertPolicy:
    """
    Comprehensive TFT Set 18 Expert Policy emitting exact Discrete(98) action IDs.

    Covers 8 integrated strategic dimensions beyond simple 50g interest:
      1. Trait Breakpoint & Board Synergy Valuation (frontline/backline balance, Lux Avatar, Elder Dragon 2-slot)
      2. Smart Carousel Selection (BiS component recipe fit + pair/upgrade + trait activation + cost)
      3. Stage- & Board-Aware Augment Selection + Augment Reroll (REROLL_AUG_START when offers are weak)
      4. Role-Matched BiS Item Slamming & Emblem Optimization (AD/AP/Tank/Fighter role matching + recipe lookup)
      5. Full S18 Wisp Intelligence (Blossom +4g refund, gold/XP EV, Polymorph targeting, Risky HP thresholds, Combat Wisps)
      6. Dynamic Board Optimization & Loop-Free Bench-to-Board Swaps (upgrade weak 1-star units safely)
      7. Tempo Leveling Intervals (2-1 Lv.4, 2-5 Lv.5, 3-2 Lv.6, 4-1 Lv.7, 4-2+ Lv.8, Stage 5+ Lv.9) & Streak Protection
      8. Interest-Threshold Bench Trimming & Pair-Density / Clutch Roll-Down Logic
    """

    def __init__(
        self,
        target_econ: int = 50,
        clutch_hp: int = 30,
        strategy: str = "fast8",
        focus_traits: tuple[str, ...] = (),
    ) -> None:
        self.target_econ = target_econ
        self.clutch_hp = clutch_hp
        self.strategy = strategy
        self.focus_traits: tuple[str, ...] = focus_traits
        # Per-round anti-oscillation memory keyed by (player_id, stage, round_in_stage)
        self._turn_key: Optional[tuple[int, int, int]] = None
        self._sold_from_board_ids: set[str] = set()
        self._board_swaps_this_round: int = 0

    def strategy_label(self) -> str:
        from tft_s18.data_zh import trait_zh
        base = {
            "fast8": "速8營運",
            "reroll_1cost": "1費賭三星",
            "reroll_2cost": "2費賭三星",
            "reroll_3cost": "3費賭三星",
            "vertical": "單羈絆純陣",
            "dual_trait": "雙羈絆體系",
        }.get(self.strategy, self.strategy)
        if self.focus_traits:
            return f"{base}({'/'.join(trait_zh(t) for t in self.focus_traits)})"
        return base

    def _focus_trait_bonus(
        self,
        udef: UnitDef,
        engine: Optional[TFTGameEngine] = None,
        p: Optional[PlayerState] = None,
    ) -> float:
        if not self.focus_traits:
            return 0.0
        tset = set(udef.traits)
        matched = [ft for ft in self.focus_traits if ft in tset]
        # Lux (Avatar) grants +2 to the highest/focus origin — huge value for vertical origin comps!
        if udef.is_avatar and self.strategy == "vertical" and engine is not None:
            for ft in self.focus_traits:
                if engine.config["traits"].get(ft, {}).get("type") == "origin":
                    return 24.0
        if not matched:
            return 0.0
        on_board_defs = {u.def_id for u in p.board.values()} if p is not None else set()
        is_new_unique = udef.id not in on_board_defs
        if self.strategy == "vertical":
            return (30.0 if is_new_unique else 18.0) * len(matched)
        if self.strategy == "dual_trait":
            # Dual-trait bridge unit carrying BOTH focus traits is maximum slot efficiency!
            if len(matched) >= 2:
                return 36.0 if is_new_unique else 26.0
            # Dynamically boost whichever of the 2 focus traits is currently lagging behind!
            if engine is not None and p is not None and len(self.focus_traits) >= 2:
                tc = engine.player_trait_counts(p)
                c0 = tc.get(self.focus_traits[0], 0)
                c1 = tc.get(self.focus_traits[1], 0)
                ft = matched[0]
                is_lagging = (ft == self.focus_traits[0] and c0 <= c1) or (ft == self.focus_traits[1] and c1 < c0)
                if is_lagging:
                    return 24.0 if is_new_unique else 15.0
                return 16.0 if is_new_unique else 11.0
            return 18.0 * len(matched)
        return 8.0 * len(matched)

    def _is_needed_focus_unit(self, engine: TFTGameEngine, p: PlayerState, udef: UnitDef) -> bool:
        """True when this unit belongs to a focus trait and is needed to hit/maintain vertical or dual-trait breakpoints."""
        if not self.focus_traits:
            return False
        if udef.is_avatar and self.strategy == "vertical":
            return any(engine.config["traits"].get(ft, {}).get("type") == "origin" for ft in self.focus_traits)
        tset = set(udef.traits)
        if not any(ft in tset for ft in self.focus_traits):
            return False
        on_board_defs = {u.def_id for u in p.board.values()}
        return udef.id not in on_board_defs or udef.cost >= 2

    def _target_reroll_cost(self) -> int:
        return {"reroll_1cost": 1, "reroll_2cost": 2, "reroll_3cost": 3}.get(self.strategy, 0)

    def _reroll_targets(self, engine: TFTGameEngine, p: PlayerState) -> set[str]:
        """Dynamically lock onto the top 2 owned champions of target reroll cost to concentrate gold and avoid bench clog."""
        rc = self._target_reroll_cost()
        if rc <= 0:
            return set()
        owned = self._owned_counts(p)
        cands: list[tuple[int, float, str]] = []
        on_board = {u.def_id for u in p.board.values()}
        for cid, cnt in owned.items():
            udef = engine.unit_defs.get(cid)
            if not udef or udef.cost != rc:
                continue
            if cnt >= 9:
                continue  # Already 3★!
            focus_b = self._focus_trait_bonus(udef, engine, p)
            # Prefer units already on board, with higher copy count and item investment
            item_b = 0.0
            for bu in p.board.values():
                if bu.def_id == cid:
                    item_b = max(item_b, len(bu.items) * 2.5)
            cands.append((cnt + (2 if cid in on_board else 0), focus_b + item_b, cid))
        cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return {cid for _, _, cid in cands[:2]}

    def _num_3star_of_cost(self, engine: TFTGameEngine, p: PlayerState, cost: int) -> int:
        return sum(
            1
            for u in list(p.board.values()) + [x for x in p.bench if x is not None]
            if u.star >= 3 and engine.unit_defs[u.def_id].cost == cost
        )

    def _sync_turn_state(self, engine: TFTGameEngine, player_id: int) -> None:
        key = (player_id, engine.state.stage, engine.state.round_in_stage)
        if key != self._turn_key:
            self._turn_key = key
            self._sold_from_board_ids = set()
            self._board_swaps_this_round = 0

    # ------------------------------------------------------------------
    # Helper: Unit Role, Combat Strength & Trait Synergy Valuation
    # ------------------------------------------------------------------
    @staticmethod
    def _unit_role(udef: UnitDef) -> str:
        cid = udef.id
        if cid in _CANON_AD_CARRIES:
            return "ad_carry"
        if cid in _CANON_AP_CARRIES:
            return "ap_carry"
        if cid in _CANON_FIGHTERS:
            return "fighter"
        if udef.attack_range <= 1:
            return "tank"
        tset = set(udef.traits)
        if (tset & _AD_TRAITS) and not (tset & _AP_TRAITS):
            return "ad_carry"
        return "ap_carry"

    def _unit_combat_value(
        self,
        engine: TFTGameEngine,
        u: UnitInstance,
        stage: int,
    ) -> float:
        udef = engine.unit_defs[u.def_id]
        star_mult = {1: 1.0, 2: 2.35, 3: 4.9}.get(u.star, 1.0)
        # Cost scaling grows stronger in mid/late game
        cost_base = 2.5 + udef.cost * (2.6 if stage >= 4 else 2.0)
        val = cost_base * star_mult

        # Elder Dragon (2-slot) gets high raw power, evaluate per-slot efficiency separately when comparing
        if udef.team_slots > 1:
            val *= 1.55

        # Item protection: units holding completed items or emblems are much more valuable to keep on board
        for it_id in u.items:
            idef = engine.item_defs.get(it_id, {})
            if idef.get("type") == "component":
                val += 2.2
            else:
                val += 6.5

        return val

    def _effective_unit_traits(self, engine: TFTGameEngine, u: UnitInstance) -> dict[str, int]:
        udef = engine.unit_defs[u.def_id]
        counts: dict[str, int] = {}
        for t in udef.traits:
            counts[t] = counts.get(t, 0) + 1
        for t, extra in udef.extra_trait_counts.items():
            counts[t] = counts.get(t, 0) + extra
        if udef.is_avatar and u.avatar_origin:
            counts[u.avatar_origin] = counts.get(u.avatar_origin, 0) + 2
        for it_id in u.items:
            gt = engine.item_defs.get(it_id, {}).get("grants_trait")
            if gt:
                counts[gt] = counts.get(gt, 0) + 1
        return counts

    def _score_trait_counts(self, engine: TFTGameEngine, counts: dict[str, int]) -> float:
        score = 0.0
        traits_cfg = engine.config["traits"]
        for tname, cnt in counts.items():
            if cnt <= 0 or tname not in traits_cfg:
                continue
            bps = traits_cfg[tname].get("breakpoints", [])
            if not bps:
                continue
            # Unique 1-piece 5-cost trait
            if len(bps) == 1 and bps[0] == 1:
                score += 7.5
                continue
            active_tier = 0
            next_bp = None
            for idx, bp in enumerate(bps, start=1):
                if cnt >= bp:
                    active_tier = idx
                elif next_bp is None:
                    next_bp = bp
            if active_tier == 1:
                score += 11.0
            elif active_tier == 2:
                score += 24.0
            elif active_tier == 3:
                score += 40.0
            elif active_tier >= 4:
                score += 58.0
            # Progress toward next breakpoint (one away is valuable)
            if next_bp is not None and cnt == next_bp - 1:
                score += 3.5
            elif active_tier == 0 and cnt >= 1:
                score += 0.8 * cnt
        if self.focus_traits:
            for ft in self.focus_traits:
                fcnt = counts.get(ft, 0)
                if fcnt > 0:
                    weight = 9.0 if self.strategy == "vertical" else 5.5
                    score += fcnt * weight
        return score

    def _marginal_trait_gain_for_def(
        self,
        engine: TFTGameEngine,
        p: PlayerState,
        def_id: str,
        extra_emblem_trait: Optional[str] = None,
    ) -> float:
        cur_counts = engine.player_trait_counts(p)
        base_score = self._score_trait_counts(engine, cur_counts)

        # Already unique-counted on board? Adding another copy of the same champion doesn't add trait count
        on_board_defs = {u.def_id for u in p.board.values()}
        new_counts = dict(cur_counts)
        if def_id not in on_board_defs:
            udef = engine.unit_defs[def_id]
            for t in udef.traits:
                new_counts[t] = new_counts.get(t, 0) + 1
            for t, extra in udef.extra_trait_counts.items():
                new_counts[t] = new_counts.get(t, 0) + extra
        if extra_emblem_trait:
            new_counts[extra_emblem_trait] = new_counts.get(extra_emblem_trait, 0) + 1

        return self._score_trait_counts(engine, new_counts) - base_score

    def _frontline_balance_bonus(self, engine: TFTGameEngine, p: PlayerState, udef: UnitDef) -> float:
        if not p.board:
            return 2.5 if udef.attack_range <= 1 else 0.0
        front = sum(1 for u in p.board.values() if engine.unit_defs[u.def_id].attack_range <= 1)
        total = len(p.board)
        ratio = front / max(1, total)
        if udef.attack_range <= 1:
            if ratio < 0.35:
                return 6.0
            if ratio < 0.48:
                return 2.5
            if ratio > 0.72:
                return -2.5
            return 0.0
        else:
            if ratio > 0.65:
                return 4.5
            if ratio < 0.30:
                return -2.0
            return 0.5

    def _owned_counts(self, p: PlayerState) -> dict[str, int]:
        """Count total 1-star equivalents (or copy instances) owned per champion."""
        owned: dict[str, int] = {}
        for u in p.board.values():
            owned[u.def_id] = owned.get(u.def_id, 0) + (3 ** (u.star - 1))
        for u in p.bench:
            if u is not None:
                owned[u.def_id] = owned.get(u.def_id, 0) + (3 ** (u.star - 1))
        return owned

    def _pair_count(self, p: PlayerState) -> int:
        """Number of champions currently 1 copy away from 2-star or 3-star."""
        counts = self._owned_counts(p)
        pairs = 0
        for cnt in counts.values():
            if cnt in (2, 5, 8):
                pairs += 1
        return pairs

    @staticmethod
    def _ad_ap_mismatch_penalty(item_id: str, role: str) -> float:
        """Strictly forbid giving pure AD items to AP carries or pure AP items to AD carries."""
        if item_id in _PURE_AD_ITEMS and role == "ap_carry":
            return -120.0
        if item_id in _PURE_AP_ITEMS and role == "ad_carry":
            return -120.0
        return 0.0

    @staticmethod
    def _item_utility_groups(item_id: str) -> set[str]:
        return {g for g, items in _UTILITY_GROUPS.items() if item_id in items}

    @staticmethod
    def _board_utility_groups(board: dict[tuple[int, int], UnitInstance]) -> set[str]:
        active: set[str] = set()
        for u in board.values():
            for it_id in u.items:
                for g, items in _UTILITY_GROUPS.items():
                    if it_id in items:
                        active.add(g)
        return active

    @staticmethod
    def _board_item_balance(board: dict[tuple[int, int], UnitInstance]) -> tuple[int, int]:
        """Return (tank_completed_count, carry_completed_count) on board."""
        tank_cnt = 0
        carry_cnt = 0
        for u in board.values():
            for it_id in u.items:
                if it_id in _TANK_COMPLETED_ITEMS:
                    tank_cnt += 1
                elif it_id in _CARRY_COMPLETED_ITEMS:
                    carry_cnt += 1
        return tank_cnt, carry_cnt

    def _item_holder_value(self, udef: UnitDef, u: UnitInstance, stage: int) -> float:
        """Prioritize higher-cost & higher-star carries/tanks as item holders."""
        cost_w = 7.2 if stage >= 4 else 5.5
        star_mult = {1: 1.0, 2: 1.55, 3: 2.35}.get(u.star, 1.0)
        return udef.cost * cost_w * star_mult

    def _recipe_balance_bonus(self, res_item: str, tank_cnt: int, carry_cnt: int) -> float:
        is_tank_it = res_item in _TANK_COMPLETED_ITEMS
        is_carry_it = res_item in _CARRY_COMPLETED_ITEMS
        diff = tank_cnt - carry_cnt
        if is_carry_it and diff > 0:
            return min(18.0, 10.0 + diff * 4.0)
        if is_tank_it and diff < 0:
            return min(18.0, 10.0 + (-diff) * 4.0)
        if is_carry_it and diff < -1:
            return -8.0
        if is_tank_it and diff > 1:
            return -8.0
        return 0.0

    def _recipe_result(self, engine: TFTGameEngine, c1: str, c2: str) -> Optional[str]:
        return engine.recipes.get((c1, c2)) or engine.recipes.get((c2, c1))

    # ------------------------------------------------------------------
    # 1. Smart Carousel Selection
    # ------------------------------------------------------------------
    def _select_carousel(self, engine: TFTGameEngine, p: PlayerState, mask: np.ndarray) -> int:
        owned = self._owned_counts(p)
        board_roles = {self._unit_role(engine.unit_defs[u.def_id]) for u in p.board.values()}
        bench_comps = [it for it in p.items if engine.item_defs.get(it, {}).get("type") == "component"]
        board_comps = [
            it
            for u in p.board.values()
            for it in u.items
            if engine.item_defs.get(it, {}).get("type") == "component"
        ]
        avail_comps = bench_comps + board_comps

        best_act = ActionCodec.PICK_CAROUSEL_START
        best_score = -1e9
        for i, (cid, item_id) in enumerate(engine.state.carousel_pool[:9]):
            act = ActionCodec.PICK_CAROUSEL_START + i
            if not mask[act]:
                continue
            udef = engine.unit_defs[cid]
            score = udef.cost * 3.0

            # Instant star-up / pair bonus
            cnt = owned.get(cid, 0)
            if cnt in (2, 5, 8):
                score += 18.0
            elif cnt in (1, 4, 7):
                score += 7.0

            # Trait breakpoint synergy
            score += self._marginal_trait_gain_for_def(engine, p, cid) * 0.65
            score += self._focus_trait_bonus(udef, engine, p) * 0.55
            if self._target_reroll_cost() == udef.cost and cnt >= 2:
                score += 14.0

            # Component & BiS recipe completion score
            if item_id in _S_TIER_COMPONENTS:
                score += 4.5
            active_utils = self._board_utility_groups(p.board)
            tank_cnt, carry_cnt = self._board_item_balance(p.board)
            best_combo = 0.0
            for existing in avail_comps:
                res = self._recipe_result(engine, item_id, existing)
                if res:
                    pref_roles = _ITEM_ROLE_PREFS.get(res, set())
                    c_score = 11.0 if (pref_roles & board_roles) else 5.5
                    c_score += self._recipe_balance_bonus(res, tank_cnt, carry_cnt) * 0.6
                    res_utils = self._item_utility_groups(res)
                    if res_utils:
                        c_score += (-10.0 if (res_utils & active_utils) else 7.0)
                    best_combo = max(best_combo, c_score)
            score += best_combo

            if score > best_score:
                best_score = score
                best_act = act
        return best_act

    # ------------------------------------------------------------------
    # 2. Stage- & Board-Aware Augment Selection + Augment Reroll
    # ------------------------------------------------------------------
    def _score_augment(self, engine: TFTGameEngine, p: PlayerState, aug: dict) -> float:
        eff = aug["effect"]
        tier = aug.get("tier", "silver")
        stage = engine.state.stage
        trait_counts = engine.player_trait_counts(p)

        is_fast8 = self.strategy == "fast8"
        is_rr1 = self.strategy == "reroll_1cost"
        is_rr2 = self.strategy == "reroll_2cost"
        is_rr3 = self.strategy == "reroll_3cost"
        is_rr = is_rr1 or is_rr2 or is_rr3
        is_vert = self.strategy == "vertical"
        is_dual = self.strategy == "dual_trait"

        # Origin Crests: massive value if we already play that trait or it is our focus trait
        if eff in _CREST_EFFECT_TO_TRAIT:
            tr = _CREST_EFFECT_TO_TRAIT[eff]
            cnt = trait_counts.get(tr, 0)
            if tr in self.focus_traits:
                focus_boost = 18.0 if is_vert else 15.0
                return 31.0 + cnt * 2.5 + focus_boost
            if cnt >= 2:
                return 26.0 + cnt * 2.5
            if cnt == 1:
                return 17.5
            return 12.0 if stage == 2 else 8.0

        # Prismatic / Gold / Silver specific scoring (tailored by strategy archetype!)
        if eff == "grant_lux_shojin":
            vert_origin = is_vert and any(engine.config["traits"].get(ft, {}).get("type") == "origin" for ft in self.focus_traits)
            return 39.0 if vert_origin else 32.0
        if eff == "grant_3star_1cost_gold9":
            base = 34.0 if stage == 2 else 22.0
            return base + (9.0 if is_rr1 else 0.0)
        if eff == "hedge_fund":
            base = 33.0 if stage == 2 else (25.0 if stage == 3 else 17.0)
            return base + (5.0 if is_fast8 else 2.0 if (is_vert or is_dual) else -2.0 if is_rr1 else 0.0)
        if eff == "level_up":
            base = 30.0 if stage <= 3 else 24.0
            return base + (6.0 if is_fast8 else 4.0 if (is_vert or is_dual) else -8.0 if is_rr1 else -4.0 if is_rr2 else 0.0)
        if eff == "free_reroll_5":
            base = 27.0 if stage >= 3 else 23.0
            return base + (8.0 if is_rr else 0.0)
        if eff == "grant_2_thieves_gloves":
            return 28.0 + (2.0 if is_dual else 0.0)
        if eff == "grant_3_components":
            return 27.0 + (2.5 if is_rr else 0.0)
        if eff == "grant_4_belts":
            return 25.0
        if eff == "pumping_up_3":
            return (29.0 if stage >= 3 else 24.0) + (3.5 if is_rr else 0.0)
        if eff == "bulky_buddies_3":
            return (28.0 if stage >= 3 else 23.0) + (3.0 if is_rr else 0.0)
        if eff == "bronze_for_life_2":
            return (28.5 if stage >= 3 else 23.5) + (3.0 if is_dual else -4.0 if is_vert else 0.0)
        if eff == "heal_hp_25_gold_8":
            return 30.0 if p.hp <= 55 else 21.0

        # Gold augments
        if eff == "rich_get_richer":
            base = 24.0 if stage == 2 else (18.5 if stage == 3 else 12.0)
            return base + (5.0 if is_fast8 else 2.0 if (is_vert or is_dual) else 0.0)
        if eff == "cognitive_tax_plus":
            base = 24.5 if stage == 2 else (19.0 if stage == 3 else 13.0)
            return base + (4.0 if is_fast8 else 0.0)
        if eff == "xp_8":
            base = 21.5 if stage <= 3 else 16.0
            return base + (4.5 if is_fast8 else 3.0 if (is_vert or is_dual) else -7.0 if is_rr1 else -3.0 if is_rr2 else 0.0)
        if eff == "team_ad_18_ap_18":
            return (23.5 if stage >= 3 else 18.0) + (3.5 if is_rr else 2.0 if is_dual else 0.0)
        if eff == "team_hp_180":
            return (21.0 if stage >= 3 else 16.5) + (2.5 if is_rr else 0.0)
        if eff == "grant_3_cost3":
            return (22.0 if stage == 2 else 17.0) + (7.0 if is_rr3 else 0.0)

        # Silver augments
        if eff == "gold_8_xp_1":
            return (17.5 if stage == 2 else 13.0) + (3.0 if is_fast8 else -3.0 if is_rr1 else 0.0)
        if eff == "grant_2_components":
            return 17.5 + (2.0 if is_rr else 0.0)
        if eff == "grant_thieves_gloves":
            return 17.0
        if eff == "grant_random_emblem":
            return (15.5 if stage <= 3 else 12.5) + (4.0 if (is_vert or is_dual) else 0.0)
        if eff == "grant_3_cost2":
            return (16.0 if stage == 2 else 11.0) + (6.5 if is_rr2 else 0.0)
        if eff == "streak_4_gold_4":
            return 16.5 if stage == 2 else 12.0
        if eff in ("team_hp_140", "team_hp_120", "team_ap_15"):
            return 15.5 if stage >= 3 else 12.0
        if eff == "heal_hp_15":
            return 17.5 if p.hp <= 55 else 10.5
        if eff in ("grant_bow", "grant_bf"):
            return 14.5

        return {"silver": 11.0, "gold": 15.0, "prismatic": 22.0}.get(tier, 12.0)

    def _select_augment(self, engine: TFTGameEngine, p: PlayerState, mask: np.ndarray) -> int:
        scored: list[tuple[float, int, str]] = []
        for i, aug in enumerate(p.augment_offers[:3]):
            act = ActionCodec.PICK_AUG_START + i
            if mask[act]:
                scored.append((self._score_augment(engine, p, aug), i, aug.get("tier", "silver")))

        if not scored:
            return ActionCodec.PICK_AUG_START

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_idx, tier = scored[0]
        worst_idx = scored[-1][1]

        # Reroll the worst offer if even our best option is below tier quality threshold
        reroll_threshold = {"silver": 15.5, "gold": 20.5, "prismatic": 27.5}.get(tier, 16.0)
        reroll_act = ActionCodec.REROLL_AUG_START + worst_idx
        if best_score < reroll_threshold and mask[reroll_act]:
            return reroll_act

        return ActionCodec.PICK_AUG_START + best_idx

    # ------------------------------------------------------------------
    # 3. Smart Item Slamming & Role-Matched BiS Combining
    # ------------------------------------------------------------------
    def _select_item_equip(self, engine: TFTGameEngine, p: PlayerState, mask: np.ndarray) -> Optional[int]:
        if not p.items or not p.board:
            return None

        item_id = p.items[0]
        idef = engine.item_defs.get(item_id, {})
        is_comp = idef.get("type") == "component"
        grants_trait = idef.get("grants_trait")

        # Case A: Origin Emblem — put on a board unit that does NOT already have this trait
        if grants_trait:
            best_act = None
            best_score = -1e9
            for (r, c), u in p.board.items():
                act = ActionCodec.EQUIP_BOARD_START + r * 7 + c
                if not mask[act]:
                    continue
                udef = engine.unit_defs[u.def_id]
                if grants_trait in udef.traits:
                    continue
                score = u.star * 6.5 + udef.cost * 3.5 + (4.0 if len(u.items) == 0 else -1.0)
                if score > best_score:
                    best_score = score
                    best_act = act
            # Fallback if everyone already has the trait (rare)
            if best_act is None:
                for (r, c), u in p.board.items():
                    act = ActionCodec.EQUIP_BOARD_START + r * 7 + c
                    if mask[act]:
                        return act
            return best_act

        # Case B: Completed item — HARD AD/AP separation, utility dedup, and strong concentration (main + secondary!)
        if not is_comp:
            pref_roles = _ITEM_ROLE_PREFS.get(item_id, {"ad_carry", "ap_carry", "tank", "fighter"})
            active_utils = self._board_utility_groups(p.board)
            res_utils = self._item_utility_groups(item_id)
            util_pen = -22.0 if (res_utils and (res_utils & active_utils)) else 0.0
            best_act = None
            best_score = -1e9
            for (r, c), u in p.board.items():
                act = ActionCodec.EQUIP_BOARD_START + r * 7 + c
                if not mask[act]:
                    continue
                udef = engine.unit_defs[u.def_id]
                role = self._unit_role(udef)
                role_match = role in pref_roles
                role_bonus = 28.0 if role_match else -20.0
                adap_pen = self._ad_ap_mismatch_penalty(item_id, role)
                tg_pen = 0.0
                if 'thieves_gloves' in u.items:
                    tg_pen = -100.0
                elif item_id == 'thieves_gloves':
                    tg_pen = 22.0 if len(u.items) == 0 else -65.0
                # Concentrate onto role-matched main AND secondary carries/tanks (fill 3-item units before scattering!)
                stack_bonus = (len(u.items) * 14.0) if (role_match and adap_pen == 0.0 and tg_pen >= 0.0) else 0.0
                reroll_b = 8.0 if (self._target_reroll_cost() == udef.cost and u.star >= 2) else 0.0
                holder_val = self._item_holder_value(udef, u, engine.state.stage)
                score = role_bonus + adap_pen + util_pen + tg_pen + stack_bonus + reroll_b + holder_val
                if score > best_score:
                    best_score = score
                    best_act = act
            return best_act

        # Case C: Component — combine into balanced, non-duplicate utility/BIS item on highest-value role-matched holder!
        active_utils = self._board_utility_groups(p.board)
        tank_cnt, carry_cnt = self._board_item_balance(p.board)
        best_combo_act = None
        best_combo_score = -1e9
        for (r, c), u in p.board.items():
            act = ActionCodec.EQUIP_BOARD_START + r * 7 + c
            if not mask[act]:
                continue
            udef = engine.unit_defs[u.def_id]
            role = self._unit_role(udef)
            for existing in u.items:
                if engine.item_defs.get(existing, {}).get("type") != "component":
                    continue
                res = self._recipe_result(engine, item_id, existing)
                if res:
                    pref_roles = _ITEM_ROLE_PREFS.get(res, set())
                    role_match = role in pref_roles
                    role_fit = 28.0 if role_match else -18.0
                    adap_pen = self._ad_ap_mismatch_penalty(res, role)
                    stack_bonus = (len(u.items) * 14.0) if (role_match and adap_pen == 0.0) else 0.0
                    bal_bonus = self._recipe_balance_bonus(res, tank_cnt, carry_cnt)
                    res_utils = self._item_utility_groups(res)
                    util_bonus = (-22.0 if (res_utils & active_utils) else 8.0) if res_utils else 0.0
                    holder_val = self._item_holder_value(udef, u, engine.state.stage)
                    score = role_fit + adap_pen + stack_bonus + bal_bonus + util_bonus + holder_val
                    if score > best_combo_score:
                        best_combo_score = score
                        best_combo_act = act

        # Slam immediately if it makes a strong role-matched completed item (or we're in clutch/late game)
        if best_combo_act is not None and best_combo_score > -40.0 and (
            best_combo_score >= 12.0 or engine.state.stage >= 2 or p.hp <= self.clutch_hp + 20
        ):
            return best_combo_act

        # Otherwise place component onto best role-matched unit (preferring 2★+ or high-cost carry/tank)
        # Hold lone component only in Stage 1-2 if we have just 1 item and only 1★ 1-cost units
        has_strong_holder = any(
            u.star >= 2 or engine.unit_defs[u.def_id].cost >= 3 for u in p.board.values()
        )
        should_slam_comp = (
            len(p.items) >= 1
            and (
                engine.state.stage >= 2
                or len(p.items) >= 2
                or p.hp <= self.clutch_hp + 20
                or p.streak >= 2
                or has_strong_holder
            )
        )
        if not should_slam_comp:
            return None

        comp_roles = _COMPONENT_ROLE_PREFS.get(item_id, {"ad_carry", "ap_carry", "tank", "fighter"})
        best_act = None
        best_score = -1e9
        for (r, c), u in p.board.items():
            act = ActionCodec.EQUIP_BOARD_START + r * 7 + c
            if not mask[act]:
                continue
            udef = engine.unit_defs[u.def_id]
            role = self._unit_role(udef)
            role_match = role in comp_roles
            role_bonus = 22.0 if role_match else -18.0
            comp_adap_pen = 0.0
            if item_id == "bf_sword" and role == "ap_carry":
                comp_adap_pen = -35.0
            elif item_id in ("needlessly_large_rod", "tear") and role == "ad_carry":
                comp_adap_pen = -25.0
            # Prefer pairing a component onto a unit that can combine it into a clean non-mismatched completed item!
            has_good_comp = any(
                (
                    engine.item_defs.get(it, {}).get("type") == "component"
                    and role in _ITEM_ROLE_PREFS.get(self._recipe_result(engine, item_id, it) or "", set())
                    and self._ad_ap_mismatch_penalty(self._recipe_result(engine, item_id, it) or "", role) == 0.0
                )
                for it in u.items
            )
            stack_bonus = (len(u.items) * 12.5) if (role_match and comp_adap_pen == 0.0) else 0.0
            combo_bonus = 14.0 if has_good_comp else 0.0
            score = role_bonus + comp_adap_pen + stack_bonus + combo_bonus + self._item_holder_value(udef, u, engine.state.stage)
            if score > best_score:
                best_score = score
                best_act = act
        return best_act

    # ------------------------------------------------------------------
    # 4. Full Set 18 Wisp Intelligence
    # ------------------------------------------------------------------
    def _should_buy_wisp(self, engine: TFTGameEngine, p: PlayerState) -> bool:
        w = p.active_wisp_offer
        if w is None:
            return False

        stage = engine.state.stage
        cat = w["category"]
        eff = w["effect"]
        raw_cost = int(w["cost"])
        trait_counts = engine.player_trait_counts(p)
        blossom_cnt = trait_counts.get("Blossom", 0)
        # Blossom (7+) refunds 4g when buying a Wisp!
        refund = 4 if blossom_cnt >= 7 else 0
        eff_cost = max(0, raw_cost - refund)
        clutch = p.hp <= self.clutch_hp
        interest_floor = min(self.target_econ, (p.gold // 10) * 10)
        reroll_targets = self._reroll_targets(engine, p)
        reroll_cost = self._target_reroll_cost()
        keeps_interest = (p.gold - raw_cost + refund) >= interest_floor

        # Always take strictly free non-risky, non-polymorph wisps
        if eff_cost == 0 and cat not in ("risky", "misc"):
            return True

        chasing_3 = self._chasing_3star(engine, p)
        # Gold / XP Wisps: evaluate exact expected value
        if cat == "gold_xp":
            if eff in ("gain_gold_2", "gain_gold_4", "gain_gold_7", "die_roll_gold"):
                return True  # Strictly +EV gold!
            # Never buy XP wisps while reroll_1cost/2cost is holding level for 3★!
            if eff in ("gain_xp_6", "gain_xp_10") and chasing_3 and (
                (self.strategy == "reroll_1cost" and p.level >= 4)
                or (self.strategy == "reroll_2cost" and p.level >= 6)
                or (self.strategy == "reroll_3cost" and p.level >= 7)
            ):
                return False
            if eff == "gain_xp_6":  # 6 XP for 2g (3x normal rate)
                return keeps_interest or p.gold >= 16 or stage >= 3 or self.strategy == "fast8"
            if eff == "gain_xp_10":  # 10 XP for 4g (2.5x normal rate)
                return keeps_interest or p.gold >= (28 if self.strategy == "fast8" else 34) or stage >= 4
            return keeps_interest

        # Item Wisps: components & completed items are high value
        if cat == "item":
            if eff == "grant_component":
                return eff_cost <= 2 or keeps_interest or p.gold >= 24 or clutch
            if eff == "grant_completed_item":
                return p.gold >= 24 or clutch or stage >= 5
            return keeps_interest

        # Shop Reroll Wisps: 1g->2 rolls (4g value), 2g->3 rolls (6g), 3g->4 rolls (8g)
        if cat == "shop":
            if eff_cost <= 1:
                return True
            if reroll_cost > 0 and stage >= 3 and (keeps_interest or p.gold >= 20):
                return True
            return (stage >= 3 and (keeps_interest or p.gold >= 32)) or clutch

        # Champion Wisps: instant 2★ or 4/5-cost spikes
        if cat == "champion":
            if eff == "grant_2star_1cost":
                return stage == 2 and (p.gold >= 10 or len(p.board) < p.level)
            if eff == "grant_2star_2cost":
                return stage <= 3 and (p.gold >= 26 or clutch)
            if eff == "grant_2star_3cost":
                return stage <= 4 and (p.gold >= 40 or clutch)
            if eff in ("grant_champ_4", "grant_2_cost4", "grant_champ_5"):
                return p.gold >= 36 or clutch or stage >= 5
            if eff in ("grant_champ_2", "grant_rival"):
                return stage == 2 and keeps_interest
            return False

        # Risky Wisps: trade HP for high-value gold/XP/items when healthy
        if cat == "risky":
            if eff == "risky_hp5_gold6":
                return p.hp >= 65 and stage <= 3
            if eff == "risky_hp6_xp10":
                return p.hp >= 68 and stage <= 4
            if eff == "risky_hp8_item":
                return p.hp >= 62
            return False

        # Combat Wisps: buy in Stage 5+, clutch HP, win-streak protection, or Blossom (5+)
        if cat == "combat":
            if clutch or stage >= 5:
                return p.gold >= raw_cost + (0 if clutch else 10)
            if blossom_cnt >= 5 and eff_cost <= 2:
                return keeps_interest or p.gold >= 24
            if p.streak >= 3 and eff_cost <= 2 and p.gold >= 20:
                return True
            return False

        # Misc (Polymorph): check if we actually have a 1★ unit of target cost to upgrade!
        if cat == "misc":
            all_units = list(p.board.values()) + [u for u in p.bench if u is not None]
            if eff == "minor_polymorph":
                has_target = any(u.star == 1 and engine.unit_defs[u.def_id].cost == 1 for u in all_units)
                return has_target and eff_cost == 0
            if eff == "polymorph":
                has_target = any(u.star == 1 and engine.unit_defs[u.def_id].cost == 2 for u in all_units)
                return has_target and (eff_cost <= 1 and (keeps_interest or p.gold >= 20))
            if eff == "major_polymorph":
                has_target = any(u.star == 1 and engine.unit_defs[u.def_id].cost == 3 for u in all_units)
                return has_target and (p.gold >= 30 or clutch)

        return False

    # ------------------------------------------------------------------
    # 5. Board Deployment & Safe Bench-to-Board Upgrade Swaps
    # ------------------------------------------------------------------
    def _select_best_deploy(self, engine: TFTGameEngine, p: PlayerState, mask: np.ndarray) -> Optional[int]:
        """When open team slots exist, deploy the highest-value bench unit."""
        best_act = None
        best_score = -1e9
        stage = engine.state.stage
        for b_idx, u in enumerate(p.bench):
            act = ActionCodec.DEPLOY_BENCH_START + b_idx
            if u is None or not mask[act]:
                continue
            udef = engine.unit_defs[u.def_id]
            val = self._unit_combat_value(engine, u, stage) / max(1, udef.team_slots)
            val += self._marginal_trait_gain_for_def(engine, p, u.def_id)
            val += self._frontline_balance_bonus(engine, p, udef)
            val += self._focus_trait_bonus(udef, engine, p) * 0.65
            if val > best_score:
                best_score = val
                best_act = act
        return best_act

    def _select_board_upgrade_swap(
        self,
        engine: TFTGameEngine,
        p: PlayerState,
        mask: np.ndarray,
    ) -> Optional[int]:
        """
        If board is full, check if selling a weak un-itemized board unit lets us deploy
        a strictly stronger bench unit (higher combat value + trait synergy).
        """
        if self._board_swaps_this_round >= 3 or not p.board:
            return None

        stage = engine.state.stage
        slots_used = engine.player_slots_used(p)
        if slots_used < p.level:
            return None  # Open slots already handled by _select_best_deploy

        # Find best candidate bench unit to bring onto the board
        bench_candidates: list[tuple[float, int, UnitInstance]] = []
        for b_idx, u in enumerate(p.bench):
            if u is None:
                continue
            udef = engine.unit_defs[u.def_id]
            # Must be able to fit if we free 1..2 slots
            if udef.team_slots > p.level:
                continue
            bench_candidates.append((self._unit_combat_value(engine, u, stage), b_idx, u))
        if not bench_candidates:
            return None

        cur_counts = engine.player_trait_counts(p)
        cur_trait_score = self._score_trait_counts(engine, cur_counts)

        # Evaluate replacing each removable board unit with the best fitting bench unit
        best_sell_act = None
        best_gain = 0.0
        best_sold_def = None

        for (r, c), b_unit in p.board.items():
            sell_act = ActionCodec.SELL_BOARD_START + r * 7 + c
            if not mask[sell_act]:
                continue
            # Never sell a board unit carrying completed items or emblems, or a 3★ unit
            if b_unit.star >= 3:
                continue
            b_def_tmp = engine.unit_defs[b_unit.def_id]
            has_completed = any(engine.item_defs.get(it, {}).get("type") != "component" for it in b_unit.items)
            # Protect 2★+ 3/4/5-cost itemized carries & focus-trait reroll carries,
            # but ALLOW replacing weak 1-cost/2-cost itemized placeholders so stronger high-cost units don't sit idle on bench!
            if has_completed:
                is_reroll_carry = (
                    self._target_reroll_cost() == b_def_tmp.cost and self._target_reroll_cost() > 0
                )
                if is_reroll_carry:
                    continue
                if b_def_tmp.cost >= 3 or (b_def_tmp.cost == 2 and b_unit.star >= 2 and stage <= 4):
                    continue

            b_def = engine.unit_defs[b_unit.def_id]
            b_val = self._unit_combat_value(engine, b_unit, stage)

            # Check each bench candidate that fits once b_unit is removed
            for bench_val, _, cand in bench_candidates:
                c_def = engine.unit_defs[cand.def_id]
                if slots_used - b_def.team_slots + c_def.team_slots > p.level:
                    continue
                if cand.def_id == b_unit.def_id and cand.star <= b_unit.star:
                    continue

                # Compute exact trait score delta of swapping b_unit -> cand
                new_counts = dict(cur_counts)
                # Only decrement b_unit's traits if no other copy of b_unit.def_id is on board
                other_copies_on_board = sum(
                    1 for pos, u in p.board.items() if pos != (r, c) and u.def_id == b_unit.def_id
                )
                if other_copies_on_board == 0:
                    for t, cnt in self._effective_unit_traits(engine, b_unit).items():
                        new_counts[t] = max(0, new_counts.get(t, 0) - cnt)

                cand_already_on_board = any(
                    pos != (r, c) and u.def_id == cand.def_id for pos, u in p.board.items()
                )
                if not cand_already_on_board:
                    for t, cnt in self._effective_unit_traits(engine, cand).items():
                        new_counts[t] = new_counts.get(t, 0) + cnt

                trait_delta = self._score_trait_counts(engine, new_counts) - cur_trait_score
                focus_delta = self._focus_trait_bonus(c_def, engine, p) - self._focus_trait_bonus(b_def, engine, p)
                net_gain = (bench_val - b_val) + trait_delta + focus_delta * 0.75

                # Require a strict margin to prevent churn, but do NOT let weak 1-cost placeholders
                # block 4/5-cost carries in Stage 4+ (unless it's a locked reroll carry or vertical/dual focus unit).
                is_reroll_keep = (
                    self._target_reroll_cost() == b_def.cost and b_def.cost > 0
                )
                is_focus_keep = bool(
                    self.focus_traits
                    and any(ft in b_def.traits for ft in self.focus_traits)
                    and not any(ft in c_def.traits for ft in self.focus_traits)
                )
                if is_focus_keep and other_copies_on_board == 0 and self.strategy in ("vertical", "dual_trait"):
                    # Don't kick out a unique focus-trait unit unless the replacement is massively stronger
                    net_gain -= (16.0 if self.strategy == "vertical" else 11.0)
                if b_unit.star >= 2:
                    if is_reroll_keep:
                        margin = 22.0
                    elif b_def.cost <= 2 and stage >= 4 and (c_def.cost == 5 or (c_def.cost == 4 and cand.star >= 2)):
                        margin = 2.5
                    elif b_def.cost == 1 and stage >= 4 and c_def.cost >= 3:
                        margin = 3.5
                    elif b_def.cost == 2 and stage >= 4 and c_def.cost >= 4:
                        margin = 5.0
                    elif b_def.cost == 3 and stage >= 5 and (c_def.cost == 5 or (c_def.cost == 4 and cand.star >= 2)):
                        margin = 6.5
                    else:
                        margin = 12.0
                else:
                    if c_def.cost >= 4 and b_def.cost <= 3 and stage >= 3:
                        margin = 2.5
                    else:
                        margin = 4.5 if (c_def.cost >= b_def.cost + 2 and stage >= 3) else 6.0
                if net_gain > margin and net_gain > best_gain:
                    best_gain = net_gain
                    best_sell_act = sell_act
                    best_sold_def = b_unit.def_id

        if best_sell_act is not None and best_sold_def is not None:
            self._sold_from_board_ids.add(best_sold_def)
            self._board_swaps_this_round += 1
            return best_sell_act
        return None

    # ------------------------------------------------------------------
    # 6. Synergy- & Pair-Aware Shop Purchasing
    # ------------------------------------------------------------------
    def _select_shop_buy(self, engine: TFTGameEngine, p: PlayerState, mask: np.ndarray) -> Optional[int]:
        stage = engine.state.stage
        owned = self._owned_counts(p)
        reroll_targets = self._reroll_targets(engine, p)
        reroll_cost = self._target_reroll_cost()
        on_board = {u.def_id for u in p.board.values()}
        clutch = p.hp <= self.clutch_hp
        need_units = engine.player_slots_used(p) < p.level
        interest_floor = min(self.target_econ, (p.gold // 10) * 10)

        best_act = None
        best_score = -1e9

        for idx in range(5):
            act = ActionCodec.BUY_SHOP_START + idx
            if not mask[act]:
                continue
            cid = p.shop[idx]
            if cid is None or cid in self._sold_from_board_ids:
                continue
            udef = engine.unit_defs[cid]
            cost = udef.cost
            cnt = owned.get(cid, 0)
            after_gold = p.gold - cost
            keeps_interest = after_gold >= interest_floor

            # 1) Instant 2★ or 3★ completion (cnt in 2, 5, 8)
            if cnt in (2, 5, 8):
                # Always worth completing a 2★/3★ upgrade (unless low-value 1-cost bench unit in Stage 5+)
                if cid in on_board or cost >= 2 or stage <= 3 or keeps_interest or clutch:
                    score = 50.0 + cost * 6.0 + (15.0 if cid in on_board else 0.0)
                    if score > best_score:
                        best_score = score
                        best_act = act
                continue

            # 2) Pair building (cnt in 1, 4, 7)
            if cnt >= 1:
                is_locked_target = cid in reroll_targets
                needed_focus = self._is_needed_focus_unit(engine, p, udef)
                # Stop non-reroll strategies from hoarding 4th-5th copies of already-2★ 1-3 cost units!
                if cnt >= 3 and cost <= 3 and not is_locked_target:
                    if cnt < 6 or after_gold < self.target_econ:
                        continue
                # Skip hoarding off-board 1-cost/2-cost bench pairs in mid/late game unless locked reroll target or focus unit
                if not is_locked_target and not needed_focus and cid not in on_board:
                    if (stage >= 4 and cost <= 2) or (stage >= 3 and cost == 1):
                        continue
                # Discipline on off-board 4/5-cost pairs: count DISTINCT off-board 4/5-cost champions so pairs can star up!
                if cost >= 4 and cid not in on_board:
                    tg_pair = self._marginal_trait_gain_for_def(engine, p, cid)
                    fb_pair = self._focus_trait_bonus(udef, engine, p)
                    off_hc_distinct = len({
                        bu.def_id
                        for bu in p.bench
                        if bu is not None and bu.def_id not in on_board and engine.unit_defs[bu.def_id].cost >= 4
                    })
                    if self._chasing_3star(engine, p) and tg_pair <= 0.0 and fb_pair <= 0.0:
                        continue
                    if cost == 4 and off_hc_distinct > 2 and tg_pair <= 0.0 and fb_pair <= 0.0:
                        continue
                can_buy_pair = (
                    (cost >= 4 and (cid in on_board or cost == 5 or after_gold >= 24 or keeps_interest or clutch))
                    or is_locked_target
                    or needed_focus
                    or (cid in on_board and cost >= 2)
                    or clutch
                    or stage <= 2
                    or keeps_interest
                    or after_gold >= self.target_econ
                )
                if can_buy_pair:
                    score = 24.0 + cost * 5.5 + (10.0 if cid in on_board else 0.0) + (12.0 if cost >= 4 else 0.0)
                    if is_locked_target:
                        score += 24.0 + cnt * 5.0  # Snowball buying toward 3★!
                    elif needed_focus:
                        score += 14.0
                    elif reroll_cost == cost and cnt >= 2:
                        score += 8.0
                    if score > best_score:
                        best_score = score
                        best_act = act
                continue

            # 3) New champion: evaluate trait synergy + frontline need + late-game carry power
            trait_gain = self._marginal_trait_gain_for_def(engine, p, cid)
            front_bonus = self._frontline_balance_bonus(engine, p, udef)
            focus_bonus = self._focus_trait_bonus(udef, engine, p)
            needed_focus = self._is_needed_focus_unit(engine, p, udef)
            # Value 4-cost and 5-cost units starting from Stage 3+ whenever they can fit now or later
            carry_bonus = (18.0 if cost == 5 else 11.0 if cost == 4 else 0.0) if stage >= 3 else 0.0
            reroll_bonus = 0.0
            if reroll_cost > 0 and stage <= 5:
                if cost == reroll_cost:
                    reroll_bonus = 20.0 if len(reroll_targets) < 2 else 3.0
                elif cost > reroll_cost + 1 and cost < 4 and not need_units:
                    reroll_bonus = -8.0  # Stay focused while slow-rolling
            new_score = trait_gain + front_bonus + carry_bonus + cost * 2.5 + focus_bonus + reroll_bonus

            empty_bench = sum(1 for u in p.bench if u is None)
            # Prevent cluttering bench with dead low-cost units in mid/late game (NEVER skip needed focus_traits units!)
            if not need_units and stage >= 3 and cid not in reroll_targets and not needed_focus:
                if cost == 1 and trait_gain < 14.0:
                    continue
                if stage >= 4 and cost == 2 and trait_gain < 14.0:
                    continue
                if stage >= 5 and cost == 3 and trait_gain < 12.0 and focus_bonus <= 0.0:
                    continue

            # Buy conditions for new units:
            should_buy = False
            if need_units or stage == 1:
                should_buy = True
            elif needed_focus and (keeps_interest or after_gold >= 16 or clutch or self.strategy in ("vertical", "dual_trait")):
                should_buy = True
            elif cost >= 4:
                # Cap DISTINCT off-board 1★ 4/5-cost champions on bench (pairs count as 1 champ so they can reach 2★!)
                off_hc_distinct = len({
                    bu.def_id
                    for bu in p.bench
                    if bu is not None
                    and bu.star == 1
                    and bu.def_id not in on_board
                    and engine.unit_defs[bu.def_id].cost >= 4
                })
                chasing_3 = self._chasing_3star(engine, p)
                has_synergy = (trait_gain > 0.0) or (focus_bonus > 0.0)
                if chasing_3:
                    if has_synergy and off_hc_distinct < 1 and (keeps_interest or after_gold >= self.target_econ):
                        should_buy = True
                elif self.strategy in ("vertical", "dual_trait"):
                    if (focus_bonus > 0.0 or (cost == 5 and off_hc_distinct < 2) or (trait_gain >= 11.0 and off_hc_distinct < 2)) and (
                        keeps_interest or after_gold >= 24 or clutch
                    ):
                        should_buy = True
                else:
                    # fast8: allow up to 3 distinct 4/5-cost prospects with synergy or 5-cost power
                    has_future_fit = (cost == 5 and off_hc_distinct < 3) or (has_synergy and off_hc_distinct < 3)
                    if has_future_fit and (keeps_interest or after_gold >= 22 or clutch):
                        should_buy = True
            elif empty_bench <= 2:
                should_buy = new_score >= 18.0 and (keeps_interest or clutch or after_gold >= self.target_econ)
            elif after_gold >= self.target_econ and new_score >= 12.0:
                should_buy = True
            elif keeps_interest and new_score >= 14.0:
                should_buy = True
            elif clutch and new_score >= 16.0:
                should_buy = True

            if should_buy and new_score > best_score:
                best_score = new_score
                best_act = act

        return best_act

    # ------------------------------------------------------------------
    # 7. Strategy Split: (1) 3★ Reroll Mode vs (2) Stabilized Level-Up Mode
    # ------------------------------------------------------------------
    def _board_is_stabilized(self, engine: TFTGameEngine, p: PlayerState) -> bool:
        """True when core itemized carries/tanks are 2★+ and majority (>=60%) of board is 2★+."""
        if not p.board:
            return False
        board_units = list(p.board.values())
        two_star_ratio = sum(1 for u in board_units if u.star >= 2) / len(board_units)
        itemized = [
            u for u in board_units
            if any(engine.item_defs.get(it, {}).get("type") == "completed" for it in u.items)
        ]
        core_upgraded = all(u.star >= 2 for u in itemized) if itemized else (two_star_ratio >= 0.65)
        return core_upgraded and two_star_ratio >= 0.60

    def _chasing_3star(self, engine: TFTGameEngine, p: PlayerState) -> bool:
        """Strategy 1: Actively chasing 3★ carries with smart post-3★ exit so reroll comps level up on time."""
        stage = engine.state.stage
        clutch = p.hp <= self.clutch_hp
        owned = self._owned_counts(p)
        reroll_targets = self._reroll_targets(engine, p)
        max_t_copies = max((owned.get(cid, 0) for cid in reroll_targets), default=0)

        if self.strategy == "reroll_1cost" and not clutch:
            n3 = self._num_3star_of_cost(engine, p, 1)
            # Exit early once 1x 3★ is complete and either Stage 4+ or 2nd target isn't close (>=6 copies)
            if n3 == 0 and stage <= 4:
                return True
            if n3 == 1 and stage <= 3 and max_t_copies >= 5:
                return True
            if n3 == 1 and stage == 4 and max_t_copies >= 7:
                return True
        elif self.strategy == "reroll_2cost" and p.level >= 6 and not clutch:
            n3 = self._num_3star_of_cost(engine, p, 2)
            if n3 == 0 and stage <= 4:
                return True
            if n3 == 1 and stage <= 4 and max_t_copies >= 6:
                return True
        elif self.strategy == "reroll_3cost" and p.level >= 7 and not clutch:
            n3 = self._num_3star_of_cost(engine, p, 3)
            if n3 == 0 and stage <= 5:
                return True
            if n3 == 1 and stage <= 5 and max_t_copies >= 6:
                return True

        # Opportunistic 3★ chase if any on-board unit already reached 6..8 copies
        on_board = {u.def_id for u in p.board.values()}
        return any(6 <= owned.get(cid, 0) <= 8 for cid in on_board)

    def _should_buy_xp(self, engine: TFTGameEngine, p: PlayerState) -> bool:
        if p.level >= 10:
            return False
        stage = engine.state.stage
        rnd = engine.state.round_in_stage
        clutch = p.hp <= self.clutch_hp
        xp_needed = max(0, engine.config["xp_to_level"].get(str(p.level), 99) - p.xp)

        # Strategy 1: Strict level hold while actively chasing 3★ carries
        if self._chasing_3star(engine, p):
            if self.strategy == "reroll_1cost" and stage <= 3:
                return False  # Zero XP in Stage 2-3 to preserve 75%/55%/45% 1-cost odds!
            if self.strategy == "reroll_1cost" and p.level >= 5:
                return False
            if self.strategy == "reroll_2cost" and p.level >= 6:
                return False
            if self.strategy == "reroll_3cost" and p.level >= 7:
                return False
            if not self.strategy.startswith("reroll_") and p.level >= 8:
                return False  # Finish 6..8 copy 3★ before pushing Lv.9

        stabilized = self._board_is_stabilized(engine, p)
        has_waiting_hc = any(
            u is not None and engine.unit_defs[u.def_id].cost >= 4
            for u in p.bench
        )
        has_waiting_focus = bool(
            self.focus_traits
            and any(
                u is not None and self._is_needed_focus_unit(engine, p, engine.unit_defs[u.def_id])
                for u in p.bench
            )
        )

        # Fast-8 econ protection: don't burn below 44g in Stage 3 pushing premature Lv.7;
        # hit Lv.8 on Stage 4-1/4-2 with roll-down gold intact!
        if self.strategy == "fast8":
            if stage == 3 and p.level >= 6 and p.gold < self.target_econ + 4:
                return False
            if stage == 4 and p.level == 7:
                if p.gold >= self.target_econ + 4:
                    return True
                if rnd >= 2 and (p.gold >= 34 or (xp_needed <= 16 and p.gold >= 24)):
                    return True
                return False

        # Vertical / Dual-Trait: push level faster when a needed focus-trait unit is waiting on bench!
        if self.strategy in ("vertical", "dual_trait") and has_waiting_focus and stage >= 3 and not clutch:
            if p.level < 8 and (p.gold >= 32 or (xp_needed <= 12 and p.gold >= 20)):
                return True
            if p.level == 8 and (p.gold >= 36 or (xp_needed <= 20 and p.gold >= 24)):
                return True

        # Strategy 2: When main carries & majority of board are 2★+, prioritize leveling to deploy 4/5-costs!
        if stabilized and stage >= 3 and not clutch:
            # In Stage 3, keep healthy econ (>=44g) before pushing Lv.7 so we enter Stage 4 rich
            if stage == 3 and p.level < 7 and p.gold >= 44:
                return True
            if stage >= 4 and p.level < 8 and (p.gold >= 34 or (xp_needed <= 16 and p.gold >= 22)):
                return True
            if p.level == 8 and (
                p.gold >= 34
                or (has_waiting_hc and p.gold >= 26)
                or (xp_needed <= 20 and p.gold >= 22)
            ):
                return True
            if p.level == 9 and (p.gold >= 44 or (has_waiting_hc and xp_needed <= 24 and p.gold >= 28)):
                return True

        # Standard TFT leveling intervals
        if stage == 2 and p.level < 4 and p.gold >= 8 and (p.streak >= 1 or rnd >= 2):
            return True
        if stage == 2 and rnd >= 5 and p.level < 5 and (p.gold >= 24 or (xp_needed <= 4 and p.gold >= 14)):
            return True
        if stage == 3 and rnd >= 2 and p.level < 6 and (p.gold >= 34 or (xp_needed <= 8 and p.gold >= 24)):
            return True
        if stage == 4 and p.level < 7 and (p.gold >= 34 or (xp_needed <= 8 and p.gold >= 20) or clutch):
            return True
        if stage >= 4 and p.level == 7:
            if p.gold >= self.target_econ + 4:
                return True
            if (rnd >= 2 or stage >= 5) and (xp_needed <= 12 and p.gold >= 24):
                return True
            if has_waiting_hc and p.gold >= 34:
                return True
            if clutch and (
                (xp_needed <= 4 and p.gold >= 4)
                or (xp_needed <= 8 and p.gold >= 8)
                or (xp_needed <= 16 and p.gold >= 16)
            ):
                return True
            if p.streak >= 3 and p.gold >= 38:
                return True
        if p.level == 8:
            two_star_ratio = sum(1 for u in p.board.values() if u.star >= 2) / max(1, len(p.board))
            if p.gold >= self.target_econ + 4 and (two_star_ratio >= 0.45 or stage >= 5 or has_waiting_hc):
                return True
            if stage >= 5 and xp_needed <= 16 and p.gold >= 24 and (two_star_ratio >= 0.50 or has_waiting_hc):
                return True
        if p.level == 9 and p.gold >= self.target_econ + 12:
            return True
        if p.level < 8 and p.gold >= self.target_econ + 4:
            return True

        return False

    # ------------------------------------------------------------------
    # 8. Pair-Density / Clutch Rolling & Interest-Threshold Bench Trimming
    # ------------------------------------------------------------------
    def _should_reroll(self, engine: TFTGameEngine, p: PlayerState) -> bool:
        if p.free_rerolls > 0:
            return True

        stage = engine.state.stage
        rnd = engine.state.round_in_stage
        owned = self._owned_counts(p)
        reroll_targets = self._reroll_targets(engine, p)
        max_copies = max((owned.get(cid, 0) for cid in reroll_targets), default=0)
        on_board = {u.def_id for u in p.board.values()}
        board_max_copies = max((owned.get(cid, 0) for cid in on_board), default=0)

        # Strategy 1: Tempo-aligned 3★ reroll curves (hit power spike ON TIME, then transition to Lv.7/8!)
        two_star_ratio_pre = sum(1 for u in p.board.values() if u.star >= 2) / max(1, len(p.board))
        if self.strategy == "reroll_1cost" and self._chasing_3star(engine, p):
            # 3-1 Lv.4 peak 1-cost odds (55%): hyper-roll down to 20g (or 10g if 6+ copies) to spike immediately!
            if stage == 3 and rnd == 1 and p.level <= 4:
                if p.gold >= 22 or (max_copies >= 6 and p.gold >= 10):
                    return True
            # Stage 3-2+ Lv.5: roll above 40g, dip to 18g if 6+ copies or Stage 4 finish
            if stage >= 3 and p.level <= 5:
                if p.gold >= 42:
                    return True
                if max_copies >= 7 and p.gold >= 8:
                    return True
                if (max_copies >= 6 or stage >= 4) and p.gold >= 18:
                    return True
        elif self.strategy == "reroll_2cost" and self._chasing_3star(engine, p):
            if p.level == 6:
                # 3-2 stabilize roll so we don't bleed 40 HP in Stage 3!
                if stage == 3 and rnd == 2 and two_star_ratio_pre < 0.55 and p.gold >= 30:
                    return True
                if p.gold >= 42:
                    return True
                if max_copies >= 7 and p.gold >= 8:
                    return True
                if (max_copies >= 6 or stage >= 4) and p.gold >= 20:
                    return True
        elif self.strategy == "reroll_3cost" and self._chasing_3star(engine, p):
            if p.level == 7:
                # 4-1 stabilize roll to get 2★ 3-cost core online immediately
                if stage == 4 and rnd <= 2 and two_star_ratio_pre < 0.55 and p.gold >= 26:
                    return True
                if p.gold >= 42:
                    return True
                if max_copies >= 7 and p.gold >= 8:
                    return True
                if (max_copies >= 6 or (stage >= 4 and rnd >= 2) or stage >= 5) and p.gold >= 20:
                    return True

        # Opportunistic 3★ finish for any strategy when an on-board unit is 1-3 copies from 3★
        if stage >= 4 and 6 <= board_max_copies <= 8 and p.gold >= 16:
            return True

        if stage <= 2:
            return False  # Never burn gold rolling in Stage 1-2

        clutch = p.hp <= self.clutch_hp
        pairs = self._pair_count(p)
        two_star_ratio = sum(1 for u in p.board.values() if u.star >= 2) / max(1, len(p.board))

        # Clutch all-in roll-down when HP <= 30
        if clutch and p.gold >= 2:
            return True

        # Fast-8 Stage 4-2+ Lv.8 roll-down to stabilize 2★ 4-cost core BEFORE pushing Lv.9!
        if self.strategy == "fast8" and stage == 4 and p.level == 8:
            hc_2star = sum(1 for u in p.board.values() if u.star >= 2 and engine.unit_defs[u.def_id].cost >= 4)
            if (hc_2star < 2 or two_star_ratio < 0.65) and p.gold >= 20:
                return True

        # Strategy 2: If main carries & majority of board are already 2★+ and below Lv.9, save gold for LEVEL UP instead of rolling!
        if self._board_is_stabilized(engine, p) and p.level < 9:
            return False

        # Stage 3-4 stabilize roll when board is still mostly 1★
        if stage == 3 and p.level >= 6 and p.hp <= 55 and (pairs >= 2 or two_star_ratio < 0.35) and p.gold >= 32:
            return True
        if stage == 4 and p.level >= 7 and (pairs >= 2 or two_star_ratio < 0.45) and p.gold >= 32:
            return True

        # Lv.8+ rolling to upgrade 1★ 4/5-costs to 2★ (or cap out at Lv.9/10)
        if p.level >= 8:
            if p.gold >= self.target_econ + 2:
                return True
            if stage >= 5 and (pairs >= 1 or two_star_ratio < 0.65 or p.hp <= 40) and p.gold >= 12:
                return True

        return False

    def _select_bench_trim(self, engine: TFTGameEngine, p: PlayerState, mask: np.ndarray) -> Optional[int]:
        """
        Trim dead 1★ non-pair bench units either to:
          (a) cross a 10g interest threshold (when gold < 50 and 1..2g short), or
          (b) keep at least 1 bench slot open for upgrades & shop hits.
        """
        owned = self._owned_counts(p)
        on_board = {u.def_id for u in p.board.values()}
        empty_slots = sum(1 for u in p.bench if u is None)

        # Critical-HP bench liquidation: sell non-essential bench units into gold so we don't die rich!
        critical_hp = p.hp <= 25 and engine.state.stage >= 3
        desperate_hp = p.hp <= 15 and engine.state.stage >= 3
        need_cash_now = critical_hp and (p.gold < 20 or desperate_hp)

        stage = engine.state.stage
        reroll_targets = self._reroll_targets(engine, p)

        # (0) Proactive bench hygiene: sell off-board low-cost bench units that have no future on the board
        #     so bench stays clean and open for 4-cost / 5-cost units and active upgrades!
        dead_sell_act = None
        dead_lowest = 1e9
        for b_idx, u in enumerate(p.bench):
            act = ActionCodec.SELL_BENCH_START + b_idx
            if u is None or not mask[act]:
                continue
            udef = engine.unit_defs[u.def_id]
            cost = udef.cost
            cnt = owned.get(u.def_id, 0)
            # Never proactively discard 4/5-cost units, on-board upgrade copies, reroll targets, needed focus units, or 3★-bound units
            if cost >= 4 or u.def_id in reroll_targets or cnt >= 6:
                continue
            # If a 1-3 cost unit is ALREADY 2★ on board in a non-reroll strategy, trim extra 1★ bench copies (< 6 total)
            if u.def_id in on_board:
                already_2star_on_board = any(bu.def_id == u.def_id and bu.star >= 2 for bu in p.board.values())
                if not (already_2star_on_board and u.star == 1 and stage >= 3 and self._target_reroll_cost() != cost):
                    continue
            if self._is_needed_focus_unit(engine, p, udef):
                continue
            tg = self._marginal_trait_gain_for_def(engine, p, u.def_id)
            fb = self._focus_trait_bonus(udef, engine, p)
            is_dead = False
            if stage >= 3 and cost == 1 and tg < 12.0 and fb <= 0.0:
                is_dead = True
            elif stage >= 4 and cost == 2 and tg < 12.0 and fb <= 0.0:
                is_dead = True
            elif stage >= 5 and cost == 3 and u.star == 1 and cnt == 1 and tg < 10.0 and fb <= 0.0:
                is_dead = True
            elif stage >= 4 and cost == 3 and u.star == 1 and cnt == 1 and empty_slots <= 3 and tg < 8.0 and fb <= 0.0:
                is_dead = True
            if is_dead:
                val = cost * 3.0 + (4.0 if u.star >= 2 else 0.0) + tg * 0.4 + fb * 0.5
                if val < dead_lowest:
                    dead_lowest = val
                    dead_sell_act = act
        if dead_sell_act is not None:
            sold_u = p.bench[dead_sell_act - ActionCodec.SELL_BENCH_START]
            if sold_u is not None:
                self._sold_from_board_ids.add(sold_u.def_id)
            return dead_sell_act

        # (0b) Prevent 4/5-cost bench stagnation: cap DISTINCT off-board 1★ 4/5-cost champions
        #      (pairs count as 1 champ so they can complete 2★; excess off-synergy singletons get trimmed!).
        off_hc_bench = [
            (b_idx, u)
            for b_idx, u in enumerate(p.bench)
            if u is not None
            and mask[ActionCodec.SELL_BENCH_START + b_idx]
            and u.star == 1
            and u.def_id not in on_board
            and engine.unit_defs[u.def_id].cost >= 4
        ]
        distinct_off_hc = len({u.def_id for _, u in off_hc_bench})
        hc_cap = 1 if self._chasing_3star(engine, p) else (3 if self.strategy == "fast8" else 2)
        if distinct_off_hc > hc_cap:
            worst_idx, worst_u = min(
                off_hc_bench,
                key=lambda kv: (
                    engine.unit_defs[kv[1].def_id].cost * 10.0
                    + (16.0 if owned.get(kv[1].def_id, 0) >= 2 else 0.0)
                    + self._marginal_trait_gain_for_def(engine, p, kv[1].def_id)
                    + self._focus_trait_bonus(engine.unit_defs[kv[1].def_id], engine, p)
                ),
            )
            self._sold_from_board_ids.add(worst_u.def_id)
            return ActionCodec.SELL_BENCH_START + worst_idx

        # Check if we are 1..3g short of the next 10g interest bracket (below 50g)
        need_interest_gold = (
            p.gold < self.target_econ
            and (p.gold % 10) >= 7
            and stage >= 2
        )
        # Keep at least 2 empty bench slots open in Stage 3+ for 4/5-cost hits & upgrades
        need_space = (empty_slots == 0) or (stage >= 3 and empty_slots <= 1)

        if not (need_cash_now or need_interest_gold or need_space):
            return None

        best_sell_act = None
        lowest_val = 1e9
        for b_idx, u in enumerate(p.bench):
            act = ActionCodec.SELL_BENCH_START + b_idx
            if u is None or not mask[act]:
                continue
            cnt = owned.get(u.def_id, 0)
            udef = engine.unit_defs[u.def_id]
            # Strongly protect 4-cost and 5-cost units unless bench is completely 0-empty and nothing cheaper exists
            if udef.cost >= 4:
                if not (empty_slots == 0 or (desperate_hp and u.star == 1 and u.def_id not in on_board and cnt == 1)):
                    continue
            # When desperate (HP <= 15), liquidate even 2★ low-cost off-board bench units for immediate rolls,
            # while protecting 3★-close carries (cnt >= 7) and 2★ 4/5-cost units.
            if u.star >= 2:
                can_liquidate_2star = desperate_hp and u.star == 2 and udef.cost <= 3 and cnt < 7
                if not can_liquidate_2star:
                    continue
            if need_cash_now and not need_space:
                if cnt >= 7:
                    continue
                if not desperate_hp and cnt >= 2 and u.def_id in on_board:
                    continue
            if need_interest_gold and not need_space and not need_cash_now:
                if cnt >= 2 or u.def_id in on_board or udef.cost >= 4:
                    continue
                if ((p.gold + udef.cost) // 10) <= (p.gold // 10):
                    continue

            target_prot = (40.0 + cnt * 8.0) if u.def_id in reroll_targets else 0.0
            high_cost_prot = (55.0 if udef.cost == 5 else 35.0 if udef.cost == 4 else 0.0)
            val = (
                udef.cost * 3.0
                + high_cost_prot
                + (10.0 if cnt >= 2 else 0.0)
                + (8.0 if u.def_id in on_board else 0.0)
                + self._focus_trait_bonus(udef, engine, p) * 0.6
                + target_prot
            )
            val += self._marginal_trait_gain_for_def(engine, p, u.def_id) * 0.5
            if val < lowest_val:
                lowest_val = val
                best_sell_act = act

        if best_sell_act is not None:
            sold_u = p.bench[best_sell_act - ActionCodec.SELL_BENCH_START]
            if sold_u is not None:
                self._sold_from_board_ids.add(sold_u.def_id)
        return best_sell_act

    # ------------------------------------------------------------------
    # Main Entry Points: Discrete(98) Step & Full-Phase Execution
    # ------------------------------------------------------------------
    def select_action(self, engine: TFTGameEngine, player_id: int, mask: np.ndarray) -> int:
        self._sync_turn_state(engine, player_id)
        state = engine.state
        p = state.players[player_id]

        # 1. Carousel
        if state.phase == Phase.CAROUSEL:
            return self._select_carousel(engine, p, mask)

        # 2. Augment (with smart reroll)
        if state.phase == Phase.AUGMENT:
            return self._select_augment(engine, p, mask)

        # 3. Planning Phase Priority Cascade
        # (a) Fill open board slots with highest-value bench unit
        deploy_act = self._select_best_deploy(engine, p, mask)
        if deploy_act is not None:
            return deploy_act

        # (b) Upgrade weak board unit by swapping in strictly stronger bench unit
        swap_act = self._select_board_upgrade_swap(engine, p, mask)
        if swap_act is not None:
            return swap_act

        # (c) Smart role-matched item slamming & emblem equipping
        equip_act = self._select_item_equip(engine, p, mask)
        if equip_act is not None:
            return equip_act

        # (d) Full S18 Wisp evaluation
        if mask[ActionCodec.BUY_WISP] and self._should_buy_wisp(engine, p):
            return ActionCodec.BUY_WISP

        # (d2) Clear dead bench clutter if bench is full before shopping, so 4/5-cost hits are never blocked
        if sum(1 for u in p.bench if u is None) == 0:
            trim_act = self._select_bench_trim(engine, p, mask)
            if trim_act is not None:
                return trim_act

        # (e) Synergy- and pair-aware shop purchases
        buy_act = self._select_shop_buy(engine, p, mask)
        if buy_act is not None:
            return buy_act

        # (f) Tempo leveling & 50g excess XP
        if mask[ActionCodec.BUY_XP] and self._should_buy_xp(engine, p):
            return ActionCodec.BUY_XP

        # (g) Critical-HP emergency bench liquidation so we turn idle bench into roll gold BEFORE rolling!
        if p.hp <= 25 and engine.state.stage >= 3 and p.gold < 6:
            trim_act = self._select_bench_trim(engine, p, mask)
            if trim_act is not None:
                return trim_act

        # (h) Pair-density / Lv.8+ / Clutch rerolling
        if mask[ActionCodec.REROLL] and self._should_reroll(engine, p):
            return ActionCodec.REROLL

        # (i) Interest-threshold, critical-HP, or full-bench trimming
        trim_act = self._select_bench_trim(engine, p, mask)
        if trim_act is not None:
            return trim_act

        return ActionCodec.END_PLANNING

    def _optimize_positioning(self, engine: TFTGameEngine, player_id: int) -> None:
        """
        Arrange board units into TFT-optimal hexes via legal MOVE_UNIT actions:
          - Main tank (highest item/star/cost tank): Row 0 center (0,3)
          - Secondary tanks: Row 0 center-out (0,2/4/1/5)
          - Melee fighters (range <= 1): Row 0/1 flanks
          - Mid-range (range == 2): Row 1/2
          - Main carry (highest value range >= 3): Protected back corner (3,6), secondary carries adjacent
        """
        p = engine.state.players[player_id]
        if len(p.board) <= 1:
            return
        stage = engine.state.stage
        tanks: list[tuple[float, UnitInstance]] = []
        fighters: list[tuple[float, UnitInstance]] = []
        midrange: list[tuple[float, UnitInstance]] = []
        carries: list[tuple[float, UnitInstance]] = []
        for u in p.board.values():
            ud = engine.unit_defs[u.def_id]
            role = self._unit_role(ud)
            val = self._item_holder_value(ud, u, stage) + len(u.items) * 8.0
            if ud.attack_range <= 1:
                if role == "tank":
                    tanks.append((val, u))
                else:
                    fighters.append((val, u))
            elif ud.attack_range == 2:
                midrange.append((val, u))
            else:
                carries.append((val, u))
        for lst in (tanks, fighters, midrange, carries):
            lst.sort(key=lambda kv: -kv[0])

        tank_slots = [(0, 3), (0, 2), (0, 4), (0, 1), (0, 5), (0, 0), (0, 6), (1, 3), (1, 2), (1, 4)]
        fighter_slots = [(0, 1), (0, 5), (0, 0), (0, 6), (1, 2), (1, 4), (1, 1), (1, 5), (0, 2), (0, 4)]
        mid_slots = [(1, 3), (1, 2), (1, 4), (2, 2), (2, 4), (2, 3), (1, 1), (1, 5), (2, 1), (2, 5)]
        carry_slots = [(3, 6), (3, 5), (3, 0), (3, 4), (3, 1), (3, 3), (3, 2), (2, 6), (2, 5), (2, 0)]

        used: set[tuple[int, int]] = set()
        desired: dict[int, tuple[int, int]] = {}
        fallback_slots = [(r, c) for r in (0, 1, 2, 3) for c in (3, 2, 4, 1, 5, 0, 6)]

        def _assign(items: list[tuple[float, UnitInstance]], pref_slots: list[tuple[int, int]]) -> None:
            for _, u in items:
                placed = False
                for slot in pref_slots:
                    if slot not in used:
                        desired[u.uid] = slot
                        used.add(slot)
                        placed = True
                        break
                if not placed:
                    for slot in fallback_slots:
                        if slot not in used:
                            desired[u.uid] = slot
                            used.add(slot)
                            break

        _assign(tanks, tank_slots)
        _assign(fighters, fighter_slots)
        _assign(midrange, mid_slots)
        _assign(carries, carry_slots)

        # Apply legal swaps to match desired positions
        uid_to_pos = {u.uid: pos for pos, u in p.board.items()}
        for uid, dst in desired.items():
            src = uid_to_pos.get(uid)
            if src is None or src == dst:
                continue
            src_code = 9 + src[0] * 7 + src[1]
            dst_code = 9 + dst[0] * 7 + dst[1]
            other = p.board.get(dst)
            if engine.step(player_id, Action(ActionType.MOVE_UNIT, src_code, dst_code)):
                uid_to_pos[uid] = dst
                if other is not None:
                    uid_to_pos[other.uid] = src

    def _try_use_magnetic_remover(self, engine: TFTGameEngine, player_id: int) -> int:
        """Conserve Magnetic Removers for genuine main-carry/main-tank pivots and transfer items directly onto the target."""
        p = engine.state.players[player_id]
        if engine.state.phase != Phase.PLANNING or p.magnetic_removers <= 0 or not p.board:
            return 0

        stage = engine.state.stage
        reroll_targets = self._reroll_targets(engine, p)

        board_entries: list[tuple[int, UnitInstance, UnitDef, str, float]] = []
        for (r, c), u in p.board.items():
            udef = engine.unit_defs[u.def_id]
            role = self._unit_role(udef)
            val = self._item_holder_value(udef, u, stage)
            board_entries.append((9 + r * 7 + c, u, udef, role, val))

        def _is_true_core(udef: UnitDef, u: UnitInstance, src_cost: int) -> bool:
            if udef.cost >= 4:
                return True
            if u.star >= 3:
                return True
            if udef.cost == 3 and u.star >= 2 and src_cost <= 2:
                return True
            return False

        def _item_fits_dst(it_id: str, dst_role: str, dst_u: UnitInstance) -> bool:
            if "thieves_gloves" in dst_u.items:
                return False
            if it_id == "thieves_gloves":
                return len(dst_u.items) == 0
            idef = engine.item_defs.get(it_id, {})
            if idef.get("type") == "emblem":
                g_trait = idef.get("grants_trait")
                return bool(g_trait and g_trait not in engine.unit_defs[dst_u.def_id].traits)
            if self._ad_ap_mismatch_penalty(it_id, dst_role) < 0.0:
                return False
            return dst_role in _ITEM_ROLE_PREFS.get(it_id, set())

        best_score = 0.0
        best_src_code: Optional[int] = None
        best_dst_code: Optional[int] = None
        best_dst_role: str = ""

        # Collect candidate sources (bench + board)
        candidates: list[tuple[bool, int, UnitInstance]] = []
        for b_idx, u in enumerate(p.bench):
            if u is not None and u.items:
                candidates.append((False, b_idx, u))
        if stage >= 3:
            for code, u, _, _, _ in board_entries:
                if u.items:
                    candidates.append((True, code, u))

        for on_board, src_code, src_u in candidates:
            src_def = engine.unit_defs[src_u.def_id]
            src_role = self._unit_role(src_def)
            src_val = self._item_holder_value(src_def, src_u, stage)

            # Protect 3-star reroll carries / 3-star 3+ cost units from being stripped
            if on_board and src_u.star >= 3 and (src_u.def_id in reroll_targets or src_def.cost >= 3):
                continue

            completed_items = [
                it for it in src_u.items
                if engine.item_defs.get(it, {}).get("type") in ("completed", "emblem")
            ]
            if not completed_items:
                continue

            # Case 1: Completed item(s) stuck on bench -> move onto best matching core board unit
            if not on_board:
                if stage < 3 and p.magnetic_removers < 2:
                    continue
                for dst_code, dst_u, dst_def, dst_role, dst_val in board_entries:
                    if dst_u.uid == src_u.uid or "thieves_gloves" in dst_u.items:
                        continue
                    free_slots = 3 - len(dst_u.items)
                    if free_slots < 1:
                        continue
                    fit_items = [it for it in completed_items if _item_fits_dst(it, dst_role, dst_u)]
                    if not fit_items:
                        continue
                    # In Stage 3, require either 2+ items or moving onto a 2* / 4-cost unit
                    if stage == 3 and len(fit_items) < 2 and dst_def.cost < 4 and dst_u.star < 2 and p.magnetic_removers < 2:
                        continue
                    moved = min(free_slots, len(fit_items))
                    gain = 32.0 + dst_val * 0.9 + moved * 16.0 + len(dst_u.items) * 8.0
                    if gain > best_score:
                        best_score = gain
                        best_src_code = src_code
                        best_dst_code = dst_code
                        best_dst_role = dst_role
                continue

            # Case 2 (Stage 3+): Genuine main-carry / main-tank pivot on board
            has_mismatch = any(self._ad_ap_mismatch_penalty(it, src_role) < -40.0 for it in completed_items)
            for dst_code, dst_u, dst_def, dst_role, dst_val in board_entries:
                if dst_u.uid == src_u.uid or "thieves_gloves" in dst_u.items:
                    continue
                free_slots = 3 - len(dst_u.items)
                if free_slots < 1:
                    continue
                fit_items = [it for it in completed_items if _item_fits_dst(it, dst_role, dst_u)]
                if not fit_items:
                    continue

                moved = min(free_slots, len(fit_items))

                # Subcase 2a: Severe AD/AP mismatch rescue (only Stage 4+ or if carrying 2+ removers onto a strong carry)
                if has_mismatch:
                    mis_fit = [
                        it for it in fit_items
                        if self._ad_ap_mismatch_penalty(it, src_role) < -40.0
                    ]
                    if mis_fit and (stage >= 4 or p.magnetic_removers >= 2) and (dst_def.cost >= 3 or dst_u.star >= 2):
                        gain = 38.0 + dst_val * 0.8 + len(mis_fit) * 18.0 + len(dst_u.items) * 8.0
                        if gain > best_score:
                            best_score = gain
                            best_src_code = src_code
                            best_dst_code = dst_code
                            best_dst_role = dst_role
                        continue

                # Subcase 2b: Main carry / main tank pivot!
                # Target MUST be a real core unit (4-5 cost, 3-star, or 2-star 3-cost upgrading from 1-2 cost)
                if not _is_true_core(dst_def, dst_u, src_def.cost):
                    continue

                # Must be a strict, meaningful upgrade over the current holder
                is_strict_upgrade = (
                    dst_val >= src_val * 1.45
                    or (stage >= 4 and dst_def.cost >= src_def.cost + 2 and dst_val >= src_val * 1.15)
                )
                if not is_strict_upgrade:
                    continue

                # Don't burn a remover purely to move a single emblem
                non_emblem_fit = [
                    it for it in fit_items
                    if engine.item_defs.get(it, {}).get("type") == "completed"
                ]
                if not non_emblem_fit:
                    continue

                # Concentration gate:
                # 1) Moving >= 2 completed items directly onto the new core carry/tank (ideal pivot), OR
                # 2) src only holds 1 completed item and moving it completes a 2-3 item core carry/tank (Stage 4+, spare remover).
                # Never break apart a 2-3 item unit just to poach 1 item and scatter the rest!
                completes_core = (
                    stage >= 4
                    and p.magnetic_removers >= 2
                    and len(completed_items) == 1
                    and moved == 1
                    and len(dst_u.items) >= 1
                    and (len(dst_u.items) + moved) >= 2
                )
                if moved < 2 and not completes_core:
                    continue

                # Do not waste a remover if dst doesn't have enough slots to take at least 2 of src's fitting items
                if len(fit_items) >= 2 and free_slots < 2:
                    continue

                gain = (
                    (dst_val - src_val) * 1.6
                    + moved * 20.0
                    + (14.0 if (len(dst_u.items) + moved) == 3 else 0.0)
                    + (10.0 if dst_def.cost >= 4 else 0.0)
                )
                if gain >= 40.0 and gain > best_score:
                    best_score = gain
                    best_src_code = src_code
                    best_dst_code = dst_code
                    best_dst_role = dst_role

        if best_src_code is None or best_dst_code is None or best_score < 36.0:
            return 0

        bag_start = len(p.items)
        if not engine.step(player_id, Action(ActionType.USE_REMOVER, best_src_code)):
            return 0

        # Direct targeted transfer: equip all fitting stripped items DIRECTLY onto best_dst_code first
        # so the new main carry/tank is guaranteed to concentrate them instead of scattering!
        dst_u = engine._get_slot(p, best_dst_code)
        if dst_u is not None and engine.state.phase == Phase.PLANNING:
            # Equip completed/emblem items first, then matching components if space remains
            for pass_comp in (False, True):
                idx = bag_start
                while idx < len(p.items) and len(dst_u.items) < 3 and engine.state.phase == Phase.PLANNING:
                    it_id = p.items[idx]
                    idef = engine.item_defs.get(it_id, {})
                    is_comp = idef.get("type") == "component"
                    if is_comp != pass_comp:
                        idx += 1
                        continue
                    fits = (
                        (not is_comp and _item_fits_dst(it_id, best_dst_role, dst_u))
                        or (
                            is_comp
                            and best_dst_role in _COMPONENT_ROLE_PREFS.get(it_id, set())
                            and self._ad_ap_mismatch_penalty(it_id, best_dst_role) == 0.0
                        )
                    )
                    if fits:
                        ok = engine.step(player_id, Action(ActionType.EQUIP_ITEM, idx, best_dst_code))
                        if not ok:
                            idx += 1
                    else:
                        idx += 1

        # Equip any remaining unequipped items (e.g. leftover tank item from a mixed placeholder) normally
        for _ in range(8):
            if not p.items or engine.state.phase != Phase.PLANNING:
                break
            eq_mask = ActionCodec.action_masks(engine, player_id, allow_aug_reroll=False)
            eq_act = self._select_item_equip(engine, p, eq_mask)
            if eq_act is None:
                break
            if not engine.step(player_id, ActionCodec.decode(engine, player_id, eq_act)):
                break

        return 1

    def act_full_phase(self, engine: TFTGameEngine, player_id: int, max_actions: int = 40) -> None:
        """Allow EconExpertPolicy to also serve directly as a strong opponent bot in simulation."""
        p = engine.state.players[player_id]
        if not p.alive or p.planning_done:
            return
        aug_rerolls_left = 1
        for _ in range(max_actions):
            if not p.alive or p.planning_done:
                break
            mask = ActionCodec.action_masks(engine, player_id, allow_aug_reroll=(aug_rerolls_left > 0))
            act_id = self.select_action(engine, player_id, mask)
            if ActionCodec.REROLL_AUG_START <= act_id < ActionCodec.REROLL_AUG_START + 3:
                aug_rerolls_left = max(0, aug_rerolls_left - 1)
            if act_id == ActionCodec.END_PLANNING and engine.state.phase == Phase.PLANNING:
                self._try_use_magnetic_remover(engine, player_id)
                self._optimize_positioning(engine, player_id)
            action = ActionCodec.decode(engine, player_id, act_id)
            ok = engine.step(player_id, action)
            if not ok or act_id == ActionCodec.END_PLANNING or engine.state.phase != Phase.PLANNING:
                if engine.state.phase != Phase.AUGMENT or not (
                    ActionCodec.REROLL_AUG_START <= act_id < ActionCodec.REROLL_AUG_START + 3
                ):
                    break
        if engine.state.phase == Phase.PLANNING and p.alive and not p.planning_done:
            self._try_use_magnetic_remover(engine, player_id)
            self._optimize_positioning(engine, player_id)
            engine.step(player_id, Action(ActionType.END_PLANNING))
