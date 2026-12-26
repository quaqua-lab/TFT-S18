"""Rich 435-dim information-hiding observation encoder with shared-pool & lobby scouting for TFT S18."""

from __future__ import annotations

import numpy as np

from tft_s18.core.economy import EconomyRules
from tft_s18.core.engine import TFTGameEngine
from tft_s18.core.types import Phase

_S_TIER_COMPONENTS = {"bf_sword", "recurve_bow", "needlessly_large_rod", "giant_belt", "tear"}
_TANK_ITEMS = {
    "chain_vest", "negatron_cloak", "giant_belt", "warmog", "gargoyle",
    "bramble_vest", "dragons_claw", "sunfire_cape", "redemption",
    "steadfast_heart", "protectors_vow", "crownguard", "ionic_spark", "evenshroud",
}
_CREST_TO_TRAIT = {
    "grant_blossom_emblem": "Blossom",
    "grant_elderwood_emblem": "Elderwood",
    "grant_inferno_emblem": "Inferno",
    "grant_coven_emblem": "Coven",
    "grant_blackthorn_emblem": "Blackthorn",
    "grant_lunar_emblem": "Lunar",
}


class ObservationEncoder:
    """
    Encodes the ego player's observable state into a bounded float32 vector in [-1, 1] (435 dims):
      -  20 global scalars (economy, interest gap, XP gap, streak, frontline/2* ratios, pairs, Blossom refund)
      -  35 own trait progress bars
      -  35 lobby contested-trait scouting bars (fraction of alive opponents playing each trait >= 2)
      -  28 * 6 = 168 board hex entity features (occupied, cost, star, n_items, is_melee, combinable_with_item0)
      -   9 * 6 =  54 bench slot entity features (occupied, cost, star, marginal_trait_gain, pair/board, pool_rem)
      -   5 * 6 =  30 shop slot entity features (avail, cost, owned_copies, marginal_trait_gain, is_melee, pool_rem)
      -   7 wisp offer features (active, raw_cost, net_cost, category flags)
      -   6 item inventory features (count, is_comp, is_emblem, can_combine, offensive/tank tags)
      -   3 * 6 =  18 augment offer features (active, tier, econ/combat/item/crest-synergy tags)
      -   9 * 3 =  27 carousel offer features (champ_cost, pair_signal, component_combo_signal)
      -   7 * 5 =  35 opponent summary features (alive, hp, level, gold, board_power_norm)
    Total: 435 dimensions. Exposes `self.layout` slices for Entity-Attention feature extractors.
    """

    def __init__(self, engine: TFTGameEngine) -> None:
        self.trait_names = sorted(engine.config["traits"].keys())
        self.n_traits = len(self.trait_names)
        self.trait_max_bp = {
            t: float(max(engine.config["traits"][t]["breakpoints"]))
            for t in self.trait_names
        }
        # Exact slice boundaries for Entity-Attention / Set Transformer networks
        c = 0
        self.layout: dict[str, tuple[int, int]] = {}
        for name, size in [
            ("globals", 20),
            ("own_traits", self.n_traits),
            ("lobby_traits", self.n_traits),
            ("board", 28 * 6),
            ("bench", 9 * 6),
            ("shop", 5 * 6),
            ("wisp", 7),
            ("items", 6),
            ("augments", 3 * 6),
            ("carousel", 9 * 3),
            ("opponents", 7 * 5),
        ]:
            self.layout[name] = (c, c + size)
            c += size
        self.obs_dim = c
        self._opp_cache_key: tuple[int, int, int, str] | None = None
        self._opp_lobby_cache = np.zeros(self.n_traits, dtype=np.float32)
        self._opp_summary_cache = np.zeros(7 * 5, dtype=np.float32)

    @staticmethod
    def _pool_remaining_ratio(engine: TFTGameEngine, def_id: str) -> float:
        cost = engine.unit_defs[def_id].cost
        max_copies = float(engine.pool.pool_sizes.get(cost, 10))
        rem = float(engine.pool.counts.get(def_id, 0))
        return min(1.0, max(0.0, rem / max(1.0, max_copies)))

    @staticmethod
    def _marginal_trait_signal(
        engine: TFTGameEngine,
        cur_counts: dict[str, int],
        on_board_defs: set[str],
        def_id: str,
    ) -> float:
        """Fast normalized signal [0, 1] of whether adding def_id activates or approaches a breakpoint."""
        if def_id in on_board_defs:
            return 0.0
        udef = engine.unit_defs[def_id]
        traits_cfg = engine.config["traits"]
        gain = 0.0
        for tr in udef.traits:
            bps = traits_cfg.get(tr, {}).get("breakpoints", [])
            if not bps:
                continue
            cur = cur_counts.get(tr, 0)
            nxt = cur + 1 + udef.extra_trait_counts.get(tr, 0)
            if len(bps) == 1 and bps[0] == 1:
                gain += 0.45
                continue
            for bp in bps:
                if cur < bp <= nxt:
                    gain += 0.65
                elif nxt == bp - 1:
                    gain += 0.25
        return min(1.0, gain)

    def encode(self, engine: TFTGameEngine, player_id: int) -> np.ndarray:
        state = engine.state
        p = state.players[player_id]
        vec = np.zeros(self.obs_dim, dtype=np.float32)
        cursor = 0

        trait_counts = engine.player_trait_counts(p)
        on_board_defs = {u.def_id for u in p.board.values()}

        owned_copies: dict[str, int] = {}
        for u in p.board.values():
            owned_copies[u.def_id] = owned_copies.get(u.def_id, 0) + (3 ** (u.star - 1))
        for u in p.bench:
            if u is not None:
                owned_copies[u.def_id] = owned_copies.get(u.def_id, 0) + (3 ** (u.star - 1))

        pair_count = sum(1 for c in owned_copies.values() if c in (2, 5, 8))
        board_len = max(1, len(p.board))
        frontline_ratio = (
            sum(1 for u in p.board.values() if engine.unit_defs[u.def_id].attack_range <= 1) / board_len
            if p.board
            else 0.0
        )
        two_star_ratio = (
            sum(1 for u in p.board.values() if u.star >= 2) / board_len if p.board else 0.0
        )
        blossom_refund = 1.0 if trait_counts.get("Blossom", 0) >= 7 else 0.0
        gold_to_next_interest = (10 - (p.gold % 10)) / 10.0 if p.gold < 50 else 0.0
        req_xp = float(engine.economy.xp_to_level.get(p.level, 1))
        xp_needed = max(0.0, req_xp - float(p.xp))

        # 1. Global scalars (20)
        vec[cursor : cursor + 20] = [
            state.stage / 8.0,
            state.round_in_stage / 7.0,
            1.0 if state.phase == Phase.CAROUSEL else 0.0,
            1.0 if state.phase == Phase.AUGMENT else 0.0,
            1.0 if state.phase == Phase.PLANNING else 0.0,
            max(0.0, p.hp) / 100.0,
            min(100.0, float(p.gold)) / 100.0,
            EconomyRules.interest(p.gold) / 5.0,
            gold_to_next_interest,
            p.level / 10.0,
            min(1.0, p.xp / max(1.0, req_xp)),
            min(1.0, xp_needed / 84.0),
            max(-1.0, min(1.0, p.streak / 6.0)),
            min(1.0, engine.player_slots_used(p) / max(1.0, float(p.level))),
            min(5.0, float(p.free_rerolls)) / 5.0,
            min(1.0, p.wisps_bought_this_round / 2.0),
            frontline_ratio,
            two_star_ratio,
            min(1.0, pair_count / 5.0),
            blossom_refund,
        ]
        cursor += 20

        # 2. Own traits (35)
        for i, tr in enumerate(self.trait_names):
            vec[cursor + i] = min(1.0, trait_counts.get(tr, 0) / self.trait_max_bp[tr])
        cursor += self.n_traits

        # 3. Lobby contested-trait scouting (35) — cached per (turn_count, phase)
        cache_key = (id(engine), player_id, state.turn_count, state.phase.value)
        if cache_key != self._opp_cache_key:
            self._opp_cache_key = cache_key
            self._opp_lobby_cache.fill(0.0)
            self._opp_summary_cache.fill(0.0)
            alive_opps = [o for o in state.players if o.player_id != player_id and o.alive]
            if alive_opps:
                opp_trait_hits: dict[str, int] = {}
                for o in alive_opps:
                    oc = engine.player_trait_counts(o)
                    for tr, cnt in oc.items():
                        if cnt >= 2:
                            opp_trait_hits[tr] = opp_trait_hits.get(tr, 0) + 1
                denom = float(len(alive_opps))
                for i, tr in enumerate(self.trait_names):
                    self._opp_lobby_cache[i] = opp_trait_hits.get(tr, 0) / denom
            opp_idx = 0
            for other in state.players:
                if other.player_id == player_id:
                    continue
                base = opp_idx * 5
                self._opp_summary_cache[base] = 1.0 if other.alive else 0.0
                self._opp_summary_cache[base + 1] = max(0.0, other.hp) / 100.0
                self._opp_summary_cache[base + 2] = other.level / 10.0
                self._opp_summary_cache[base + 3] = min(100.0, float(other.gold)) / 100.0
                if other.alive and other.board:
                    pwr = sum(
                        engine.unit_defs[u.def_id].cost * (1.0 if u.star == 1 else (2.2 if u.star == 2 else 4.5))
                        for u in other.board.values()
                    )
                    self._opp_summary_cache[base + 4] = min(1.0, pwr / 65.0)
                opp_idx += 1
        vec[cursor : cursor + self.n_traits] = self._opp_lobby_cache
        cursor += self.n_traits

        # Item[0] info for board combinability
        first_item = p.items[0] if p.items else None
        first_is_comp = (
            first_item is not None and engine.item_defs[first_item].get("type") == "component"
        )

        # 4. Board hexes (28 * 6 = 168)
        can_combine_any = False
        for (r, c), u in p.board.items():
            udef = engine.unit_defs[u.def_id]
            base = cursor + (r * 7 + c) * 6
            vec[base] = 1.0
            vec[base + 1] = udef.cost / 5.0
            vec[base + 2] = u.star / 3.0
            vec[base + 3] = len(u.items) / 3.0
            vec[base + 4] = 1.0 if udef.attack_range <= 1 else 0.0
            comb = False
            if first_is_comp and first_item is not None and len(u.items) < 3:
                for held in u.items:
                    if engine.item_defs[held].get("type") == "component":
                        if (held, first_item) in engine.recipes or (first_item, held) in engine.recipes:
                            comb = True
                            can_combine_any = True
                            break
            vec[base + 5] = 1.0 if comb else 0.0
        cursor += 28 * 6

        # 5. Bench slots (9 * 6 = 54)
        for i, u in enumerate(p.bench):
            if u is not None:
                udef = engine.unit_defs[u.def_id]
                base = cursor + i * 6
                vec[base] = 1.0
                vec[base + 1] = udef.cost / 5.0
                vec[base + 2] = u.star / 3.0
                vec[base + 3] = self._marginal_trait_signal(engine, trait_counts, on_board_defs, u.def_id)
                vec[base + 4] = 1.0 if (u.def_id in on_board_defs or owned_copies.get(u.def_id, 0) >= 2) else 0.0
                vec[base + 5] = self._pool_remaining_ratio(engine, u.def_id)
        cursor += 9 * 6

        # 6. Shop slots (5 * 6 = 30)
        for idx, cid in enumerate(p.shop):
            if idx == 4 and p.active_wisp_offer is not None:
                continue
            if cid is not None:
                udef = engine.unit_defs[cid]
                base = cursor + idx * 6
                vec[base] = 1.0
                vec[base + 1] = udef.cost / 5.0
                vec[base + 2] = min(1.0, owned_copies.get(cid, 0) / 2.0)
                vec[base + 3] = self._marginal_trait_signal(engine, trait_counts, on_board_defs, cid)
                vec[base + 4] = 1.0 if udef.attack_range <= 1 else 0.0
                vec[base + 5] = self._pool_remaining_ratio(engine, cid)
        cursor += 5 * 6

        # 7. Wisp offer (7)
        if p.active_wisp_offer is not None:
            w = p.active_wisp_offer
            raw_c = float(w["cost"])
            net_c = max(0.0, raw_c - (4.0 if blossom_refund > 0.5 else 0.0))
            cat = w["category"]
            vec[cursor] = 1.0
            vec[cursor + 1] = min(1.0, raw_c / 10.0)
            vec[cursor + 2] = min(1.0, net_c / 10.0)
            vec[cursor + 3] = 1.0 if cat == "combat" else 0.0
            vec[cursor + 4] = 1.0 if cat in ("gold_xp", "shop") else 0.0
            vec[cursor + 5] = 1.0 if cat in ("item", "champion") else 0.0
            vec[cursor + 6] = 1.0 if cat in ("risky", "misc") else 0.0
        cursor += 7

        # 8. Item inventory (6)
        vec[cursor] = min(1.0, len(p.items) / 10.0)
        if first_item is not None:
            idef = engine.item_defs[first_item]
            is_emblem = bool(idef.get("grants_trait"))
            vec[cursor + 1] = 1.0 if first_is_comp else 0.0
            vec[cursor + 2] = 1.0 if is_emblem else 0.0
            vec[cursor + 3] = 1.0 if can_combine_any else 0.0
            vec[cursor + 4] = 1.0 if (not is_emblem and first_item not in _TANK_ITEMS) else 0.0
            vec[cursor + 5] = 1.0 if first_item in _TANK_ITEMS else 0.0
        cursor += 6

        # 9. Augment offers (3 * 6 = 18)
        if state.phase == Phase.AUGMENT:
            tier_map = {"silver": 1.0 / 3.0, "gold": 2.0 / 3.0, "prismatic": 1.0}
            for i, aug in enumerate(p.augment_offers[:3]):
                base = cursor + i * 6
                eff = aug.get("effect", "")
                vec[base] = 1.0
                vec[base + 1] = tier_map.get(aug.get("tier", "silver"), 0.33)
                vec[base + 2] = 1.0 if ("gold" in eff or "xp" in eff or "reroll" in eff or "streak" in eff) else 0.0
                vec[base + 3] = 1.0 if ("team_" in eff or "heal_" in eff) else 0.0
                vec[base + 4] = 1.0 if ("component" in eff or "thieves" in eff or "belt" in eff or "lux" in eff or "3star" in eff or "cost" in eff) else 0.0
                if eff in _CREST_TO_TRAIT:
                    tr = _CREST_TO_TRAIT[eff]
                    vec[base + 5] = min(1.0, (trait_counts.get(tr, 0) + 1) / 4.0)
                elif "emblem" in eff:
                    vec[base + 5] = 0.4
        cursor += 3 * 6

        # 10. Carousel offers (9 * 3 = 27)
        if state.phase == Phase.CAROUSEL:
            avail_comps = [it for it in p.items if engine.item_defs.get(it, {}).get("type") == "component"]
            for u in p.board.values():
                for it in u.items:
                    if engine.item_defs.get(it, {}).get("type") == "component":
                        avail_comps.append(it)
            for i, (cid, item_id) in enumerate(state.carousel_pool[:9]):
                base = cursor + i * 3
                vec[base] = engine.unit_defs[cid].cost / 5.0
                cnt = owned_copies.get(cid, 0)
                vec[base + 1] = 1.0 if cnt in (2, 5, 8) else (0.5 if cnt >= 1 else 0.0)
                can_combo = any(
                    (item_id, ex) in engine.recipes or (ex, item_id) in engine.recipes
                    for ex in avail_comps
                )
                vec[base + 2] = 1.0 if can_combo else (0.5 if item_id in _S_TIER_COMPONENTS else 0.0)
        cursor += 9 * 3

        # 11. Opponents (7 * 5 = 35) — reuse cached summary
        vec[cursor : cursor + 35] = self._opp_summary_cache

        return vec
