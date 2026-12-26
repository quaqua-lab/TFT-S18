"""Phase-aware Discrete(98) action codec and strict MaskablePPO action masking."""

from __future__ import annotations

import numpy as np

from tft_s18.core.engine import TFTGameEngine
from tft_s18.core.types import Action, ActionType, Phase, PlayerState


class ActionCodec:
    NUM_ACTIONS = 98

    END_PLANNING = 0
    REROLL = 1
    BUY_XP = 2
    BUY_SHOP_START = 3       # 5
    BUY_WISP = 8             # 1
    SELL_BENCH_START = 9     # 9
    SELL_BOARD_START = 18    # 28
    DEPLOY_BENCH_START = 46  # 9
    EQUIP_BOARD_START = 55   # 28
    PICK_AUG_START = 83      # 3
    REROLL_AUG_START = 86    # 3
    PICK_CAROUSEL_START = 89 # 9

    @classmethod
    def _find_deploy_hex(cls, engine: TFTGameEngine, p: PlayerState, bench_idx: int) -> int | None:
        unit = p.bench[bench_idx]
        if unit is None:
            return None
        udef = engine.unit_defs[unit.def_id]
        if engine.player_slots_used(p) + udef.team_slots > p.level:
            return None
        rng = udef.attack_range
        is_tank = rng <= 1 and (
            udef.skill_type == "shield"
            or udef.hp >= 700
            or bool(set(udef.traits) & {"Vanguard", "Juggernaut", "Brawler", "Defender", "Monolith", "Old Growth"})
        )
        if is_tank:
            # Frontline tanks: Row 0 center-out
            row_order = (0, 1, 2, 3)
            col_order = (3, 2, 4, 1, 5, 0, 6)
        elif rng <= 1:
            # Melee fighters: Row 0-1 flanks
            row_order = (0, 1, 2, 3)
            col_order = (1, 5, 2, 4, 0, 6, 3)
        elif rng == 2:
            # Mid-range units: Row 1-2
            row_order = (1, 2, 0, 3)
            col_order = (2, 4, 1, 5, 3, 0, 6)
        else:
            # Ranged carries/casters: Row 3 protected corners inward
            row_order = (3, 2, 1, 0)
            col_order = (6, 0, 5, 1, 4, 2, 3)
        for r in row_order:
            for c in col_order:
                if (r, c) not in p.board:
                    return 9 + r * 7 + c
        return None

    @classmethod
    def _can_equip_first_item(cls, engine: TFTGameEngine, p: PlayerState, hex_idx: int) -> bool:
        if not p.items:
            return False
        pos = (hex_idx // 7, hex_idx % 7)
        unit = p.board.get(pos)
        if unit is None:
            return False
        return engine.can_equip_item(unit, p.items[0], allow_combine=True)

    @classmethod
    def decode(cls, engine: TFTGameEngine, player_id: int, action_id: int) -> Action:
        p = engine.state.players[player_id]
        if action_id == cls.END_PLANNING:
            return Action(ActionType.END_PLANNING)
        if action_id == cls.REROLL:
            return Action(ActionType.REROLL)
        if action_id == cls.BUY_XP:
            return Action(ActionType.BUY_XP)
        if cls.BUY_SHOP_START <= action_id < cls.BUY_SHOP_START + 5:
            return Action(ActionType.BUY_SHOP, action_id - cls.BUY_SHOP_START)
        if action_id == cls.BUY_WISP:
            return Action(ActionType.BUY_WISP)
        if cls.SELL_BENCH_START <= action_id < cls.SELL_BENCH_START + 9:
            return Action(ActionType.SELL_UNIT, 0, action_id - cls.SELL_BENCH_START)
        if cls.SELL_BOARD_START <= action_id < cls.SELL_BOARD_START + 28:
            return Action(ActionType.SELL_UNIT, 1, action_id - cls.SELL_BOARD_START)
        if cls.DEPLOY_BENCH_START <= action_id < cls.DEPLOY_BENCH_START + 9:
            b_idx = action_id - cls.DEPLOY_BENCH_START
            dst = cls._find_deploy_hex(engine, p, b_idx)
            if dst is None:
                return Action(ActionType.END_PLANNING)
            return Action(ActionType.MOVE_UNIT, b_idx, dst)
        if cls.EQUIP_BOARD_START <= action_id < cls.EQUIP_BOARD_START + 28:
            hex_idx = action_id - cls.EQUIP_BOARD_START
            return Action(ActionType.EQUIP_ITEM, 0, 9 + hex_idx)
        if cls.PICK_AUG_START <= action_id < cls.PICK_AUG_START + 3:
            return Action(ActionType.PICK_AUGMENT, action_id - cls.PICK_AUG_START)
        if cls.REROLL_AUG_START <= action_id < cls.REROLL_AUG_START + 3:
            return Action(ActionType.REROLL_AUGMENT, action_id - cls.REROLL_AUG_START)
        if cls.PICK_CAROUSEL_START <= action_id < cls.PICK_CAROUSEL_START + 9:
            return Action(ActionType.PICK_CAROUSEL, action_id - cls.PICK_CAROUSEL_START)
        raise ValueError(f"Unknown action_id: {action_id}")

    @classmethod
    def action_masks(
        cls,
        engine: TFTGameEngine,
        player_id: int,
        allow_aug_reroll: bool = True,
        force_end_planning: bool = False,
    ) -> np.ndarray:
        mask = np.zeros(cls.NUM_ACTIONS, dtype=bool)
        state = engine.state
        p = state.players[player_id]
        if not p.alive or state.phase == Phase.GAME_OVER or p.planning_done:
            mask[cls.END_PLANNING] = True
            return mask

        if state.phase == Phase.CAROUSEL:
            n = min(9, len(state.carousel_pool))
            mask[cls.PICK_CAROUSEL_START : cls.PICK_CAROUSEL_START + n] = True
            return mask

        if state.phase == Phase.AUGMENT:
            n = min(3, len(p.augment_offers))
            mask[cls.PICK_AUG_START : cls.PICK_AUG_START + n] = True
            if allow_aug_reroll:
                mask[cls.REROLL_AUG_START : cls.REROLL_AUG_START + n] = True
            return mask

        if state.phase == Phase.PLANNING:
            mask[cls.END_PLANNING] = True
            if force_end_planning:
                return mask

            if p.free_rerolls > 0 or p.gold >= 2:
                mask[cls.REROLL] = True
            if p.gold >= 4 and p.level < 10:
                mask[cls.BUY_XP] = True

            slots_used = engine.player_slots_used(p)
            bench_open = None in p.bench
            for idx in range(5):
                if idx == 4 and p.active_wisp_offer is not None:
                    continue
                cid = p.shop[idx]
                if cid is None:
                    continue
                udef = engine.unit_defs[cid]
                has_space = bench_open or (slots_used + udef.team_slots <= p.level)
                if p.gold >= udef.cost and (has_space or engine._can_merge_immediately(p, cid)):
                    mask[cls.BUY_SHOP_START + idx] = True

            if engine.can_buy_wisp(p):
                mask[cls.BUY_WISP] = True

            for b_idx, unit in enumerate(p.bench):
                if unit is not None:
                    mask[cls.SELL_BENCH_START + b_idx] = True
                    if cls._find_deploy_hex(engine, p, b_idx) is not None:
                        mask[cls.DEPLOY_BENCH_START + b_idx] = True

            for (r, c) in p.board.keys():
                hex_idx = r * 7 + c
                mask[cls.SELL_BOARD_START + hex_idx] = True
                if cls._can_equip_first_item(engine, p, hex_idx):
                    mask[cls.EQUIP_BOARD_START + hex_idx] = True

        return mask
