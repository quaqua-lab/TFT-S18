"""Gymnasium-compatible TFT S18 environment supporting Curriculum OpponentPool and PBRS rewards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tft_s18.core.engine import TFTGameEngine
from tft_s18.core.power_score import compute_board_power_score
from tft_s18.core.types import Phase
from .action_space import ActionCodec
from .bots import HeuristicBot
from .obs_encoder import ObservationEncoder
from .rewards import RewardConfig, RewardShaper
from .self_play import OpponentPolicy, OpponentPool

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False

    class _FallbackBox:
        def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype: Any) -> None:
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    class _FallbackDiscrete:
        def __init__(self, n: int) -> None:
            self.n = n

    class _FallbackEnv:
        metadata: dict[str, Any] = {}


class TFTS18Env(gym.Env if _HAS_GYM else _FallbackEnv):  # type: ignore[misc]
    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: str | Path,
        agent_id: int = 0,
        max_actions_per_round: int = 25,
        max_aug_rerolls: int = 1,
        reward_config: RewardConfig | None = None,
        opponent_pool: OpponentPool | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.engine = TFTGameEngine(config_path=config_path, seed=seed)
        self.agent_id = agent_id
        self.max_actions_per_round = max_actions_per_round
        self.max_aug_rerolls = max_aug_rerolls
        self.opponent_pool = opponent_pool

        self.encoder = ObservationEncoder(self.engine)
        self.reward_shaper = RewardShaper(reward_config)
        self.bots: dict[int, OpponentPolicy] = self._init_opponents()

        if _HAS_GYM:
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.encoder.obs_dim,), dtype=np.float32
            )
            self.action_space = spaces.Discrete(ActionCodec.NUM_ACTIONS)
        else:
            self.observation_space = _FallbackBox(
                low=-1.0, high=1.0, shape=(self.encoder.obs_dim,), dtype=np.float32
            )
            self.action_space = _FallbackDiscrete(ActionCodec.NUM_ACTIONS)

        self._planning_actions_this_round = 0
        self._aug_rerolls_this_phase = 0
        self._last_power_score: float = 0.0
        self._max_star_upgrades: int = 0
        self._last_power_detail: dict[str, float] = {'total': 0.0, 'roster': 0.0, 'combat_eff': 0.0, 'items': 0.0, 'synergy_econ': 0.0}

    def _init_opponents(self) -> dict[int, OpponentPolicy]:
        if self.opponent_pool is not None:
            return self.opponent_pool.sample_opponents(agent_id=self.agent_id)
        return {
            pid: HeuristicBot(econ_floor=20 + (pid % 3) * 15)
            for pid in range(8)
            if pid != self.agent_id
        }

    def action_masks(self) -> np.ndarray:
        return ActionCodec.action_masks(
            self.engine,
            self.agent_id,
            allow_aug_reroll=(self._aug_rerolls_this_phase < self.max_aug_rerolls),
            force_end_planning=(self._planning_actions_this_round >= self.max_actions_per_round),
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self.engine.reset(seed=seed)
        self.bots = self._init_opponents()
        self._planning_actions_this_round = 0
        self._aug_rerolls_this_phase = 0
        self._last_power_score = 0.0
        self._max_star_upgrades = 0
        self._last_power_detail = {'total': 0.0, 'roster': 0.0, 'combat_eff': 0.0, 'items': 0.0, 'synergy_econ': 0.0}
        obs = self.encoder.encode(self.engine, self.agent_id)
        return obs, self._build_info()

    def _count_active_traits(self, p: Any) -> int:
        counts = self.engine.player_trait_counts(p)
        active = 0
        for tr, cnt in counts.items():
            tdef = self.engine.config["traits"].get(tr)
            if tdef:
                for bp in tdef["breakpoints"]:
                    if cnt >= bp:
                        active += 1
        return active

    def _board_potential(self, p: Any, active_traits: int | None = None) -> float:
        """Compact combat potential combining deployed unit strength, items, and active trait tiers."""
        pot = 0.0
        for u in p.board.values():
            cost = self.engine.unit_defs[u.def_id].cost
            star_w = 1.0 if u.star == 1 else (2.2 if u.star == 2 else 4.5)
            pot += (0.5 + 0.35 * cost) * star_w + 0.3 * len(u.items)
        n_tr = self._count_active_traits(p) if active_traits is None else active_traits
        pot += 0.6 * n_tr
        return pot

    def step(
        self, action_id: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        p = self.engine.state.players[self.agent_id]
        prev_hp = p.hp
        prev_streak = p.streak
        prev_turn = self.engine.state.turn_count
        prev_stage = self.engine.state.stage
        prev_stars = self._max_star_upgrades
        prev_pot = self._board_potential(p)

        if self.engine.state.phase == Phase.PLANNING:
            self._planning_actions_this_round += 1
        elif (
            self.engine.state.phase == Phase.AUGMENT
            and ActionCodec.REROLL_AUG_START <= action_id < ActionCodec.REROLL_AUG_START + 3
        ):
            self._aug_rerolls_this_phase += 1

        is_sell_board = (
            ActionCodec.SELL_BOARD_START <= action_id < ActionCodec.SELL_BOARD_START + 28
        )
        action = ActionCodec.decode(self.engine, self.agent_id, int(action_id))
        legal = self.engine.step(self.agent_id, action)

        sold_board_below_cap = (
            legal and is_sell_board and (self.engine.player_slots_used(p) < p.level)
        )

        # Check unfilled deployable slots right as planning finishes
        empty_slots_at_end = 0
        if p.planning_done and p.alive:
            open_slots = max(0, p.level - self.engine.player_slots_used(p))
            if open_slots > 0:
                deployable = sum(
                    1
                    for u in p.bench
                    if u is not None and self.engine.unit_defs[u.def_id].team_slots <= open_slots
                )
                empty_slots_at_end = min(open_slots, deployable)

        self._step_bots_until_agent_turn()

        if self.engine.state.turn_count != prev_turn:
            self._planning_actions_this_round = 0
            self._aug_rerolls_this_phase = 0

        terminated = (self.engine.state.phase == Phase.GAME_OVER) or (not p.alive)
        if terminated and self.opponent_pool is not None:
            opp_places = {
                other.player_id: other.placement
                for other in self.engine.state.players
                if other.player_id != self.agent_id
            }
            self.opponent_pool.record_match_result(p.placement, opp_places)
        truncated = False
        round_ended = self.engine.state.turn_count != prev_turn or terminated

        prev_power = self._last_power_score
        if round_ended and p.alive and p.board:
            self._last_power_detail = compute_board_power_score(self.engine, self.agent_id)
            self._last_power_score = self._last_power_detail["total"]
        elif round_ended and not p.alive and self._last_power_score <= 0.0:
            self._last_power_detail = compute_board_power_score(self.engine, self.agent_id)
            self._last_power_score = self._last_power_detail["total"]
        cur_power = self._last_power_score

        all_u = list(p.board.values()) + [u for u in p.bench if u is not None]
        cur_upgrades = sum(1 for u in all_u if u.star == 2) + 3 * sum(1 for u in all_u if u.star >= 3)
        if cur_upgrades > self._max_star_upgrades:
            self._max_star_upgrades = cur_upgrades
        cur_active_traits = self._count_active_traits(p) if p.alive else 0
        cur_pot = self._board_potential(p, active_traits=cur_active_traits) if p.alive else 0.0
        reward = self.reward_shaper.step_reward(
            prev_hp=prev_hp,
            prev_stars=prev_stars,
            prev_streak=prev_streak,
            player=p,
            stage=prev_stage,
            active_traits=cur_active_traits,
            sold_board_below_cap=sold_board_below_cap,
            round_ended=round_ended,
            episode_done=terminated,
            prev_board_potential=prev_pot,
            cur_board_potential=cur_pot,
            empty_slots_at_end=empty_slots_at_end,
            prev_power_score=prev_power,
            cur_power_score=cur_power,
        )
        if not legal:
            reward -= 0.05

        obs = self.encoder.encode(self.engine, self.agent_id)
        info = self._build_info()
        info["legal_action"] = legal
        return obs, reward, terminated, truncated, info

    def _step_bots_until_agent_turn(self) -> None:
        while self.engine.state.phase != Phase.GAME_OVER:
            agent = self.engine.state.players[self.agent_id]
            if agent.alive and not agent.planning_done:
                break
            for pid, bot in self.bots.items():
                if self.engine.state.phase == Phase.GAME_OVER:
                    break
                if self.engine.state.players[pid].alive and not self.engine.state.players[pid].planning_done:
                    bot.act_full_phase(self.engine, pid)
            if not agent.alive:
                break

    def _build_info(self) -> dict[str, Any]:
        p = self.engine.state.players[self.agent_id]
        return {
            "stage": f"{self.engine.state.stage}-{self.engine.state.round_in_stage}",
            "phase": self.engine.state.phase.value,
            "hp": p.hp,
            "gold": p.gold,
            "level": p.level,
            "placement": p.placement,
            "board_power": round(self._last_power_score, 2),
            "board_power_detail": dict(self._last_power_detail),
        }
