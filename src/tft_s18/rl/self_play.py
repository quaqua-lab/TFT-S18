"""8-player PFSP (Prioritized Fictitious Self-Play) + Elo Ladder OpponentPool for TFT S18."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from tft_s18.core.engine import TFTGameEngine
from tft_s18.core.types import Phase
from .action_space import ActionCodec
from .bots import EconExpertPolicy, HeuristicBot
from .obs_encoder import ObservationEncoder


class OpponentPolicy(Protocol):
    def act_full_phase(self, engine: TFTGameEngine, player_id: int) -> None: ...


class RandomMaskedPolicy:
    """Fast masked-random opponent for smoke testing and diversity."""

    def __init__(self, seed: int = 0, max_actions_per_round: int = 25) -> None:
        self.rng = np.random.default_rng(seed)
        self.max_actions = max_actions_per_round

    def act_full_phase(self, engine: TFTGameEngine, player_id: int) -> None:
        p = engine.state.players[player_id]
        steps = 0
        while engine.state.phase != Phase.GAME_OVER and p.alive and not p.planning_done:
            mask = ActionCodec.action_masks(
                engine,
                player_id,
                allow_aug_reroll=False,
                force_end_planning=(steps >= self.max_actions),
            )
            valid = np.flatnonzero(mask)
            act_id = int(self.rng.choice(valid))
            engine.step(player_id, ActionCodec.decode(engine, player_id, act_id))
            steps += 1


class FrozenPPOPolicy:
    """Wraps a saved sb3-contrib MaskablePPO checkpoint as an opponent seat."""

    def __init__(
        self,
        model_path: str | Path,
        deterministic: bool = False,
        max_actions_per_round: int = 25,
    ) -> None:
        from sb3_contrib import MaskablePPO

        self.model_path = Path(model_path)
        self.model = MaskablePPO.load(str(self.model_path))
        self.deterministic = deterministic
        self.max_actions = max_actions_per_round
        self._encoder: ObservationEncoder | None = None

    def act_full_phase(self, engine: TFTGameEngine, player_id: int) -> None:
        if self._encoder is None:
            self._encoder = ObservationEncoder(engine)
        p = engine.state.players[player_id]
        steps = 0
        while engine.state.phase != Phase.GAME_OVER and p.alive and not p.planning_done:
            obs = self._encoder.encode(engine, player_id)
            mask = ActionCodec.action_masks(
                engine,
                player_id,
                allow_aug_reroll=False,
                force_end_planning=(steps >= self.max_actions),
            )
            act_id, _ = self.model.predict(
                obs, action_masks=mask, deterministic=self.deterministic
            )
            engine.step(player_id, ActionCodec.decode(engine, player_id, int(act_id)))
            steps += 1


@dataclass
class PoolEntry:
    name: str
    policy: OpponentPolicy
    games_vs_ego: int = 0
    ego_wins: float = 0.0
    elo: float = 1200.0

    @property
    def ego_win_rate(self) -> float:
        # Bayesian prior 0.5 with pseudo-count 2 so new snapshots get explored cleanly
        return (self.ego_wins + 1.0) / (self.games_vs_ego + 2.0)

    def pfsp_weight(self, power: float = 2.0) -> float:
        """AlphaStar-style PFSP weight: focus on harder opponents where ego win rate is lower."""
        return max(0.05, (1.0 - self.ego_win_rate) ** power)


class OpponentPool:
    """
    Curriculum + PFSP (Prioritized Fictitious Self-Play) League Opponent Pool with 8-Player Elo Ladder.

    Mixes four tiers of opponents per seat:
      - `bot_anchor_prob`: HeuristicBots (baseline econ/combat anchors)
      - `expert_anchor_prob`: Upgraded 8-pillar EconExpertPolicy (high-skill sparring partner)
      - `latest_prob` (of remaining): latest promoted Self-Play snapshot
      - PFSP-weighted historical snapshots (prioritizes snapshots that challenge the current agent)
    """

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        max_pool_size: int = 12,
        bot_anchor_prob: float = 0.25,
        expert_anchor_prob: float = 0.0,
        latest_prob: float = 0.35,
        use_pfsp: bool = True,
        seed: int = 42,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.max_pool_size = max_pool_size
        self.bot_anchor_prob = bot_anchor_prob
        self.expert_anchor_prob = expert_anchor_prob
        self.latest_prob = latest_prob
        self.use_pfsp = use_pfsp
        self.rng = random.Random(seed)

        self.anchor_bots: list[OpponentPolicy] = [
            HeuristicBot(econ_floor=20),
            HeuristicBot(econ_floor=35),
            HeuristicBot(econ_floor=50),
        ]
        self.policy_snapshots: list[tuple[str, OpponentPolicy]] = []
        self._entries: dict[str, PoolEntry] = {}
        self._cache: dict[str, OpponentPolicy] = {}
        self.ego_elo: float = 1200.0
        self.bot_elo: float = 1000.0
        self.expert_elo: float = 1500.0
        self.last_sampled_names: dict[int, str] = {}

    def set_curriculum(
        self,
        bot_anchor_prob: float | None = None,
        expert_anchor_prob: float | None = None,
        latest_prob: float | None = None,
    ) -> None:
        if bot_anchor_prob is not None:
            self.bot_anchor_prob = max(0.0, min(1.0, bot_anchor_prob))
        if expert_anchor_prob is not None:
            self.expert_anchor_prob = max(0.0, min(1.0, expert_anchor_prob))
        if latest_prob is not None:
            self.latest_prob = max(0.0, min(1.0, latest_prob))

    def register_policy(self, name: str, policy: OpponentPolicy, init_elo: float | None = None) -> None:
        self.policy_snapshots.append((name, policy))
        if name not in self._entries:
            self._entries[name] = PoolEntry(
                name=name,
                policy=policy,
                elo=self.ego_elo if init_elo is None else init_elo,
            )
        if len(self.policy_snapshots) > self.max_pool_size:
            dropped_name, _ = self.policy_snapshots[0]
            self.policy_snapshots = self.policy_snapshots[-self.max_pool_size :]
            active_names = {n for n, _ in self.policy_snapshots}
            if dropped_name not in active_names:
                self._entries.pop(dropped_name, None)

    def register_checkpoint(
        self, path: str | Path, deterministic: bool = False, init_elo: float | None = None
    ) -> None:
        key = str(Path(path).resolve())
        if key not in self._cache:
            self._cache[key] = FrozenPPOPolicy(key, deterministic=deterministic)
        self.register_policy(Path(path).name, self._cache[key], init_elo=init_elo)

    def load_existing_checkpoints(self) -> int:
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            return 0
        zips = sorted(self.checkpoint_dir.glob("sp_iter_*.zip"))[-self.max_pool_size :]
        for z in zips:
            self.register_checkpoint(z)
        return len(zips)

    def _sample_seat_with_name(self) -> tuple[str, OpponentPolicy]:
        r = self.rng.random()
        if r < self.expert_anchor_prob:
            return "EconExpertPolicy", EconExpertPolicy(target_econ=50, clutch_hp=30)
        if not self.policy_snapshots or r < (self.expert_anchor_prob + self.bot_anchor_prob):
            return "HeuristicBot", self.rng.choice(self.anchor_bots)
        if self.rng.random() < self.latest_prob:
            name, pol = self.policy_snapshots[-1]
            return name, pol

        if self.use_pfsp:
            weights = [
                self._entries[name].pfsp_weight() if name in self._entries else 0.5
                for name, _ in self.policy_snapshots
            ]
            name, pol = self.rng.choices(self.policy_snapshots, weights=weights, k=1)[0]
            return name, pol

        name, pol = self.rng.choice(self.policy_snapshots)
        return name, pol

    def sample_seat(self) -> OpponentPolicy:
        _, pol = self._sample_seat_with_name()
        return pol

    def sample_opponents(self, agent_id: int = 0) -> dict[int, OpponentPolicy]:
        opps: dict[int, OpponentPolicy] = {}
        self.last_sampled_names = {}
        for pid in range(8):
            if pid == agent_id:
                continue
            name, pol = self._sample_seat_with_name()
            opps[pid] = pol
            self.last_sampled_names[pid] = name
        return opps

    def record_match_result(
        self,
        ego_placement: int,
        opp_placements: dict[int, int],
        k_factor: float = 16.0,
    ) -> None:
        """Update PFSP win-rates and 8-player pairwise Elo ratings after an episode finishes."""
        n_opps = max(1, len(opp_placements))
        k_pair = k_factor / n_opps
        for pid, opp_place in opp_placements.items():
            name = self.last_sampled_names.get(pid, "HeuristicBot")
            ego_score = 1.0 if ego_placement < opp_place else (0.5 if ego_placement == opp_place else 0.0)

            if name == "HeuristicBot":
                opp_elo = self.bot_elo
            elif name == "EconExpertPolicy":
                opp_elo = self.expert_elo
            elif name in self._entries:
                entry = self._entries[name]
                entry.games_vs_ego += 1
                entry.ego_wins += ego_score
                opp_elo = entry.elo
            else:
                opp_elo = 1200.0

            expected = 1.0 / (1.0 + math.pow(10.0, (opp_elo - self.ego_elo) / 400.0))
            delta = k_pair * (ego_score - expected)
            self.ego_elo += delta
            if name in self._entries:
                self._entries[name].elo -= delta * 0.25  # Frozen snapshot drifts slowly

    def save_ladder(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ego_elo": round(self.ego_elo, 1),
            "bot_anchor_elo": self.bot_elo,
            "expert_anchor_elo": self.expert_elo,
            "snapshots": [
                {
                    "name": e.name,
                    "elo": round(e.elo, 1),
                    "games_vs_ego": e.games_vs_ego,
                    "ego_win_rate": round(e.ego_win_rate * 100.0, 1),
                    "pfsp_weight": round(e.pfsp_weight(), 3),
                }
                for e in self._entries.values()
            ],
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        return {
            "num_snapshots": len(self.policy_snapshots),
            "latest": self.policy_snapshots[-1][0] if self.policy_snapshots else None,
            "bot_anchor_prob": self.bot_anchor_prob,
            "expert_anchor_prob": self.expert_anchor_prob,
            "ego_elo": round(self.ego_elo, 1),
            "use_pfsp": self.use_pfsp,
        }
