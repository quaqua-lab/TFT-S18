"""Shared 8-player champion pool with conservation guarantees."""

from __future__ import annotations

import random
from typing import Mapping


class SharedPool:
    """Maintains remaining champion copies across all 8 players."""

    def __init__(
        self,
        champ_costs: Mapping[str, int],
        pool_sizes: Mapping[str, int],
        shop_odds: Mapping[str, list[float]],
    ) -> None:
        self.champ_costs = dict(champ_costs)
        self.pool_sizes = {int(k): int(v) for k, v in pool_sizes.items()}
        self.shop_odds = {int(k): list(v) for k, v in shop_odds.items()}
        self.by_cost: dict[int, list[str]] = {c: [] for c in range(1, 6)}
        for cid, cost in self.champ_costs.items():
            self.by_cost[cost].append(cid)
        self.counts: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self.counts = {
            cid: self.pool_sizes[cost] for cid, cost in self.champ_costs.items()
        }

    def total_remaining(self) -> int:
        return sum(self.counts.values())

    def draw_one(self, level: int, rng: random.Random) -> str | None:
        """Roll a cost tier by level odds, then sample proportionally to pool counts."""
        clamped_lvl = max(1, min(10, level))
        odds = self.shop_odds[clamped_lvl]

        # Pick cost tier using level odds; fall back to any non-empty tier if depleted.
        r = rng.random()
        acc = 0.0
        chosen_cost = 1
        for idx, prob in enumerate(odds):
            acc += prob
            if r <= acc:
                chosen_cost = idx + 1
                break

        candidates = [cid for cid in self.by_cost[chosen_cost] if self.counts[cid] > 0]
        if not candidates:
            for cost in range(1, 6):
                candidates = [cid for cid in self.by_cost[cost] if self.counts[cid] > 0]
                if candidates:
                    break
        if not candidates:
            return None

        weights = [self.counts[cid] for cid in candidates]
        picked = rng.choices(candidates, weights=weights, k=1)[0]
        self.counts[picked] -= 1
        return picked

    def return_copies(self, champ_id: str, copies: int = 1) -> None:
        if champ_id in self.counts and copies > 0:
            max_cap = self.pool_sizes[self.champ_costs[champ_id]]
            self.counts[champ_id] = min(max_cap, self.counts[champ_id] + copies)
