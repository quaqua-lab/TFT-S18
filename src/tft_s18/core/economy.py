"""Economy rules: interest, streaks, XP leveling, and sell refunds."""

from __future__ import annotations

from typing import Mapping

from .types import PlayerState


class EconomyRules:
    def __init__(self, xp_to_level: Mapping[str, int]) -> None:
        self.xp_to_level = {int(k): int(v) for k, v in xp_to_level.items()}

    @staticmethod
    def interest(gold: int, max_interest: int = 5) -> int:
        return min(max_interest, max(0, gold // 10))

    @staticmethod
    def streak_bonus(streak: int) -> int:
        abs_s = abs(streak)
        if abs_s >= 5:
            return 3
        if abs_s >= 4:
            return 2
        if abs_s >= 2:
            return 1
        return 0

    @staticmethod
    def base_income(stage: int, round_in_stage: int) -> int:
        if stage == 1:
            return min(5, 1 + round_in_stage)
        return 5

    @staticmethod
    def sell_value(cost: int, star: int) -> int:
        copies = 3 ** (star - 1)
        if star == 1:
            return cost
        if cost == 1:
            return copies
        return max(1, cost * copies - 1)

    @staticmethod
    def stage_player_damage(stage: int, surviving_enemies: int) -> int:
        if surviving_enemies <= 0:
            return 0
        # Official TFT S18 player damage: flat base stage damage + 1 per surviving enemy unit
        stage_base = {1: 0, 2: 2, 3: 6, 4: 7, 5: 10, 6: 12, 7: 17}.get(stage, 150)
        return stage_base + surviving_enemies

    def add_xp(self, player: PlayerState, amount: int) -> None:
        player.xp += amount
        while player.level < 10:
            req = self.xp_to_level.get(player.level, 9999)
            if player.xp >= req:
                player.xp -= req
                player.level += 1
            else:
                break
