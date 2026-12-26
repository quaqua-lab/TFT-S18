"""Potential-based dense reward shaping + dominant terminal placement rewards for TFT S18 RL."""

from __future__ import annotations

from dataclasses import dataclass

from tft_s18.core.economy import EconomyRules
from tft_s18.core.power_score import rank_gated_power_bonus
from tft_s18.core.types import PlayerState

PLACEMENT_REWARDS = {
    1: 12.0,
    2: 7.0,
    3: 3.5,
    4: 1.5,
    5: -1.5,
    6: -3.5,
    7: -7.0,
    8: -12.0,
}


@dataclass(slots=True)
class RewardConfig:
    use_dense_shaping: bool = True
    round_win_bonus: float = 0.45
    hp_loss_penalty_scale: float = 0.03
    interest_bonus_scale: float = 0.012
    econ_50_bonus: float = 0.02
    star_up_bonus: float = 0.35
    trait_tier_bonus: float = 0.05
    board_potential_scale: float = 0.06
    empty_slot_end_penalty: float = 0.25
    round_power_delta_scale: float = 0.015
    terminal_power_bonus_max: float = 1.25


class RewardShaper:
    """
    Combines dominant sparse terminal placement rewards with Potential-Based Reward Shaping (PBRS):
      - Positive delta in board combat potential (star + cost + active trait tiers) without punishing valid swaps
      - Penalizes ending planning with unfilled board slots when bench units are deployable
      - Rewards winning rounds, preserving HP, starring up units, and maintaining 50g interest in Stages 2..4
    """

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.cfg = config or RewardConfig()

    def step_reward(
        self,
        prev_hp: int,
        prev_stars: int,
        prev_streak: int,
        player: PlayerState,
        stage: int,
        active_traits: int,
        sold_board_below_cap: bool,
        round_ended: bool,
        episode_done: bool,
        prev_board_potential: float = 0.0,
        cur_board_potential: float = 0.0,
        empty_slots_at_end: int = 0,
        prev_power_score: float = 0.0,
        cur_power_score: float = 0.0,
    ) -> float:
        reward = 0.0

        if self.cfg.use_dense_shaping:
            # Count ONLY actual 2★/3★ star-ups (NEVER 1★ buys, which created a lossless buy-sell reward loop!)
            all_units = list(player.board.values()) + [u for u in player.bench if u is not None]
            cur_upgrades = sum(1 for u in all_units if u.star == 2) + 3 * sum(1 for u in all_units if u.star >= 3)
            if cur_upgrades > prev_stars:
                reward += self.cfg.star_up_bonus * (cur_upgrades - prev_stars)

            # Strictly symmetric Potential-Based Shaping on board strength (mathematically zero-sum on cycles!)
            delta_pot = cur_board_potential - prev_board_potential
            if delta_pot != 0.0:
                reward += self.cfg.board_potential_scale * max(-4.0, min(4.0, delta_pot))

            if round_ended:
                if empty_slots_at_end > 0:
                    reward -= self.cfg.empty_slot_end_penalty * min(3, empty_slots_at_end)

                if player.streak > 0 and player.streak >= prev_streak:
                    reward += self.cfg.round_win_bonus
                hp_lost = max(0, prev_hp - player.hp)
                reward -= self.cfg.hp_loss_penalty_scale * hp_lost

                # Only reward 50g interest when healthy (HP >= 40) so PPO never hoards gold while bleeding out!
                if player.hp >= 40:
                    interest = EconomyRules.interest(player.gold)
                    reward += self.cfg.interest_bonus_scale * interest
                    if 2 <= stage <= 4 and player.gold >= 50:
                        reward += self.cfg.econ_50_bonus

                reward += self.cfg.trait_tier_bonus * min(8, active_traits)

                # Potential-based Board Power delta (anti-hacking: rewards genuine power upgrades only)
                if self.cfg.round_power_delta_scale > 0.0 and prev_power_score > 0.0:
                    dp = max(-15.0, min(15.0, cur_power_score - prev_power_score))
                    reward += self.cfg.round_power_delta_scale * dp

        if episode_done:
            reward += PLACEMENT_REWARDS.get(player.placement, -12.0)
            if self.cfg.terminal_power_bonus_max > 0.0 and cur_power_score > 0.0:
                reward += rank_gated_power_bonus(
                    player.placement,
                    cur_power_score,
                    max_bonus=self.cfg.terminal_power_bonus_max,
                )

        return float(reward)
