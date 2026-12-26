"""Collect (obs, mask, action, mc_return) demonstrations from EconExpertPolicy for Actor+Critic BC."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl.bots import EconExpertPolicy
from tft_s18.rl.env import TFTS18Env
from tft_s18.rl.self_play import OpponentPool


def compute_mc_returns(rewards: list[float], gamma: float = 0.995) -> list[float]:
    """Compute exact discounted Monte-Carlo returns G_t for Critic pre-training."""
    out = [0.0] * len(rewards)
    g = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        g = rewards[i] + gamma * g
        out[i] = g
    return out


def collect_dataset(
    num_episodes: int,
    out_path: Path,
    seed_start: int = 0,
    gamma: float = 0.995,
    expert_opponent_prob: float = 0.35,
) -> dict[str, float]:
    """
    Collects expert trajectories. Mixing `expert_opponent_prob` EconExpertPolicy seats ensures
    the expert also demonstrates contested lobbies, comeback transitions, and clutch roll-downs
    rather than only effortless 100-HP snowball games.
    """
    cfg = ROOT / "data" / "s18" / "sample_config.json"
    pool = (
        OpponentPool(
            bot_anchor_prob=1.0 - expert_opponent_prob,
            expert_anchor_prob=expert_opponent_prob,
            seed=seed_start + 999,
        )
        if expert_opponent_prob > 0.0
        else None
    )
    env = TFTS18Env(config_path=cfg, opponent_pool=pool, seed=seed_start)
    expert = EconExpertPolicy(target_econ=50, clutch_hp=30)

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ret_list: list[float] = []
    placements: list[int] = []

    t0 = time.perf_counter()
    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed_start + ep)
        done = False
        ep_rewards: list[float] = []
        while not done:
            mask = env.action_masks()
            act = expert.select_action(env.engine, env.agent_id, mask)
            assert mask[act], f"Expert selected masked-out action {act}!"

            obs_list.append(obs.copy())
            mask_list.append(mask.copy())
            act_list.append(act)

            obs, rew, terminated, truncated, info = env.step(act)
            ep_rewards.append(float(rew))
            done = terminated or truncated

        ret_list.extend(compute_mc_returns(ep_rewards, gamma=gamma))
        placements.append(int(info["placement"]))
        if (ep + 1) % 25 == 0 or (ep + 1) == num_episodes:
            el = time.perf_counter() - t0
            print(f"  [BC Collect] {ep + 1:4d}/{num_episodes} games | samples={len(act_list):,} | {el:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=np.asarray(obs_list, dtype=np.float32),
        masks=np.asarray(mask_list, dtype=bool),
        actions=np.asarray(act_list, dtype=np.int64),
        returns=np.asarray(ret_list, dtype=np.float32),
    )

    arr = np.asarray(placements, dtype=np.int32)
    stats = {
        "samples": float(len(act_list)),
        "avg_placement": float(np.mean(arr)),
        "top4_rate": float(np.mean(arr <= 4) * 100.0),
        "win_rate": float(np.mean(arr == 1) * 100.0),
        "elapsed": elapsed,
    }
    print(
        f"Collected {len(act_list):,} BC samples (with MC returns) from {num_episodes} games "
        f"in {elapsed:.2f}s -> {out_path}"
    )
    print(
        f"Expert stats -> Avg Place: {stats['avg_placement']:.2f} | "
        f"Top-4 吃分率: {stats['top4_rate']:.1f}% | Win 吃雞率: {stats['win_rate']:.1f}%"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Actor+Critic BC expert demonstrations for TFT S18.")
    parser.add_argument("--episodes", type=int, default=400, help="Number of expert games (~100k samples).")
    parser.add_argument("--gamma", type=float, default=0.995, help="Discount factor for MC returns.")
    parser.add_argument(
        "--expert-opp-prob",
        type=float,
        default=0.35,
        help="Fraction of opponent seats using EconExpertPolicy (adds realistic contested-lobby states).",
    )
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "bc_expert_dataset.npz"))
    args = parser.parse_args()
    collect_dataset(
        num_episodes=args.episodes,
        out_path=Path(args.out),
        gamma=args.gamma,
        expert_opponent_prob=args.expert_opp_prob,
    )


if __name__ == "__main__":
    main()
