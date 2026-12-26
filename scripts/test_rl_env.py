"""Verify TFTS18Env observation bounds, strict action_masks legality, and RL FPS."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl import TFTS18Env


def main(num_episodes: int = 20) -> None:
    cfg = ROOT / "data" / "s18" / "sample_config.json"
    env = TFTS18Env(config_path=cfg, seed=0)
    rng = np.random.default_rng(123)

    total_steps = 0
    illegal_count = 0
    placements: list[int] = []
    t0 = time.perf_counter()

    for ep in range(num_episodes):
        obs, info = env.reset(seed=ep)
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs))
        done = False

        while not done:
            mask = env.action_masks()
            valid_actions = np.flatnonzero(mask)
            assert len(valid_actions) > 0, "Empty action mask detected!"
            action = int(rng.choice(valid_actions))
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == env.observation_space.shape
            assert np.all(np.isfinite(obs))
            if not info["legal_action"]:
                illegal_count += 1
            total_steps += 1
            done = terminated or truncated

        placements.append(info["placement"])

    elapsed = time.perf_counter() - t0
    print(f"Verified {num_episodes} masked-random RL episodes in {elapsed:.3f}s")
    print(f"Obs shape      : {env.observation_space.shape}, Action space: Discrete({env.action_space.n})")
    print(f"RL Throughput  : {total_steps / elapsed:,.0f} steps/sec ({num_episodes / elapsed:.1f} eps/sec)")
    print(f"Illegal actions: {illegal_count} (expected 0)")
    print(f"Avg placement  : {np.mean(placements):.2f}")
    assert illegal_count == 0, f"Found {illegal_count} illegal actions allowed by mask!"
    print("ALL RL ENV CHECKS PASSED")


if __name__ == "__main__":
    main()
