"""Verify OpponentPool resampling in TFTS18Env, evaluation metrics, and train_self_play syntax."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl import TFTS18Env
from tft_s18.rl.self_play import OpponentPool, RandomMaskedPolicy
from evaluate_agent import evaluate_model


def main() -> None:
    py_compile.compile(str(ROOT / "scripts" / "train_self_play.py"), doraise=True)
    py_compile.compile(str(ROOT / "scripts" / "evaluate_agent.py"), doraise=True)

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    pool = OpponentPool(max_pool_size=6, bot_anchor_prob=0.30, latest_prob=0.50, seed=7)
    pool.register_policy("mock_gen_001", RandomMaskedPolicy(seed=1))
    pool.register_policy("mock_gen_002", RandomMaskedPolicy(seed=2))

    env = TFTS18Env(config_path=cfg, opponent_pool=pool, seed=0)
    rng = np.random.default_rng(99)

    for ep in range(10):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            mask = env.action_masks()
            act = int(rng.choice(np.flatnonzero(mask)))
            obs, _, terminated, truncated, info = env.step(act)
            assert info["legal_action"]
            done = terminated or truncated

    stats = evaluate_model(cfg, model=None, num_seeds=20, opponent_pool=pool)
    print(
        f"Self-Play Pool Baseline Eval (20 seeds) -> "
        f"Avg Place: {stats['avg_placement']:.2f} | "
        f"Top-4: {stats['top4_rate']:.1f}% | Win: {stats['win_rate']:.1f}%"
    )
    print("ALL SELF-PLAY POOL & EVAL CHECKS PASSED")


if __name__ == "__main__":
    main()
