"""Local MaskablePPO training script using sb3-contrib."""

from __future__ import annotations

import sys
from pathlib import Path

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl import TFTS18Env


def mask_fn(env: TFTS18Env):
    return env.action_masks()


def main() -> None:
    cfg = ROOT / "data" / "s18" / "sample_config.json"
    env = ActionMasker(TFTS18Env(config_path=cfg, seed=42), mask_fn)

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        gamma=0.995,
        gae_lambda=0.95,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(ROOT / "tb_logs"),
        verbose=1,
    )
    model.learn(total_timesteps=200_000)
    out_path = ROOT / "model_s18_maskable_ppo.zip"
    model.save(str(out_path))
    print(f"Saved trained model to {out_path}")


if __name__ == "__main__":
    main()
