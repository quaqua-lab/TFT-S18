"""One-command full 4-stage training pipeline: Expert Data -> Joint BC -> DAgger -> Curriculum Self-Play PPO."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}\n[STAGE] {title}\nCMD: {' '.join(cmd)}\n{'=' * 72}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full BC -> DAgger -> Curriculum Self-Play PPO pipeline.")
    parser.add_argument(
        "--preset",
        choices=["fast", "full"],
        default="fast",
        help="'fast' (~10-20 min CPU/laptop) or 'full' (~1-2 hr high-strength training).",
    )
    parser.add_argument("--n-envs", type=int, default=4, help="Parallel envs for Self-Play PPO.")
    parser.add_argument("--arch", choices=["attention", "mlp"], default="attention", help="Entity Attention or MLP.")
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="dummy", help="DummyVecEnv or multi-core SubprocVecEnv.")
    parser.add_argument("--skip-collect", action="store_true", help="Reuse existing data/bc_expert_dataset.npz.")
    args = parser.parse_args()

    py = sys.executable
    data_path = str(ROOT / "data" / "bc_expert_dataset.npz")
    bc_path = str(ROOT / "checkpoints" / "bc_warmstart.zip")
    dagger_path = str(ROOT / "checkpoints" / "dagger_best.zip")
    sp_best = str(ROOT / "checkpoints" / "sp_best.zip")

    if args.preset == "fast":
        bc_eps, bc_epochs = 250, 20
        dg_rounds, dg_eps, dg_epochs = 3, 50, 5
        sp_iters, sp_steps, warmup = 8, 40_960, 4096
        eval_seeds = 30
    else:
        bc_eps, bc_epochs = 600, 30
        dg_rounds, dg_eps, dg_epochs = 5, 100, 6
        sp_iters, sp_steps, warmup = 15, 81_920, 8192
        eval_seeds = 50

    if not args.skip_collect:
        run_step(
            "1/4 Collect 8-Pillar Expert Dataset (with MC Returns & Contested Lobbies)",
            [py, "scripts/collect_bc_data.py", "--episodes", str(bc_eps), "--out", data_path],
        )

    run_step(
        "2/4 Joint Actor+Critic Masked BC Pre-Training",
        [py, "scripts/train_bc.py", "--data", data_path, "--epochs", str(bc_epochs), "--arch", args.arch, "--out", bc_path],
    )

    run_step(
        "3/4 DAgger Interactive Imitation Learning (Eliminates Covariate Shift)",
        [
            py, "scripts/train_dagger.py",
            "--init-model", bc_path,
            "--base-data", data_path,
            "--rounds", str(dg_rounds),
            "--episodes-per-round", str(dg_eps),
            "--epochs-per-round", str(dg_epochs),
            "--eval-seeds", str(eval_seeds),
            "--out", dagger_path,
        ],
    )

    run_step(
        "4/4 Vectorized Curriculum Self-Play MaskablePPO (with Critic Warmup & Pool Gating)",
        [
            py, "scripts/train_self_play.py",
            "--init-model", dagger_path,
            "--iterations", str(sp_iters),
            "--steps-per-iter", str(sp_steps),
            "--n-envs", str(args.n_envs),
            "--vec", args.vec,
            "--critic-warmup-steps", str(warmup),
            "--eval-seeds", str(eval_seeds),
        ],
    )

    run_step(
        "Final Benchmark vs 7x HeuristicBot & 7x EconExpertPolicy",
        [py, "scripts/evaluate_agent.py", "--model", sp_best, "--seeds", "100"],
    )
    run_step(
        "Final Stress Test vs 7x EconExpertPolicy",
        [py, "scripts/evaluate_agent.py", "--model", sp_best, "--seeds", "50", "--expert-lobby"],
    )
    run_step(
        "Auto-Generate Report Learning Curves (PNG/PDF)",
        [py, "scripts/plot_training_curves.py", "--tb-dir", "tb_logs/self_play", "--logs-dir", "logs", "--out-dir", "figures"],
    )


if __name__ == "__main__":
    main()
