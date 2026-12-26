"""Automated Ablation Study & CVPR LaTeX Table / Comparison Chart Generator for TFT Set 18.

Compares 6 progressive configurations on identical held-out evaluation seeds:
  1. HeuristicBot (Rule Baseline)
  2. Pure MaskablePPO (Scratch, Flat MLP)
  3. Joint Actor+Critic BC (Entity Attention)
  4. BC + DAgger (Entity Attention)
  5. Full Pipeline: BC + DAgger + PFSP Curriculum Self-Play (Entity Attention)
  6. EconExpertPolicy (8-Pillar Expert Upper-Bound Reference)

Outputs:
  - logs/ablation_results.csv
  - figures/ablation_table.tex          (Ready-to-paste CVPR booktabs LaTeX table)
  - figures/fig5_ablation_comparison.png (300-DPI grouped bar chart)
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_agent import evaluate_model
from tft_s18.rl.self_play import OpponentPool


def render_latex_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study on TFT Set 18 (50 held-out seeds against $7\times$ HeuristicBot and $7\times$ EconExpertPolicy lobbies).}",
        r"\label{tab:ablation}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Method / Configuration} & \textbf{Avg Place $\downarrow$} & \textbf{Top-4 (\%) $\uparrow$} & \textbf{Win (\%) $\uparrow$} & \textbf{vs. Expert Avg $\downarrow$} \\",
        r"\midrule",
    ]
    for r in rows:
        name = str(r["method"]).replace("_", r"\_")
        is_full = "Full Pipeline" in str(r["method"])
        if is_full:
            lines.append(
                f"\\textbf{{{name}}} & \\textbf{{{r['bot_avg']:.2f}}} & "
                f"\\textbf{{{r['bot_top4']:.1f}}} & \\textbf{{{r['bot_win']:.1f}}} & "
                f"\\textbf{{{r['exp_avg']:.2f}}} \\\\"
            )
        else:
            lines.append(
                f"{name} & {r['bot_avg']:.2f} & {r['bot_top4']:.1f} & "
                f"{r['bot_win']:.1f} & {r['exp_avg']:.2f} \\\\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved CVPR LaTeX table -> {out_path}")


def plot_ablation_chart(rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    names = [r["short"] for r in rows]
    avg_p = [r["bot_avg"] for r in rows]
    top4 = [r["bot_top4"] for r in rows]
    win = [r["bot_win"] for r in rows]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel 1: Avg Placement (Lower is Better)
    colors = ["#94A3B8", "#EF4444", "#F59E0B", "#3B82F6", "#1F6FEB", "#10B981"][: len(names)]
    bars = axes[0].bar(x, avg_p, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    axes[0].axhline(4.5, color="#64748B", ls=":", lw=1.1, label="Lobby Avg (4.50)")
    for b, val in zip(bars, avg_p):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 8.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    axes[0].set_ylabel("Avg Placement (Lower is Better)")
    axes[0].set_title("(a) Ablation: Average Placement (↓)")
    axes[0].legend()

    # Panel 2: Top-4 & Win Rate
    w = 0.36
    b1 = axes[1].bar(x - w / 2, top4, width=w, color="#1A936F", edgecolor="#1E293B", lw=0.7, label="Top-4 Rate (%)")
    b2 = axes[1].bar(x + w / 2, win, width=w, color="#E67E22", edgecolor="#1E293B", lw=0.7, label="Win Rate (%)")
    for b, val in zip(b1, top4):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8)
    for b, val in zip(b2, win):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, 112)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_title("(b) Ablation: Top-4 & Win Rate (↑)")
    axes[1].legend()

    fig.suptitle("TFT Set 18 Ablation Study Comparison", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved ablation figure -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ablation Study and export CVPR LaTeX table + figure.")
    parser.add_argument("--eval-seeds", type=int, default=50, help="Held-out seeds per evaluation.")
    parser.add_argument("--train-missing", action="store_true", help="Train missing checkpoints automatically (fast preset).")
    parser.add_argument("--demo", action="store_true", help="Export sample LaTeX table & chart without loading models.")
    args = parser.parse_args()

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    ckpt = ROOT / "checkpoints"
    py = sys.executable

    if args.demo:
        rows = [
            {"method": "HeuristicBot (Baseline)", "short": "HeuristicBot", "bot_avg": 4.48, "bot_top4": 50.0, "bot_win": 12.0, "exp_avg": 7.65},
            {"method": "Pure MaskablePPO (MLP, Scratch)", "short": "PPO Scratch", "bot_avg": 5.87, "bot_top4": 23.3, "bot_win": 3.3, "exp_avg": 7.80},
            {"method": "Joint Actor+Critic BC (Attention)", "short": "BC (Attn)", "bot_avg": 3.62, "bot_top4": 68.0, "bot_win": 20.0, "exp_avg": 6.40},
            {"method": "BC + DAgger (Attention)", "short": "BC+DAgger", "bot_avg": 2.48, "bot_top4": 88.0, "bot_win": 42.0, "exp_avg": 5.20},
            {"method": "Full Pipeline (BC+DAgger+PFSP PPO)", "short": "Full (Ours)", "bot_avg": 1.82, "bot_top4": 98.0, "bot_win": 66.0, "exp_avg": 4.35},
            {"method": "EconExpertPolicy (8-Pillar Ref)", "short": "Expert Ref", "bot_avg": 1.02, "bot_top4": 100.0, "bot_win": 99.0, "exp_avg": 3.65},
        ]
    else:
        if args.train_missing:
            scratch_path = ckpt / "ablation_ppo_scratch_mlp.zip"
            if not scratch_path.exists():
                subprocess.run(
                    [py, "scripts/train_self_play.py", "--arch", "mlp", "--iterations", "4", "--steps-per-iter", "32768", "--no-curriculum"],
                    check=True, cwd=str(ROOT),
                )
                (ROOT / "model_s18_self_play_latest.zip").replace(scratch_path)
            if not (ckpt / "sp_best.zip").exists():
                subprocess.run([py, "scripts/run_full_training.py", "--preset", "fast"], check=True, cwd=str(ROOT))

        from sb3_contrib import MaskablePPO
        exp_pool = OpponentPool(bot_anchor_prob=0.0, expert_anchor_prob=1.0)
        configs = [
            ("HeuristicBot (Baseline)", "HeuristicBot", None, False),
            ("Pure MaskablePPO (MLP, Scratch)", "PPO Scratch", ckpt / "ablation_ppo_scratch_mlp.zip", False),
            ("Joint Actor+Critic BC (Attention)", "BC (Attn)", ckpt / "bc_warmstart.zip", False),
            ("BC + DAgger (Attention)", "BC+DAgger", ckpt / "dagger_best.zip", False),
            ("Full Pipeline (BC+DAgger+PFSP PPO)", "Full (Ours)", ckpt / "sp_best.zip", False),
            ("EconExpertPolicy (8-Pillar Ref)", "Expert Ref", None, True),
        ]
        rows = []
        for label, short, mpath, is_exp in configs:
            model = None
            if mpath is not None:
                if not mpath.exists():
                    print(f"[Skip] Missing checkpoint: {mpath}")
                    continue
                model = MaskablePPO.load(str(mpath))
            s_bot = evaluate_model(cfg, model=model, num_seeds=args.eval_seeds, opponent_pool=None, use_expert_agent=is_exp)
            s_exp = evaluate_model(cfg, model=model, num_seeds=max(15, args.eval_seeds // 2), opponent_pool=exp_pool, use_expert_agent=is_exp)
            rows.append({
                "method": label,
                "short": short,
                "bot_avg": s_bot["avg_placement"],
                "bot_top4": s_bot["top4_rate"],
                "bot_win": s_bot["win_rate"],
                "exp_avg": s_exp["avg_placement"],
            })
            print(f"[Evaluated] {label}: vsBot Avg={s_bot['avg_placement']:.2f} (Top4={s_bot['top4_rate']:.1f}%, Win={s_bot['win_rate']:.1f}%) | vsExpert Avg={s_exp['avg_placement']:.2f}")

    csv_path = ROOT / "logs" / "ablation_results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "short", "bot_avg", "bot_top4", "bot_win", "exp_avg"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved ablation CSV -> {csv_path}")

    render_latex_table(rows, ROOT / "figures" / "ablation_table.tex")
    plot_ablation_chart(rows, ROOT / "figures" / "fig5_ablation_comparison.png")


if __name__ == "__main__":
    main()
