"""Publication-ready learning curve plotter for TFT Set 18 RL (TensorBoard + CSV + Text Logs).

Reads:
  1. TensorBoard event files under `tb_logs/` (via tensorboard EventAccumulator, if installed)
  2. Structured CSV logs under `logs/` (`bc_metrics.csv`, `dagger_metrics.csv`, `self_play_metrics.csv`)
  3. Optional plain-text console logs (`--text-log`) containing `[Gen XX Anchor Eval]` lines

Outputs 300-DPI report-ready figures under `figures/` (PNG, plus vector PDF with `--pdf`):
  - fig1_bc_curves.png           : Joint Actor+Critic BC Loss, Top-1 Accuracy & Critic RMSE
  - fig2_eval_progression.png    : Avg Placement (lower is better) + Top-4 & Win Rate across DAgger & Self-Play
  - fig3_ppo_tensorboard.png     : TensorBoard PPO Reward, Value/Policy Loss, Approx KL & Entropy
  - fig4_report_summary_2x2.png  : All-in-one 2x2 summary figure ready for CVPR papers or slides
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Clean academic colorblind-friendly palette (Okabe-Ito / CVPR style)
C_BLUE = "#1F6FEB"
C_ORANGE = "#E67E22"
C_GREEN = "#1A936F"
C_RED = "#D64045"
C_PURPLE = "#7B2CBF"
C_GRAY = "#5C677D"


def configure_style(lang: str = "en") -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    if lang == "zh":
        candidates = [
            "Microsoft JhengHei",
            "PingFang TC",
            "Noto Sans CJK TC",
            "Noto Sans TC",
            "WenQuanYi Zen Hei",
            "SimHei",
        ]
        installed = {f.name for f in fm.fontManager.ttflist}
        for name in candidates:
            if name in installed:
                plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                break


def ema_smooth(values: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    if len(values) <= 2:
        return values.copy()
    out = np.empty_like(values, dtype=np.float64)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def read_csv_rows(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed: dict[str, float] = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (ValueError, TypeError):
                    pass
            if parsed:
                rows.append(parsed)
    return rows


def parse_text_eval_log(path: Path) -> list[dict[str, float]]:
    """Parse pasted console output containing `[Gen XX Anchor Eval] Avg Place: ...` lines."""
    if not path.exists():
        return []
    pat = re.compile(
        r"\[Gen\s+(\d+)\s+Anchor Eval\]\s+Avg Place:\s*([0-9.]+)\s*\|\s*Top-4[^:]*:\s*([0-9.]+)%\s*\|\s*Win[^:]*:\s*([0-9.]+)%"
    )
    rows: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            rows.append({
                "generation": float(m.group(1)),
                "eval_avg_place": float(m.group(2)),
                "eval_top4_rate": float(m.group(3)),
                "eval_win_rate": float(m.group(4)),
            })
    return rows


def read_tensorboard_scalars(tb_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load scalar series from the newest TensorBoard run directory under `tb_dir`."""
    if not tb_dir.exists():
        return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("[Info] `tensorboard` package not installed; skipping tfevents parsing (using CSV logs).")
        return {}

    event_files = sorted(tb_dir.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not event_files:
        return {}

    run_dir = event_files[-1].parent
    print(f"[TensorBoard] Reading latest run: {run_dir}")
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()

    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        if events:
            steps = np.array([e.step for e in events], dtype=np.float64)
            vals = np.array([e.value for e in events], dtype=np.float64)
            series[tag] = (steps, vals)
    return series


def build_demo_data() -> tuple[list[dict[str, float]], list[dict[str, float]], list[dict[str, float]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Synthetic realistic curves for previewing layout/styling before running full training."""
    rng = np.random.default_rng(7)
    epochs = np.arange(1, 21)
    bc_rows = [
        {
            "epoch": float(e),
            "train_pi_loss": float(1.85 * np.exp(-0.14 * e) + 0.38 + rng.normal(0, 0.015)),
            "val_pi_loss": float(1.88 * np.exp(-0.13 * e) + 0.43 + rng.normal(0, 0.018)),
            "val_top1_acc": float(min(92.0, 42.0 + 46.0 * (1.0 - np.exp(-0.16 * e)) + rng.normal(0, 0.6))),
            "val_critic_rmse": float(6.8 * np.exp(-0.15 * e) + 1.45 + rng.normal(0, 0.06)),
        }
        for e in epochs
    ]
    dg_rows = [
        {"round": 0.0, "eval_avg_place": 4.10, "eval_top4_rate": 56.7, "eval_win_rate": 13.3},
        {"round": 1.0, "eval_avg_place": 3.45, "eval_top4_rate": 70.0, "eval_win_rate": 23.3},
        {"round": 2.0, "eval_avg_place": 2.90, "eval_top4_rate": 83.3, "eval_win_rate": 33.3},
        {"round": 3.0, "eval_avg_place": 2.55, "eval_top4_rate": 90.0, "eval_win_rate": 43.3},
    ]
    sp_avg = [2.55, 2.48, 2.35, 2.22, 2.15, 2.08, 1.98, 1.92, 1.85]
    sp_t4 = [90.0, 90.0, 93.3, 93.3, 96.7, 96.7, 96.7, 100.0, 100.0]
    sp_win = [43.3, 46.7, 50.0, 53.3, 56.7, 60.0, 63.3, 66.7, 70.0]
    sp_rows = [
        {
            "generation": float(i),
            "total_timesteps": float(i * 40_960),
            "eval_avg_place": sp_avg[i],
            "eval_top4_rate": sp_t4[i],
            "eval_win_rate": sp_win[i],
        }
        for i in range(len(sp_avg))
    ]
    steps = np.linspace(2048, 327_680, 80)
    tb = {
        "rollout/ep_rew_mean": (steps, 4.0 + 11.5 * (1.0 - np.exp(-steps / 110_000)) + rng.normal(0, 0.55, len(steps))),
        "train/value_loss": (steps, 5.2 * np.exp(-steps / 90_000) + 0.85 + rng.normal(0, 0.14, len(steps))),
        "train/policy_gradient_loss": (steps, -0.018 * np.exp(-steps / 150_000) - 0.004 + rng.normal(0, 0.0025, len(steps))),
        "train/approx_kl": (steps, 0.014 * np.exp(-steps / 180_000) + 0.005 + rng.normal(0, 0.0018, len(steps))),
        "train/entropy_loss": (steps, -(1.35 * np.exp(-steps / 220_000) + 0.45) + rng.normal(0, 0.03, len(steps))),
    }
    return bc_rows, dg_rows, sp_rows, tb


def save_fig(fig: plt.Figure, out_dir: Path, stem: str, also_pdf: bool) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path)
    if also_pdf:
        fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved -> {png_path}" + (" (+ .pdf)" if also_pdf else ""))
    return png_path


def plot_bc_curves(bc_rows: list[dict[str, float]], out_dir: Path, lang: str, also_pdf: bool) -> None:
    if not bc_rows:
        return
    ep = np.array([r["epoch"] for r in bc_rows])
    tr_pi = np.array([r.get("train_pi_loss", np.nan) for r in bc_rows])
    va_pi = np.array([r.get("val_pi_loss", np.nan) for r in bc_rows])
    va_acc = np.array([r.get("val_top1_acc", np.nan) for r in bc_rows])
    va_rmse = np.array([r.get("val_critic_rmse", np.nan) for r in bc_rows])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    zh = lang == "zh"

    # Panel 1: Policy CE Loss
    axes[0].plot(ep, tr_pi, label="訓練 Loss" if zh else "Train Pi Loss", color=C_BLUE, lw=2.0)
    axes[0].plot(ep, va_pi, label="驗證 Loss" if zh else "Val Pi Loss", color=C_ORANGE, lw=2.0, ls="--")
    axes[0].set_title("Actor 策略交叉熵損失" if zh else "Actor Masked Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Panel 2: Top-1 Accuracy
    axes[1].plot(ep, va_acc, color=C_GREEN, lw=2.2, marker="o", ms=3.5)
    axes[1].set_title("驗證集 Top-1 動作準確率" if zh else "Validation Top-1 Action Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)

    # Panel 3: Critic RMSE
    axes[2].plot(ep, va_rmse, color=C_PURPLE, lw=2.2, marker="s", ms=3.5)
    axes[2].set_title("Critic 價值預訓練誤差 (RMSE)" if zh else "Critic Pre-Training Error (RMSE)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Value RMSE")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_bc_curves", also_pdf)


def plot_eval_progression(
    dg_rows: list[dict[str, float]],
    sp_rows: list[dict[str, float]],
    out_dir: Path,
    lang: str,
    also_pdf: bool,
) -> None:
    if not dg_rows and not sp_rows:
        return
    zh = lang == "zh"
    labels: list[str] = []
    avg_p: list[float] = []
    top4: list[float] = []
    win: list[float] = []
    stage_split_idx: int | None = None

    for r in dg_rows:
        labels.append(f"DG-{int(r['round'])}")
        avg_p.append(r["eval_avg_place"])
        top4.append(r["eval_top4_rate"])
        win.append(r["eval_win_rate"])
    if dg_rows and sp_rows:
        stage_split_idx = len(labels) - 1
    for r in sp_rows:
        if dg_rows and int(r["generation"]) == 0:
            continue
        labels.append(f"SP-{int(r['generation'])}")
        avg_p.append(r["eval_avg_place"])
        top4.append(r["eval_top4_rate"])
        win.append(r["eval_win_rate"])

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel 1: Average Placement (Lower is better)
    ax0 = axes[0]
    ax0.plot(x, avg_p, color=C_BLUE, lw=2.3, marker="o", ms=5.5, label="Agent Avg Place")
    best_i = int(np.argmin(avg_p))
    ax0.scatter([best_i], [avg_p[best_i]], color=C_RED, s=110, marker="*", zorder=5, label=f"Best ({avg_p[best_i]:.2f})")
    ax0.axhline(4.5, color=C_GRAY, ls=":", lw=1.2, label="Random/Avg (4.50)")
    ax0.axhline(1.02, color=C_GREEN, ls="--", lw=1.2, label="Expert Ceiling (1.02)")
    if stage_split_idx is not None:
        ax0.axvline(stage_split_idx + 0.5, color=C_PURPLE, ls="-.", lw=1.1, alpha=0.7)
        ax0.text(stage_split_idx + 0.65, 7.6, "Self-Play PPO →", color=C_PURPLE, fontsize=8.5, fontweight="bold")
    ax0.set_ylim(0.5, 8.2)
    ax0.invert_yaxis()
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=35, ha="right")
    ax0.set_title("平均名次變化（越低越好）" if zh else "Anchor Eval: Avg Placement (Lower is Better)")
    ax0.set_ylabel("Avg Placement (1st - 8th)")
    ax0.legend(loc="lower right")

    # Panel 2: Top-4 & Win Rate
    ax1 = axes[1]
    ax1.plot(x, top4, color=C_GREEN, lw=2.3, marker="o", ms=5.0, label="Top-4 吃分率" if zh else "Top-4 Rate (%)")
    ax1.plot(x, win, color=C_ORANGE, lw=2.3, marker="s", ms=5.0, label="Win 吃雞率" if zh else "Win Rate (%)")
    ax1.axhline(50.0, color=C_GRAY, ls=":", lw=1.1, label="50% Baseline")
    if stage_split_idx is not None:
        ax1.axvline(stage_split_idx + 0.5, color=C_PURPLE, ls="-.", lw=1.1, alpha=0.7)
    ax1.set_ylim(-3, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right")
    ax1.set_title("吃分率與吃雞率曲線" if zh else "Anchor Eval: Top-4 & Win Rate (%)")
    ax1.set_ylabel("Rate (%)")
    ax1.legend(loc="lower right")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_eval_progression", also_pdf)


def plot_ppo_tensorboard(
    tb: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    lang: str,
    also_pdf: bool,
) -> None:
    if not tb:
        return
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0))

    # Panel 1: Episode Reward Mean
    if "rollout/ep_rew_mean" in tb:
        s, v = tb["rollout/ep_rew_mean"]
        axes[0].plot(s / 1e3, v, color=C_BLUE, alpha=0.28, lw=1.0)
        axes[0].plot(s / 1e3, ema_smooth(v, 0.2), color=C_BLUE, lw=2.2, label="EMA Reward")
        axes[0].set_title("回合平均回報 (TensorBoard)" if zh else "PPO Episode Reward Mean")
        axes[0].set_xlabel("Timesteps (×1k)")
        axes[0].set_ylabel("Ep Reward Mean")
        axes[0].legend()
    else:
        axes[0].set_visible(False)

    # Panel 2: Value Loss & Policy Loss
    has_loss = False
    if "train/value_loss" in tb:
        s, v = tb["train/value_loss"]
        axes[1].plot(s / 1e3, v, color=C_RED, alpha=0.25, lw=1.0)
        axes[1].plot(s / 1e3, ema_smooth(v, 0.2), color=C_RED, lw=2.2, label="Value Loss")
        has_loss = True
    if "train/policy_gradient_loss" in tb:
        s, v = tb["train/policy_gradient_loss"]
        ax_pg = axes[1].twinx()
        ax_pg.plot(s / 1e3, ema_smooth(v, 0.2), color=C_ORANGE, lw=1.8, ls="--", label="Policy Grad Loss")
        ax_pg.set_ylabel("Policy Grad Loss", color=C_ORANGE)
        ax_pg.spines["top"].set_visible(False)
        has_loss = True
    if has_loss:
        axes[1].set_title("PPO Value / Policy 損失" if zh else "PPO Value & Policy Loss")
        axes[1].set_xlabel("Timesteps (×1k)")
        axes[1].set_ylabel("Value Loss", color=C_RED)
        axes[1].legend(loc="upper right")
    else:
        axes[1].set_visible(False)

    # Panel 3: Approx KL & Entropy
    has_kl = False
    if "train/approx_kl" in tb:
        s, v = tb["train/approx_kl"]
        axes[2].plot(s / 1e3, ema_smooth(v, 0.2), color=C_PURPLE, lw=2.1, label="Approx KL")
        axes[2].axhline(0.03, color=C_GRAY, ls=":", lw=1.1, label="Target KL (0.03)")
        has_kl = True
    if "train/entropy_loss" in tb:
        s, v = tb["train/entropy_loss"]
        ax_ent = axes[2].twinx()
        ax_ent.plot(s / 1e3, -ema_smooth(v, 0.2), color=C_GREEN, lw=1.8, ls="--", label="Policy Entropy")
        ax_ent.set_ylabel("Policy Entropy", color=C_GREEN)
        ax_ent.spines["top"].set_visible(False)
        has_kl = True
    if has_kl:
        axes[2].set_title("KL 散度與策略熵" if zh else "PPO Approx KL & Policy Entropy")
        axes[2].set_xlabel("Timesteps (×1k)")
        axes[2].set_ylabel("Approx KL", color=C_PURPLE)
        axes[2].legend(loc="upper right")
    else:
        axes[2].set_visible(False)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_ppo_tensorboard", also_pdf)


def plot_summary_2x2(
    bc_rows: list[dict[str, float]],
    dg_rows: list[dict[str, float]],
    sp_rows: list[dict[str, float]],
    tb: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    lang: str,
    also_pdf: bool,
) -> None:
    """Compact 2x2 summary panel ideal for a 2-column CVPR paper or presentation slide."""
    zh = lang == "zh"
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))

    # (0, 0) Avg Placement Progression
    ax = axes[0, 0]
    labels, avg_p, top4, win = [], [], [], []
    for r in dg_rows:
        labels.append(f"DG{int(r['round'])}")
        avg_p.append(r["eval_avg_place"])
        top4.append(r["eval_top4_rate"])
        win.append(r["eval_win_rate"])
    for r in sp_rows:
        if dg_rows and int(r["generation"]) == 0:
            continue
        labels.append(f"G{int(r['generation'])}")
        avg_p.append(r["eval_avg_place"])
        top4.append(r["eval_top4_rate"])
        win.append(r["eval_win_rate"])

    if avg_p:
        x = np.arange(len(labels))
        ax.plot(x, avg_p, color=C_BLUE, lw=2.3, marker="o", ms=5.0, label="Agent")
        bi = int(np.argmin(avg_p))
        ax.scatter([bi], [avg_p[bi]], color=C_RED, s=110, marker="*", zorder=5, label=f"Best ({avg_p[bi]:.2f})")
        ax.axhline(4.5, color=C_GRAY, ls=":", lw=1.1, label="Avg (4.50)")
        ax.axhline(1.02, color=C_GREEN, ls="--", lw=1.1, label="Expert (1.02)")
        ax.set_ylim(0.5, 8.2)
        ax.invert_yaxis()
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.legend(loc="lower right", ncol=2)
    ax.set_title("(a) 平均名次曲線" if zh else "(a) Anchor Eval: Avg Placement (↓)")
    ax.set_ylabel("Avg Placement")

    # (0, 1) Top-4 & Win Rate
    ax = axes[0, 1]
    if top4:
        x = np.arange(len(labels))
        ax.plot(x, top4, color=C_GREEN, lw=2.3, marker="o", ms=5.0, label="Top-4 吃分率" if zh else "Top-4 Rate")
        ax.plot(x, win, color=C_ORANGE, lw=2.3, marker="s", ms=4.5, label="Win 吃雞率" if zh else "Win Rate")
        ax.axhline(50.0, color=C_GRAY, ls=":", lw=1.0)
        ax.set_ylim(-3, 105)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.legend(loc="lower right")
    ax.set_title("(b) 吃分率與吃雞率" if zh else "(b) Top-4 & Win Rate (%) (↑)")
    ax.set_ylabel("Rate (%)")

    # (1, 0) BC Actor Loss & Val Accuracy
    ax = axes[1, 0]
    if bc_rows:
        ep = np.array([r["epoch"] for r in bc_rows])
        ax.plot(ep, [r["train_pi_loss"] for r in bc_rows], color=C_BLUE, lw=2.0, label="Train Loss")
        ax.plot(ep, [r["val_pi_loss"] for r in bc_rows], color=C_ORANGE, lw=2.0, ls="--", label="Val Loss")
        ax_r = ax.twinx()
        ax_r.plot(ep, [r["val_top1_acc"] for r in bc_rows], color=C_GREEN, lw=1.8, ls="-.", label="Val Acc (%)")
        ax_r.set_ylabel("Top-1 Acc (%)", color=C_GREEN)
        ax_r.set_ylim(0, 100)
        ax_r.spines["top"].set_visible(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right")
    ax.set_title("(c) 聯合 BC 預訓練收斂" if zh else "(c) Joint Actor+Critic BC Pre-Training")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")

    # (1, 1) PPO TensorBoard Reward & Value Loss
    ax = axes[1, 1]
    if "rollout/ep_rew_mean" in tb:
        s, v = tb["rollout/ep_rew_mean"]
        ax.plot(s / 1e3, v, color=C_BLUE, alpha=0.25, lw=1.0)
        ax.plot(s / 1e3, ema_smooth(v, 0.2), color=C_BLUE, lw=2.2, label="Ep Reward Mean")
    ax_v = None
    if "train/value_loss" in tb:
        s, v = tb["train/value_loss"]
        ax_v = ax.twinx()
        ax_v.plot(s / 1e3, ema_smooth(v, 0.2), color=C_RED, lw=1.8, ls="--", label="Value Loss")
        ax_v.set_ylabel("Value Loss", color=C_RED)
        ax_v.spines["top"].set_visible(False)
    ax.set_title("(d) PPO 回合回報與 Value Loss" if zh else "(d) PPO Reward & Value Loss (TensorBoard)")
    ax.set_xlabel("Timesteps (×1k)")
    ax.set_ylabel("Ep Reward Mean", color=C_BLUE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_v.get_legend_handles_labels() if ax_v is not None else ([], [])
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, loc="center right")

    fig.suptitle(
        "TFT Set 18 強化學習訓練曲線總覽" if zh else "TFT Set 18 RL Training & Evaluation Curves",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_report_summary_2x2", also_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-plot TFT Set 18 training curves from TensorBoard & CSV logs.")
    parser.add_argument("--tb-dir", type=str, default=str(ROOT / "tb_logs" / "self_play"))
    parser.add_argument("--logs-dir", type=str, default=str(ROOT / "logs"))
    parser.add_argument("--text-log", type=str, default=None, help="Optional console log file with [Gen XX Anchor Eval] lines.")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "figures"))
    parser.add_argument("--lang", choices=["en", "zh"], default="en", help="Figure label language (en for CVPR, zh for slides).")
    parser.add_argument("--pdf", action="store_true", help="Also export vector PDFs alongside 300-DPI PNGs.")
    parser.add_argument("--demo", action="store_true", help="Generate preview figures using realistic demo curves.")
    args = parser.parse_args()

    configure_style(args.lang)
    out_dir = Path(args.out_dir)

    if args.demo:
        bc_rows, dg_rows, sp_rows, tb = build_demo_data()
    else:
        logs_dir = Path(args.logs_dir)
        bc_rows = read_csv_rows(logs_dir / "bc_metrics.csv")
        dg_rows = read_csv_rows(logs_dir / "dagger_metrics.csv")
        sp_rows = read_csv_rows(logs_dir / "self_play_metrics.csv")
        if args.text_log and not sp_rows:
            sp_rows = parse_text_eval_log(Path(args.text_log))
        tb = read_tensorboard_scalars(Path(args.tb_dir))

        if not (bc_rows or dg_rows or sp_rows or tb):
            print("No TensorBoard or CSV logs found yet! Run training first, or pass `--demo` to preview figures.")
            return

    plot_bc_curves(bc_rows, out_dir, args.lang, args.pdf)
    plot_eval_progression(dg_rows, sp_rows, out_dir, args.lang, args.pdf)
    plot_ppo_tensorboard(tb, out_dir, args.lang, args.pdf)
    plot_summary_2x2(bc_rows, dg_rows, sp_rows, tb, out_dir, args.lang, args.pdf)


if __name__ == "__main__":
    main()
