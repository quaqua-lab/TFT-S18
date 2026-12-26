"""Joint Actor+Critic Masked Behavioral Cloning (BC) pre-training for MaskablePPO.

Fixes the two classic BC-to-PPO failure modes:
  1. Critic Shock: jointly trains the Value Network (vf) against Monte-Carlo discounted returns
     using Smooth L1 (Huber) loss so PPO advantages are well-calibrated from Step 1.
  2. Action Class Imbalance: applies smoothed inverse-frequency weights across action categories
     so rare high-leverage decisions (Augment pick/reroll, Carousel, Board Swap, Item Slam) are
     learned accurately alongside frequent Shop/Reroll/End actions.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl import TFTS18Env
from tft_s18.rl.action_space import ActionCodec
from tft_s18.rl.networks import build_policy_kwargs



def masked_cross_entropy(
    logits: torch.Tensor,
    mask: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy with label smoothing strictly over LEGAL (mask=True) actions."""
    masked_logits = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
    if label_smoothing <= 0.0:
        return nll
    valid_cnt = mask.float().sum(dim=-1).clamp(min=1.0)
    smooth_loss = -(log_probs.masked_fill(~mask, 0.0).sum(dim=-1)) / valid_cnt
    return (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss


def mask_fn(env: TFTS18Env):
    return env.action_masks()


def action_category_id(act: int) -> int:
    if act == ActionCodec.END_PLANNING:
        return 0
    if act == ActionCodec.REROLL:
        return 1
    if act == ActionCodec.BUY_XP:
        return 2
    if ActionCodec.BUY_SHOP_START <= act < ActionCodec.BUY_SHOP_START + 5:
        return 3
    if act == ActionCodec.BUY_WISP:
        return 4
    if ActionCodec.SELL_BENCH_START <= act < ActionCodec.SELL_BENCH_START + 9:
        return 5
    if ActionCodec.SELL_BOARD_START <= act < ActionCodec.SELL_BOARD_START + 28:
        return 6
    if ActionCodec.DEPLOY_BENCH_START <= act < ActionCodec.DEPLOY_BENCH_START + 9:
        return 7
    if ActionCodec.EQUIP_BOARD_START <= act < ActionCodec.EQUIP_BOARD_START + 28:
        return 8
    if ActionCodec.PICK_AUG_START <= act < ActionCodec.PICK_AUG_START + 3:
        return 9
    if ActionCodec.REROLL_AUG_START <= act < ActionCodec.REROLL_AUG_START + 3:
        return 10
    return 11  # Carousel


def compute_sample_weights(actions: np.ndarray, power: float = 0.35) -> np.ndarray:
    """Gentle inverse-frequency weighting by action category to boost rare strategic actions."""
    cats = np.array([action_category_id(int(a)) for a in actions], dtype=np.int64)
    counts = np.bincount(cats, minlength=12).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv = (len(actions) / (12.0 * counts)) ** power
    inv = np.clip(inv, 0.5, 3.5)
    weights = inv[cats]
    return (weights / weights.mean()).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint Actor+Critic Masked BC warm-start for MaskablePPO.")
    parser.add_argument("--data", type=str, default=str(ROOT / "data" / "bc_expert_dataset.npz"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--vf-coef", type=float, default=0.25, help="Critic Huber loss weight.")
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--arch", choices=["attention", "mlp"], default="attention", help="Entity Attention (Set Transformer) or flat MLP.")
    parser.add_argument("--hidden", type=int, nargs="+", default=None, help="Policy/Value head hidden sizes.")
    parser.add_argument("--out", type=str, default=str(ROOT / "checkpoints" / "bc_warmstart.zip"))
    parser.add_argument("--log-csv", type=str, default=str(ROOT / "logs" / "bc_metrics.csv"))
    args = parser.parse_args()

    npz = np.load(args.data)
    obs_np = npz["obs"].astype(np.float32)
    masks_np = npz["masks"].astype(bool)
    acts_np = npz["actions"].astype(np.int64)
    has_returns = "returns" in npz
    rets_np = npz["returns"].astype(np.float32) if has_returns else np.zeros(len(acts_np), dtype=np.float32)
    weights_np = compute_sample_weights(acts_np, power=0.35)

    n = len(acts_np)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    split = int(n * 0.9)
    tr_idx, va_idx = perm[:split], perm[split:]

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(obs_np[tr_idx]),
            torch.tensor(masks_np[tr_idx]),
            torch.tensor(acts_np[tr_idx]),
            torch.tensor(rets_np[tr_idx]),
            torch.tensor(weights_np[tr_idx]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_obs = torch.tensor(obs_np[va_idx])
    val_masks = torch.tensor(masks_np[va_idx])
    val_acts = torch.tensor(acts_np[va_idx])
    val_rets = torch.tensor(rets_np[va_idx])

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    env = ActionMasker(TFTS18Env(config_path=cfg, seed=42), mask_fn)

    policy_kwargs = build_policy_kwargs(arch=args.arch, hidden=args.hidden)
    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.008,
        target_kl=0.03,
        policy_kwargs=policy_kwargs,
        verbose=0,
    )

    device = model.device
    policy = model.policy
    policy.set_training_mode(True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(policy.state_dict())
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    bc_rows: list[dict[str, float]] = []

    print(
        f"Training Joint Actor+Critic BC on {split:,} train / {n - split:,} val samples "
        f"(obs_dim={obs_np.shape[1]}, arch={args.arch}, critic_pretrain={has_returns}, device={device})..."
    )
    for epoch in range(1, args.epochs + 1):
        policy.train()
        tr_pi_loss = 0.0
        tr_vf_loss = 0.0
        for b_obs, b_mask, b_act, b_ret, b_w in train_loader:
            b_obs = b_obs.to(device)
            b_mask = b_mask.to(device)
            b_act = b_act.to(device)
            b_ret = b_ret.to(device)
            b_w = b_w.to(device)

            features = policy.extract_features(b_obs)
            latent_pi, latent_vf = policy.mlp_extractor(features)
            raw_logits = policy.action_net(latent_pi)

            # Weighted masked cross-entropy with label smoothing ONLY over valid actions
            ce_per_sample = masked_cross_entropy(
                raw_logits, b_mask, b_act, label_smoothing=args.label_smoothing
            )
            pi_loss = (ce_per_sample * b_w).mean()

            # Critic pre-training against Monte-Carlo discounted returns
            if has_returns:
                pred_val = policy.value_net(latent_vf).squeeze(-1)
                vf_loss = F.smooth_l1_loss(pred_val, b_ret)
                loss = pi_loss + args.vf_coef * vf_loss
            else:
                vf_loss = torch.tensor(0.0, device=device)
                loss = pi_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            tr_pi_loss += float(pi_loss.item()) * len(b_act)
            tr_vf_loss += float(vf_loss.item()) * len(b_act)

        scheduler.step()

        policy.eval()
        with torch.no_grad():
            v_obs = val_obs.to(device)
            v_mask = val_masks.to(device)
            v_act = val_acts.to(device)
            v_ret = val_rets.to(device)
            v_feat = policy.extract_features(v_obs)
            v_pi, v_vf = policy.mlp_extractor(v_feat)
            v_logits = policy.action_net(v_pi).masked_fill(~v_mask, -1e8)
            v_pi_loss = float(F.cross_entropy(v_logits, v_act).item())
            v_acc = float((v_logits.argmax(dim=-1) == v_act).float().mean().item() * 100.0)
            v_rmse = (
                float(torch.sqrt(F.mse_loss(policy.value_net(v_vf).squeeze(-1), v_ret)).item())
                if has_returns
                else 0.0
            )

        if v_pi_loss < best_val_loss:
            best_val_loss = v_pi_loss
            best_state = copy.deepcopy(policy.state_dict())

        bc_rows.append({
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "train_pi_loss": tr_pi_loss / split,
            "train_vf_loss": tr_vf_loss / split,
            "val_pi_loss": v_pi_loss,
            "val_top1_acc": v_acc,
            "val_critic_rmse": v_rmse,
        })
        with log_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bc_rows[0].keys()))
            w.writeheader()
            w.writerows(bc_rows)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | LR: {scheduler.get_last_lr()[0]:.1e} | "
            f"Train Pi: {tr_pi_loss / split:.4f} | Val Pi: {v_pi_loss:.4f} | "
            f"Val Top-1: {v_acc:.2f}% | Val Critic RMSE: {v_rmse:.2f}"
        )

    policy.load_state_dict(best_state)
    policy.eval()
    cat_names = [
        "End", "Reroll", "BuyXP", "Shop", "Wisp", "BenchSell",
        "BoardSwap", "Deploy", "Equip", "PickAug", "RerollAug", "Carousel",
    ]
    with torch.no_grad():
        v_feat = policy.extract_features(val_obs.to(device))
        v_pi, _ = policy.mlp_extractor(v_feat)
        v_preds = policy.action_net(v_pi).masked_fill(~val_masks.to(device), -1e8).argmax(dim=-1).cpu().numpy()
        v_true = val_acts.numpy()
        v_cats = np.array([action_category_id(int(a)) for a in v_true])
        print("\n=== Per-Category Val Top-1 Accuracy ===")
        for cid, cname in enumerate(cat_names):
            sel = v_cats == cid
            if sel.any():
                acc = float((v_preds[sel] == v_true[sel]).mean() * 100.0)
                print(f"  {cname:10s}: {acc:5.1f}% (n={int(sel.sum()):,})")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"\nSaved best Joint Actor+Critic BC checkpoint -> {out_path} (best Val Pi Loss={best_val_loss:.4f})")
    print(f"Next step (recommended): python scripts/train_dagger.py --init-model {out_path}")


if __name__ == "__main__":
    main()
