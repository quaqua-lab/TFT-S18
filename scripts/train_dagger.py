"""DAgger (Dataset Aggregation) interactive imitation learning to eliminate BC Covariate Shift.

Rolls out the current student MaskablePPO policy in live TFT Set 18 games, queries the
upgraded 8-pillar EconExpertPolicy on every state the student actually visits, aggregates
the newly labeled (obs, mask, expert_action, mc_return) transitions into the dataset, and
fine-tunes both Actor and Critic.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl import TFTS18Env
from tft_s18.rl.bots import EconExpertPolicy
from tft_s18.rl.self_play import OpponentPool
from collect_bc_data import compute_mc_returns
from evaluate_agent import evaluate_model
from train_bc import compute_sample_weights, masked_cross_entropy


def mask_fn(env: TFTS18Env):
    return env.action_masks()


def rollout_and_label(
    model: MaskablePPO,
    config_path: Path,
    num_episodes: int,
    beta_expert: float,
    seed_start: int,
    gamma: float = 0.995,
    expert_opp_prob: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Execute student (mixed with beta_expert) while querying EconExpertPolicy for labels."""
    pool = OpponentPool(
        bot_anchor_prob=1.0 - expert_opp_prob,
        expert_anchor_prob=expert_opp_prob,
        seed=seed_start + 77,
    )
    env = TFTS18Env(config_path=config_path, opponent_pool=pool, seed=seed_start)
    expert = EconExpertPolicy(target_econ=50, clutch_hp=30)
    rng = np.random.default_rng(seed_start)

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ret_list: list[float] = []
    places: list[int] = []

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed_start + ep)
        done = False
        ep_rewards: list[float] = []
        while not done:
            mask = env.action_masks()
            expert_act = expert.select_action(env.engine, env.agent_id, mask)

            obs_list.append(obs.copy())
            mask_list.append(mask.copy())
            act_list.append(expert_act)

            if rng.random() < beta_expert:
                exec_act = expert_act
            else:
                pred_act, _ = model.predict(obs, action_masks=mask, deterministic=False)
                exec_act = int(pred_act)

            obs, rew, term, trunc, info = env.step(exec_act)
            ep_rewards.append(float(rew))
            done = term or trunc

        ret_list.extend(compute_mc_returns(ep_rewards, gamma=gamma))
        places.append(int(info["placement"]))

    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(mask_list, dtype=bool),
        np.asarray(act_list, dtype=np.int64),
        np.asarray(ret_list, dtype=np.float32),
        float(np.mean(places)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DAgger interactive imitation learning for TFT S18.")
    parser.add_argument("--init-model", type=str, default=str(ROOT / "checkpoints" / "bc_warmstart.zip"))
    parser.add_argument("--base-data", type=str, default=str(ROOT / "data" / "bc_expert_dataset.npz"))
    parser.add_argument("--rounds", type=int, default=4, help="Number of DAgger aggregation rounds.")
    parser.add_argument("--episodes-per-round", type=int, default=80, help="Student rollout games per round.")
    parser.add_argument("--epochs-per-round", type=int, default=6, help="Fine-tune epochs per round.")
    parser.add_argument("--eval-seeds", type=int, default=30, help="Anchor evaluation seeds per round.")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--max-buffer", type=int, default=250_000, help="Max transitions retained in buffer.")
    parser.add_argument("--out", type=str, default=str(ROOT / "checkpoints" / "dagger_best.zip"))
    parser.add_argument("--log-csv", type=str, default=str(ROOT / "logs" / "dagger_metrics.csv"))
    args = parser.parse_args()

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    env = ActionMasker(TFTS18Env(config_path=cfg, seed=42), mask_fn)
    model = MaskablePPO.load(args.init_model, env=env)
    device = model.device
    policy = model.policy

    npz = np.load(args.base_data)
    buf_obs = npz["obs"].astype(np.float32)
    buf_masks = npz["masks"].astype(bool)
    buf_acts = npz["actions"].astype(np.int64)
    buf_rets = (
        npz["returns"].astype(np.float32)
        if "returns" in npz
        else np.zeros(len(buf_acts), dtype=np.float32)
    )

    init_stats = evaluate_model(cfg, model=model, num_seeds=args.eval_seeds, opponent_pool=None)
    best_avg_place = init_stats["avg_placement"]
    best_state = copy.deepcopy(policy.state_dict())
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    dg_rows: list[dict[str, float]] = [{
        "round": 0,
        "beta_expert": 0.0,
        "buffer_size": len(buf_acts),
        "rollout_avg_place": init_stats["avg_placement"],
        "train_pi_loss": 0.0,
        "eval_avg_place": init_stats["avg_placement"],
        "eval_top4_rate": init_stats["top4_rate"],
        "eval_win_rate": init_stats["win_rate"],
    }]
    print(
        f"[Init Model Eval] Avg Place: {init_stats['avg_placement']:.2f} | "
        f"Top-4 吃分率: {init_stats['top4_rate']:.1f}% | Win 吃雞率: {init_stats['win_rate']:.1f}%"
    )

    for r in range(1, args.rounds + 1):
        beta = max(0.0, 0.35 * (0.5 ** (r - 1)))  # 0.35 -> 0.175 -> 0.0875 -> 0.04
        print(f"\n=== DAgger Round {r}/{args.rounds} (beta_expert={beta:.2f}, buffer={len(buf_acts):,}) ===")
        new_obs, new_masks, new_acts, new_rets, rollout_place = rollout_and_label(
            model=model,
            config_path=cfg,
            num_episodes=args.episodes_per_round,
            beta_expert=beta,
            seed_start=5000 + r * 1000,
        )
        print(f"Collected {len(new_acts):,} on-policy states (rollout Avg Place: {rollout_place:.2f})")

        buf_obs = np.concatenate([buf_obs, new_obs], axis=0)[-args.max_buffer :]
        buf_masks = np.concatenate([buf_masks, new_masks], axis=0)[-args.max_buffer :]
        buf_acts = np.concatenate([buf_acts, new_acts], axis=0)[-args.max_buffer :]
        buf_rets = np.concatenate([buf_rets, new_rets], axis=0)[-args.max_buffer :]
        weights = compute_sample_weights(buf_acts, power=0.35)

        loader = DataLoader(
            TensorDataset(
                torch.tensor(buf_obs),
                torch.tensor(buf_masks),
                torch.tensor(buf_acts),
                torch.tensor(buf_rets),
                torch.tensor(weights),
            ),
            batch_size=256,
            shuffle=True,
        )
        optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr * (0.8 ** (r - 1)), weight_decay=1e-4)

        policy.train()
        for ep in range(1, args.epochs_per_round + 1):
            tot_pi = 0.0
            for b_obs, b_mask, b_act, b_ret, b_w in loader:
                b_obs, b_mask = b_obs.to(device), b_mask.to(device)
                b_act, b_ret, b_w = b_act.to(device), b_ret.to(device), b_w.to(device)

                feat = policy.extract_features(b_obs)
                l_pi, l_vf = policy.mlp_extractor(feat)
                raw_logits = policy.action_net(l_pi)
                pi_loss = (masked_cross_entropy(raw_logits, b_mask, b_act, label_smoothing=0.02) * b_w).mean()
                vf_loss = F.smooth_l1_loss(policy.value_net(l_vf).squeeze(-1), b_ret)
                loss = pi_loss + 0.25 * vf_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
                optimizer.step()
                tot_pi += float(pi_loss.item()) * len(b_act)
            if ep == args.epochs_per_round:
                final_pi_loss = tot_pi / len(buf_acts)
                print(f"  DAgger Round {r} Final Epoch Pi Loss: {final_pi_loss:.4f}")

        policy.eval()
        stats = evaluate_model(cfg, model=model, num_seeds=args.eval_seeds, opponent_pool=None)
        print(
            f"[DAgger Round {r} Eval] Avg Place: {stats['avg_placement']:.2f} | "
            f"Top-4 吃分率: {stats['top4_rate']:.1f}% | Win 吃雞率: {stats['win_rate']:.1f}%"
        )
        dg_rows.append({
            "round": r,
            "beta_expert": beta,
            "buffer_size": len(buf_acts),
            "rollout_avg_place": rollout_place,
            "train_pi_loss": final_pi_loss,
            "eval_avg_place": stats["avg_placement"],
            "eval_top4_rate": stats["top4_rate"],
            "eval_win_rate": stats["win_rate"],
        })
        with log_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dg_rows[0].keys()))
            w.writeheader()
            w.writerows(dg_rows)
        if stats["avg_placement"] <= best_avg_place:
            best_avg_place = stats["avg_placement"]
            best_state = copy.deepcopy(policy.state_dict())
            print(f"  -> New Best DAgger Model! (Avg Place {best_avg_place:.2f})")

    np.savez_compressed(
        ROOT / "data" / "dagger_dataset.npz",
        obs=buf_obs, masks=buf_masks, actions=buf_acts, returns=buf_rets,
    )
    policy.load_state_dict(best_state)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"\nSaved Best DAgger Model -> {out_path} (Best Avg Place: {best_avg_place:.2f})")
    print(f"Next step: python scripts/train_self_play.py --init-model {out_path}")


if __name__ == "__main__":
    main()
