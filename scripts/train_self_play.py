"""Stabilized Vectorized PFSP Curriculum Self-Play MaskablePPO training for TFT S18.

Includes all advanced RL stabilization & scaling upgrades:
  1. Entity-Centric Self-Attention (Set Transformer) or MLP policy (`--arch attention|mlp`).
  2. Vectorized rollouts (`--n-envs 4`, `--vec dummy|subproc` for multi-core CPU scaling).
  3. Critic Warmup (`--critic-warmup-steps`): freezes Actor at start of PPO fine-tuning to prevent Critic Shock.
  4. Explicit KL-to-Teacher Monitoring & Soft Anchor (`BCKLAnchorCallback`) logging `train/kl_to_teacher`.
  5. AlphaStar-style PFSP (Prioritized Fictitious Self-Play) + 3-Stage Curriculum + 8-Player Elo Ladder.
  6. Performance-Gated Pool Promotion + Best-Model Tracking (`checkpoints/sp_best.zip`) + CSV/TB logging.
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
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.rl import TFTS18Env
from tft_s18.rl.networks import build_policy_kwargs
from tft_s18.rl.self_play import OpponentPool
from evaluate_agent import evaluate_model


def mask_fn(env: TFTS18Env):
    return env.unwrapped.action_masks()


def linear_schedule(initial_value: float, min_value: float):
    def func(progress_remaining: float) -> float:
        return min_value + progress_remaining * (initial_value - min_value)

    return func


def _make_subproc_env(
    config_path: str,
    ckpt_dir: str,
    bot_anchor_prob: float,
    expert_anchor_prob: float,
    seed: int,
):
    """Top-level picklable env factory for Windows/Linux SubprocVecEnv."""
    def _init():
        local_pool = OpponentPool(
            checkpoint_dir=ckpt_dir,
            bot_anchor_prob=bot_anchor_prob,
            expert_anchor_prob=expert_anchor_prob,
            use_pfsp=True,
            seed=seed,
        )
        local_pool.load_existing_checkpoints()
        raw = TFTS18Env(config_path=config_path, opponent_pool=local_pool, seed=seed)
        return ActionMasker(Monitor(raw), mask_fn)

    return _init


def make_vec_env(
    config_path: Path,
    pool: OpponentPool,
    n_envs: int,
    vec_mode: str = "dummy",
    ckpt_dir: Path | None = None,
    base_seed: int = 42,
):
    if vec_mode == "subproc" and n_envs > 1:
        fns = [
            _make_subproc_env(
                str(config_path),
                str(ckpt_dir or (ROOT / "checkpoints")),
                pool.bot_anchor_prob,
                pool.expert_anchor_prob,
                base_seed + i * 100,
            )
            for i in range(n_envs)
        ]
        return SubprocVecEnv(fns)

    def _make_dummy(rank: int):
        def _init():
            raw = TFTS18Env(config_path=config_path, opponent_pool=pool, seed=base_seed + rank * 100)
            return ActionMasker(Monitor(raw), mask_fn)

        return _init

    return DummyVecEnv([_make_dummy(i) for i in range(n_envs)])


def set_actor_trainable(model: MaskablePPO, trainable: bool) -> None:
    """Freeze/unfreeze Actor AND shared features_extractor during Critic Warmup so BC Actor stays 100% intact."""
    policy = model.policy
    for p in policy.action_net.parameters():
        p.requires_grad = trainable
    if hasattr(policy.mlp_extractor, "policy_net"):
        for p in policy.mlp_extractor.policy_net.parameters():
            p.requires_grad = trainable
    if hasattr(policy, "features_extractor") and policy.features_extractor is not None:
        for p in policy.features_extractor.parameters():
            p.requires_grad = trainable


class BCKLAnchorCallback(BaseCallback):
    """
    Monitors KL divergence D_KL(pi_curr || pi_teacher) on each rollout buffer and applies
    a gentle supervised KL pull-back step whenever KL exceeds `kl_soft_limit`, preventing
    catastrophic policy drift during early Self-Play generations.
    """

    def __init__(
        self,
        teacher_policy: torch.nn.Module,
        kl_coef: float = 0.08,
        kl_soft_limit: float = 0.25,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.teacher = copy.deepcopy(teacher_policy).eval()
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.kl_coef = kl_coef
        self.kl_soft_limit = kl_soft_limit

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self.kl_coef <= 0.0:
            return
        buf = self.model.rollout_buffer
        obs_np = buf.observations.reshape(-1, buf.observations.shape[-1])
        raw_masks = getattr(buf, "action_masks", None)
        if raw_masks is None or len(obs_np) == 0:
            return
        masks_np = raw_masks.reshape(-1, raw_masks.shape[-1]).astype(bool)

        idx = np.random.choice(len(obs_np), size=min(512, len(obs_np)), replace=False)
        device = self.model.device
        obs_t = torch.tensor(obs_np[idx], dtype=torch.float32, device=device)
        mask_t = torch.tensor(masks_np[idx], dtype=torch.bool, device=device)

        with torch.no_grad():
            t_feat = self.teacher.extract_features(obs_t)
            t_pi, _ = self.teacher.mlp_extractor(t_feat)
            t_logits = self.teacher.action_net(t_pi).masked_fill(~mask_t, -1e8)
            t_log_probs = F.log_softmax(t_logits, dim=-1)

        policy = self.model.policy
        policy.train()
        c_feat = policy.extract_features(obs_t)
        c_pi, _ = policy.mlp_extractor(c_feat)
        c_logits = policy.action_net(c_pi).masked_fill(~mask_t, -1e8)
        c_log_probs = F.log_softmax(c_logits, dim=-1)
        c_probs = c_log_probs.exp()

        kl = (c_probs * (c_log_probs - t_log_probs)).sum(dim=-1).mean()
        self.logger.record("train/kl_to_teacher", float(kl.item()))

        if float(kl.item()) > self.kl_soft_limit:
            # Dedicated SGD step avoids polluting PPO's Adam momentum buffers
            kl_opt = torch.optim.SGD(policy.parameters(), lr=5e-4)
            loss = self.kl_coef * kl
            kl_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
            kl_opt.step()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stabilized PFSP Curriculum Self-Play MaskablePPO for TFT S18.")
    parser.add_argument("--iterations", type=int, default=12, help="Number of self-play generations.")
    parser.add_argument("--steps-per-iter", type=int, default=65_536, help="Timesteps per generation.")
    parser.add_argument("--n-envs", type=int, default=4, help="Parallel vectorized environments.")
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="dummy", help="DummyVecEnv (shared live PFSP) or SubprocVecEnv (multi-core).")
    parser.add_argument("--arch", choices=["attention", "mlp"], default="attention", help="Policy architecture when training from scratch.")
    parser.add_argument("--eval-seeds", type=int, default=30, help="Eval games per generation.")
    parser.add_argument("--pool-size", type=int, default=12, help="Max historical snapshots kept.")
    parser.add_argument("--init-model", type=str, default=None, help="BC/DAgger warm-start MaskablePPO .zip.")
    parser.add_argument("--critic-warmup-steps", type=int, default=8192, help="Steps to warm up Critic with frozen Actor.")
    parser.add_argument("--kl-anchor-coef", type=float, default=0.04, help="Soft KL-to-teacher pull-back coef (0 to disable).")
    parser.add_argument("--lr", type=float, default=None, help="Initial LR (default: 1e-4 warmstart, 3e-4 scratch).")
    parser.add_argument("--curriculum", action="store_true", default=True, help="Enable 3-stage curriculum opponent ramping.")
    parser.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    parser.add_argument("--log-csv", type=str, default=str(ROOT / "logs" / "self_play_metrics.csv"))
    args = parser.parse_args()

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Dedicated clean PFSP pool dir so subproc workers ONLY load promoted snapshots from THIS run!
    pool_dir = ckpt_dir / "pfsp_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    for old_z in pool_dir.glob("sp_iter_*.zip"):
        old_z.unlink(missing_ok=True)

    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sp_rows: list[dict[str, float]] = []

    pool = OpponentPool(
        checkpoint_dir=pool_dir,
        max_pool_size=args.pool_size,
        bot_anchor_prob=0.85 if args.curriculum else 0.25,
        expert_anchor_prob=0.00 if args.curriculum else 0.15,
        latest_prob=0.35,
        use_pfsp=True,
    )
    env = make_vec_env(cfg, pool=pool, n_envs=args.n_envs, vec_mode=args.vec, ckpt_dir=pool_dir, base_seed=42)

    init_lr = args.lr if args.lr is not None else (5e-5 if args.init_model else 3e-4)
    min_lr = init_lr * 0.2
    n_steps_per_env = max(512, 2048 // max(1, args.n_envs))
    kl_callback: BCKLAnchorCallback | None = None

    if args.init_model:
        model = MaskablePPO.load(
            args.init_model,
            env=env,
            custom_objects={
                "learning_rate": linear_schedule(init_lr, min_lr),
                "clip_range": 0.12,
                "ent_coef": 0.005,
                "target_kl": 0.02,
                "n_epochs": 4,
                "n_steps": n_steps_per_env,
                "batch_size": 256,
            },
            tensorboard_log=str(ROOT / "tb_logs" / "self_play"),
        )
        print(f"Warm-started from {args.init_model} (lr={init_lr:.1e}->{min_lr:.1e}, n_epochs=4, clip=0.12, target_kl=0.02, vec={args.vec})")

        if args.kl_anchor_coef > 0.0:
            kl_callback = BCKLAnchorCallback(model.policy, kl_coef=args.kl_anchor_coef)

        base_stats = evaluate_model(cfg, model=model, num_seeds=args.eval_seeds, opponent_pool=None)
        best_avg_place = base_stats["avg_placement"]
        best_board_power = base_stats.get("avg_board_power", 0.0)
        print(
            f"[Gen 00 Warmstart Eval] Avg Place: {base_stats['avg_placement']:.2f} | "
            f"Top-4 吃分率: {base_stats['top4_rate']:.1f}% | Win 吃雞率: {base_stats['win_rate']:.1f}% | "
            f"Power: {best_board_power:.1f}/100"
        )
        model.save(str(ckpt_dir / "sp_best.zip"))
        sp_rows.append({
            "generation": 0,
            "total_timesteps": 0,
            "pool_size": 0,
            "bot_anchor_prob": pool.bot_anchor_prob,
            "expert_anchor_prob": pool.expert_anchor_prob,
            "ego_elo": pool.ego_elo,
            "eval_avg_place": base_stats["avg_placement"],
            "eval_top4_rate": base_stats["top4_rate"],
            "eval_win_rate": base_stats["win_rate"],
            "eval_avg_board_power": round(best_board_power, 2),
            "eval_win_board_power": round(base_stats.get("win_board_power", 0.0), 2),
            "promoted": 1,
        })

        if args.critic_warmup_steps > 0:
            print(f"\n=== Phase 0: Critic Warmup ({args.critic_warmup_steps:,} steps, Actor frozen) ===")
            set_actor_trainable(model, False)
            model.learn(total_timesteps=args.critic_warmup_steps, reset_num_timesteps=False)
            set_actor_trainable(model, True)
            print("Critic warmup complete — Actor unfrozen for full PFSP Self-Play.")
    else:
        model = MaskablePPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=linear_schedule(init_lr, min_lr),
            n_steps=n_steps_per_env,
            batch_size=256,
            n_epochs=6,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.20,
            ent_coef=0.015,
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=0.04,
            policy_kwargs=build_policy_kwargs(arch=args.arch),
            tensorboard_log=str(ROOT / "tb_logs" / "self_play"),
            verbose=1,
        )
        best_avg_place = 8.0
        best_board_power = 0.0

    consecutive_regressions = 0
    for it in range(1, args.iterations + 1):
        progress = it / max(1, args.iterations)
        if args.curriculum:
            # Performance-gated curriculum: only ramp up v17 EconExpertPolicy after mastering HeuristicBot!
            if best_avg_place > 4.2:
                pool.set_curriculum(bot_anchor_prob=0.85, expert_anchor_prob=0.00, latest_prob=0.35)
            elif best_avg_place > 3.2:
                pool.set_curriculum(bot_anchor_prob=0.55, expert_anchor_prob=0.08, latest_prob=0.35)
            elif best_avg_place > 2.4:
                pool.set_curriculum(bot_anchor_prob=0.35, expert_anchor_prob=0.15, latest_prob=0.40)
            else:
                pool.set_curriculum(bot_anchor_prob=0.20, expert_anchor_prob=0.25, latest_prob=0.40)

        # Gently decay KL-to-teacher pull-back so late Self-Play can surpass the teacher
        if kl_callback is not None:
            kl_callback.kl_coef = args.kl_anchor_coef * max(0.0, 1.0 - progress)

        # Rebuild SubprocVecEnv each generation so worker processes load newly promoted checkpoints
        if args.vec == "subproc" and args.n_envs > 1 and it > 1:
            env.close()
            env = make_vec_env(cfg, pool=pool, n_envs=args.n_envs, vec_mode="subproc", ckpt_dir=pool_dir, base_seed=42 + it * 1000)
            model.set_env(env)

        print(
            f"\n=== Self-Play Generation {it}/{args.iterations} "
            f"(pool={len(pool.policy_snapshots)}, PFSP=ON, Elo={pool.ego_elo:.0f}, "
            f"bot={pool.bot_anchor_prob:.2f}, expert={pool.expert_anchor_prob:.2f}) ==="
        )
        model.learn(total_timesteps=args.steps_per_iter, reset_num_timesteps=False, callback=kl_callback)

        stats = evaluate_model(config_path=cfg, model=model, num_seeds=args.eval_seeds, opponent_pool=None)
        avg_p = stats["avg_placement"]
        avg_pwr = stats.get("avg_board_power", 0.0)
        win_pwr = stats.get("win_board_power", 0.0)
        print(
            f"[Gen {it:02d} Anchor Eval] Avg Place: {avg_p:.2f} | "
            f"Top-4 吃分率: {stats['top4_rate']:.1f}% | Win 吃雞率: {stats['win_rate']:.1f}% | "
            f"Power: {avg_pwr:.1f} (Win {win_pwr:.1f}) | Ego Elo: {pool.ego_elo:.0f}"
        )

        ckpt_path = ckpt_dir / f"sp_iter_{it:03d}.zip"
        model.save(str(ckpt_path))

        is_new_best = (avg_p < best_avg_place) or (
            abs(avg_p - best_avg_place) <= 0.05 and avg_pwr > best_board_power
        )
        if is_new_best:
            best_avg_place = min(best_avg_place, avg_p)
            best_board_power = max(best_board_power, avg_pwr)
            consecutive_regressions = 0
            model.save(str(ckpt_dir / "sp_best.zip"))
            print(
                f"  -> New Best Model Saved! (checkpoints/sp_best.zip, "
                f"Avg Place {best_avg_place:.2f}, Power {avg_pwr:.1f})"
            )
        elif avg_p > best_avg_place + 0.9:
            consecutive_regressions += 1
        else:
            consecutive_regressions = 0

        promoted = 0
        if avg_p <= min(5.0, best_avg_place + 0.30) or (
            avg_p <= best_avg_place + 0.45 and avg_pwr >= best_board_power + 3.0
        ):
            pool_ckpt = pool_dir / ckpt_path.name
            model.save(str(pool_ckpt))
            pool.register_checkpoint(pool_ckpt, deterministic=False)
            promoted = 1
            print(f"  -> Promoted {pool_ckpt.name} into PFSP Pool (pool={len(pool.policy_snapshots)})")
        else:
            print(f"  -> Skipped pool promotion (Avg Place {avg_p:.2f} regressed vs best {best_avg_place:.2f})")

        # Automatic collapse rollback: if policy collapses > 0.9 places for 2 straight gens, restore sp_best weights
        if consecutive_regressions >= 2 and (ckpt_dir / "sp_best.zip").exists():
            print(
                f"  -> [Rollback Guard] Reloading checkpoints/sp_best.zip (Avg Place {best_avg_place:.2f}) "
                f"to recover from policy collapse!"
            )
            best_loaded = MaskablePPO.load(str(ckpt_dir / "sp_best.zip"), device=model.device)
            model.policy.load_state_dict(best_loaded.policy.state_dict())
            consecutive_regressions = 0

        model.logger.record("eval/avg_placement", float(avg_p))
        model.logger.record("eval/top4_rate", float(stats["top4_rate"]))
        model.logger.record("eval/win_rate", float(stats["win_rate"]))
        model.logger.record("eval/avg_board_power", float(avg_pwr))
        model.logger.record("eval/win_board_power", float(win_pwr))
        model.logger.record("eval/ego_elo", float(pool.ego_elo))
        model.logger.dump(step=model.num_timesteps)

        sp_rows.append({
            "generation": it,
            "total_timesteps": int(model.num_timesteps),
            "pool_size": len(pool.policy_snapshots),
            "bot_anchor_prob": pool.bot_anchor_prob,
            "expert_anchor_prob": pool.expert_anchor_prob,
            "ego_elo": round(pool.ego_elo, 1),
            "eval_avg_place": float(avg_p),
            "eval_top4_rate": float(stats["top4_rate"]),
            "eval_win_rate": float(stats["win_rate"]),
            "eval_avg_board_power": round(float(avg_pwr), 2),
            "eval_win_board_power": round(float(win_pwr), 2),
            "promoted": promoted,
        })
        with log_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sp_rows[0].keys()))
            w.writeheader()
            w.writerows(sp_rows)
        pool.save_ladder(ROOT / "logs" / "elo_ladder.json")

    env.close()
    final_path = ROOT / "model_s18_self_play_latest.zip"
    model.save(str(final_path))
    print(
        f"\nFinished PFSP Self-Play! Latest: {final_path} | Best: {ckpt_dir / 'sp_best.zip'} "
        f"(Best Anchor Avg Place: {best_avg_place:.2f}, Final Elo: {pool.ego_elo:.0f})"
    )


if __name__ == "__main__":
    main()
