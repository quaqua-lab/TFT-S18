"""Multi-seed evaluation benchmark reporting Avg Placement, Top-4 Rate (吃分率), and Win Rate (吃雞率)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.core import Phase, TFTGameEngine
from tft_s18.core.power_score import compute_board_power_score
from tft_s18.rl.bots import EconExpertPolicy, HeuristicBot
from tft_s18.rl.env import TFTS18Env
from tft_s18.rl.self_play import OpponentPool


def evaluate_model(
    config_path: Path,
    model: Any | None,
    num_seeds: int = 100,
    opponent_pool: OpponentPool | None = None,
    seed_offset: int = 10_000,
    use_expert_agent: bool = False,
) -> dict[str, Any]:
    """Evaluate a MaskablePPO model, EconExpertPolicy, or HeuristicBot baseline."""
    placements: list[int] = []
    board_powers: list[float] = []

    if model is not None or use_expert_agent:
        env = TFTS18Env(config_path=config_path, opponent_pool=opponent_pool, seed=seed_offset)
        expert = EconExpertPolicy(target_econ=50, clutch_hp=30) if use_expert_agent else None
        for i in range(num_seeds):
            obs, info = env.reset(seed=seed_offset + i)
            done = False
            while not done:
                mask = env.action_masks()
                if use_expert_agent and expert is not None:
                    act_id = expert.select_action(env.engine, env.agent_id, mask)
                else:
                    act_id, _ = model.predict(obs, action_masks=mask, deterministic=True)
                obs, _, terminated, truncated, info = env.step(int(act_id))
                done = terminated or truncated
            placements.append(int(info["placement"]))
            board_powers.append(float(info.get("board_power", 0.0)))
    else:
        engine = TFTGameEngine(config_path=config_path, seed=seed_offset)
        p0_bot = HeuristicBot(econ_floor=35)
        for i in range(num_seeds):
            engine.reset(seed=seed_offset + i)
            opps = (
                opponent_pool.sample_opponents(agent_id=0)
                if opponent_pool is not None
                else {pid: HeuristicBot(econ_floor=20 + (pid % 3) * 15) for pid in range(1, 8)}
            )
            last_p0_power = 0.0
            while engine.state.phase != Phase.GAME_OVER:
                if engine.state.players[0].alive and not engine.state.players[0].planning_done:
                    p0_bot.act_full_phase(engine, 0)
                for pid, opp in opps.items():
                    if engine.state.phase == Phase.GAME_OVER:
                        break
                    if engine.state.players[pid].alive and not engine.state.players[pid].planning_done:
                        opp.act_full_phase(engine, pid)
                if engine.state.players[0].alive and engine.state.players[0].board:
                    last_p0_power = compute_board_power_score(engine, 0)["total"]
            placements.append(int(engine.state.players[0].placement))
            board_powers.append(float(last_p0_power))

    arr = np.array(placements, dtype=np.int32)
    pwr = np.array(board_powers, dtype=np.float32)
    win_mask = arr == 1
    win_pwr = float(np.mean(pwr[win_mask])) if np.any(win_mask) else 0.0
    dist = {rank: int(np.sum(arr == rank)) for rank in range(1, 9)}
    return {
        "num_seeds": num_seeds,
        "avg_placement": float(np.mean(arr)),
        "top4_rate": float(np.mean(arr <= 4) * 100.0),
        "win_rate": float(np.mean(arr == 1) * 100.0),
        "avg_board_power": float(np.mean(pwr)) if len(pwr) else 0.0,
        "win_board_power": win_pwr,
        "distribution": dist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TFT S18 agent placement metrics.")
    parser.add_argument("--model", type=str, default=None, help="Path to MaskablePPO .zip (omit for HeuristicBot baseline).")
    parser.add_argument("--expert-agent", action="store_true", help="Evaluate EconExpertPolicy itself.")
    parser.add_argument("--seeds", type=int, default=100, help="Number of evaluation seeds.")
    parser.add_argument("--checkpoints", type=str, default=None, help="Optional checkpoint dir to evaluate against Self-Play pool.")
    parser.add_argument("--expert-lobby", action="store_true", help="Evaluate against 7 EconExpertPolicy opponents.")
    args = parser.parse_args()

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    model = None
    if args.model:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.model)

    pool = None
    lobby_label = "7x HeuristicBot"
    if args.expert_lobby:
        pool = OpponentPool(bot_anchor_prob=0.0, expert_anchor_prob=1.0)
        lobby_label = "7x EconExpertPolicy"
    elif args.checkpoints:
        pool = OpponentPool(checkpoint_dir=args.checkpoints, bot_anchor_prob=0.20)
        pool.load_existing_checkpoints()
        lobby_label = f"Self-Play Pool ({args.checkpoints})"

    stats = evaluate_model(
        cfg,
        model=model,
        num_seeds=args.seeds,
        opponent_pool=pool,
        use_expert_agent=args.expert_agent,
    )
    label = "EconExpertPolicy" if args.expert_agent else (args.model or "HeuristicBot(econ_floor=35)")
    print(f"=== Evaluation Report ({label} vs {lobby_label}, {stats['num_seeds']} seeds) ===")
    print(f"Avg Placement (平均名次) : {stats['avg_placement']:.2f}")
    print(f"Top-4 Rate    (吃分率)   : {stats['top4_rate']:.1f}%")
    print(f"Win Rate      (吃雞率)   : {stats['win_rate']:.1f}%")
    print(f"Board Power   (平均戰力) : {stats['avg_board_power']:.1f} / 100 (吃雞場均: {stats['win_board_power']:.1f})")
    print("Placement Dist (1st-8th) :", stats["distribution"])


if __name__ == "__main__":
    main()
