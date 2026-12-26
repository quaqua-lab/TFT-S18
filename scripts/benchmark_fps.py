"""Benchmark full 8-player TFT S18 games with 0.25s coarse-grained tick combat."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.core import Action, ActionType, Phase, TFTGameEngine


def simple_bot_turn(engine: TFTGameEngine, pid: int) -> int:
    """Greedy baseline bot: buys units, equips items, buys cheap wisps, and levels."""
    actions = 0
    state = engine.state
    p = state.players[pid]

    if state.phase == Phase.CAROUSEL:
        if engine.step(pid, Action(ActionType.PICK_CAROUSEL, 0)):
            actions += 1
        return actions

    if state.phase == Phase.AUGMENT:
        if engine.step(pid, Action(ActionType.PICK_AUGMENT, 0)):
            actions += 1
        return actions

    if state.phase == Phase.PLANNING:
        if p.active_wisp_offer and p.gold >= p.active_wisp_offer["cost"]:
            if engine.step(pid, Action(ActionType.BUY_WISP)):
                actions += 1

        for idx in range(5):
            if engine.step(pid, Action(ActionType.BUY_SHOP, idx)):
                actions += 1

        while p.gold >= 34 and p.level < 9:
            if engine.step(pid, Action(ActionType.BUY_XP)):
                actions += 1
            else:
                break

        if p.items and p.board:
            r, c = next(iter(p.board.keys()))
            if engine.step(pid, Action(ActionType.EQUIP_ITEM, 0, 9 + r * 7 + c)):
                actions += 1

        if engine.step(pid, Action(ActionType.END_PLANNING)):
            actions += 1
    return actions


def run_benchmark(num_games: int = 30) -> None:
    cfg = ROOT / "data" / "s18" / "sample_config.json"
    engine = TFTGameEngine(cfg, seed=0)
    expected_pool_total = sum(
        engine.pool.pool_sizes[cost] for cost in engine.pool.champ_costs.values()
    )

    total_actions = 0
    total_rounds = 0
    t0 = time.perf_counter()

    for game_idx in range(num_games):
        engine.reset(seed=game_idx)
        while engine.state.phase != Phase.GAME_OVER:
            for pid in range(8):
                if engine.state.phase == Phase.GAME_OVER:
                    break
                if engine.state.players[pid].alive and not engine.state.players[pid].planning_done:
                    total_actions += simple_bot_turn(engine, pid)
        total_rounds += engine.state.turn_count

        held = 0
        for p in engine.state.players:
            for u in p.board.values():
                held += 3 ** (u.star - 1)
            for u in p.bench:
                if u is not None:
                    held += 3 ** (u.star - 1)
            held += sum(1 for cid in p.shop if cid is not None)
        held += len(engine.state.carousel_pool)
        assert engine.pool.total_remaining() + held == expected_pool_total, (
            f"Pool leak detected: {engine.pool.total_remaining()} + {held} != {expected_pool_total}"
        )

    elapsed = time.perf_counter() - t0
    ms_per_game = (elapsed / num_games) * 1000.0
    print(f"Completed {num_games} full 8-player games in {elapsed:.3f}s")
    print(f"Average time per 8-player game : {ms_per_game:.2f} ms ({num_games / elapsed:.1f} games/sec)")
    print(f"Average planning rounds / game : {total_rounds / num_games:.1f}")
    print(f"Throughput                     : {total_actions / elapsed:,.0f} actions/sec")
    print("Shared-pool conservation check : PASSED")


if __name__ == "__main__":
    run_benchmark(num_games=30)
