"""Verify deterministic replay recording, forward/backward/round seek, and TUI syntax."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.core import Phase
from tft_s18.core.replay import ReplayController
from record_demo_replay import record_match


def main() -> None:
    py_compile.compile(str(ROOT / "src" / "tft_s18" / "tui" / "replay_viewer.py"), doraise=True)
    py_compile.compile(str(ROOT / "scripts" / "watch_replay.py"), doraise=True)

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    replay_file = ROOT / "replays" / "demo_match.jsonl"
    record_match(seed=42, out_path=replay_file)

    ctrl = ReplayController(config_path=cfg, replay_path=replay_file)
    assert ctrl.total_steps > 50

    # Step forward 20 actions, then seek backward 10, then jump a round
    ctrl.step_forward(20)
    assert ctrl.cursor == 20
    ctrl.step_backward(10)
    assert ctrl.cursor == 10
    ctrl.step_next_round()
    assert ctrl.cursor > 10

    # Fast-forward to end and verify placements match recorded metadata 100%
    ctrl.seek(ctrl.total_steps)
    assert ctrl.engine.state.phase == Phase.GAME_OVER
    replayed_placements = {f"P{p.player_id}": p.placement for p in ctrl.engine.state.players}
    expected_placements = ctrl.header["metadata"]["placements"]
    assert replayed_placements == expected_placements, (
        f"Replay mismatch: {replayed_placements} != {expected_placements}"
    )

    print("Sample log lines:")
    for line in ctrl.recent_log_lines(3):
        print(" ", line)
    print("ALL REPLAY CONTROLLER & VIEWER CHECKS PASSED")


if __name__ == "__main__":
    main()
