"""Launch the Textual Replay Viewer on a recorded JSONL match file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a TFT S18 JSONL replay in Textual TUI.")
    parser.add_argument(
        "replay_file",
        nargs="?",
        default=str(ROOT / "replays" / "demo_match.jsonl"),
        help="Path to the .jsonl replay file.",
    )
    args = parser.parse_args()

    try:
        from tft_s18.tui.replay_viewer import TFTReplayApp
    except ImportError as exc:
        print("Textual is required to run the Replay Viewer. Install it locally with:")
        print("    pip install textual")
        raise SystemExit(1) from exc

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    app = TFTReplayApp(config_path=cfg, replay_path=args.replay_file)
    app.run()


if __name__ == "__main__":
    main()
