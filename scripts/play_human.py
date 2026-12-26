"""Launch the Textual TUI to play TFT S18 against 7 heuristic bots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Play TFT S18 in pure-text Textual TUI.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the match.")
    args = parser.parse_args()

    try:
        from tft_s18.tui.app import TFTTextualApp
    except ImportError as exc:
        print("Textual is required to run the TUI. Install it locally with:")
        print("    pip install textual")
        raise SystemExit(1) from exc

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    app = TFTTextualApp(config_path=cfg, seed=args.seed)
    app.run()


if __name__ == "__main__":
    main()
