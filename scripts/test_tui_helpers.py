"""Smoke-test TUI formatting helpers and syntax-check Textual app without needing a TTY."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.core import Action, ActionType, TFTGameEngine
from tft_s18.rl.bots import HeuristicBot
from tft_s18.tui.state_helpers import (
    compute_trait_lines,
    format_combat_summary,
    format_header_bar,
    format_lobby_lines,
    format_shop_card,
    format_unit_cell,
)


def main() -> None:
    # Syntax-verify app.py and play_human.py
    py_compile.compile(str(ROOT / "src" / "tft_s18" / "tui" / "app.py"), doraise=True)
    py_compile.compile(str(ROOT / "scripts" / "play_human.py"), doraise=True)

    cfg = ROOT / "data" / "s18" / "sample_config.json"
    engine = TFTGameEngine(cfg, seed=7)
    bots = {pid: HeuristicBot() for pid in range(1, 8)}

    # Complete initial carousel for all players
    engine.step(0, Action(ActionType.PICK_CAROUSEL, 0))
    for pid, bot in bots.items():
        bot.act_full_phase(engine, pid)

    p0 = engine.state.players[0]
    header = format_header_bar(engine, 0, 0)
    traits = compute_trait_lines(engine, p0)
    shop_cards = [format_shop_card(engine, p0, i) for i in range(5)]
    lobby = format_lobby_lines(engine, 0, 0)
    combat_txt = format_combat_summary(engine, 0)
    cell_txt = format_unit_cell(p0.bench[0], engine.unit_defs, selected=True)

    assert "Stage 1-1" in header
    assert len(shop_cards) == 5
    assert len(lobby) == 8
    assert isinstance(traits, list) and len(traits) >= 1
    assert isinstance(combat_txt, str) and len(cell_txt) > 0

    print("Header :", header)
    print("Sample bench cell:", cell_txt.replace("\n", " / "))
    print("Sample shop[0]   :", shop_cards[0][0].replace("\n", " | "))
    print("ALL TUI HELPER & SYNTAX CHECKS PASSED")


if __name__ == "__main__":
    main()
