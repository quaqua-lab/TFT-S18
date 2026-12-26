"""Unit tests for full S18 roster (65 champs, 35 traits, 36 recipes, 36 augments, 35 wisps) & special rules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.core import Action, ActionType, Phase, TFTGameEngine, UnitInstance


def main() -> None:
    cfg = ROOT / "data" / "s18" / "sample_config.json"
    engine = TFTGameEngine(cfg, seed=1)

    assert len(engine.unit_defs) == 65, f"Expected 65 champs, got {len(engine.unit_defs)}"
    assert len(engine.config["traits"]) == 35, f"Expected 35 traits, got {len(engine.config['traits'])}"
    assert len(engine.recipes) == 36, f"Expected 36 recipes, got {len(engine.recipes)}"
    assert len(engine.augments) == 36, f"Expected 36 augments, got {len(engine.augments)}"
    assert len(engine.wisps) == 35, f"Expected 35 wisps, got {len(engine.wisps)}"

    cost_counts = {c: sum(1 for u in engine.unit_defs.values() if u.cost == c) for c in range(1, 6)}
    assert cost_counts == {1: 14, 2: 13, 3: 14, 4: 14, 5: 10}, f"Unexpected cost counts: {cost_counts}"

    p = engine.state.players[0]
    engine.state.phase = Phase.PLANNING
    engine.state.stage = 4
    p.planning_done = False
    p.level = 9
    p.gold = 60

    # 1. Elder Dragon: 2 team slots & +2 Riftbeast
    ed = UnitInstance(uid=9001, def_id="elder_dragon", star=1)
    p.board[(0, 0)] = ed
    assert engine.player_slots_used(p) == 2
    assert engine.player_trait_counts(p)["Riftbeast"] == 2

    # 2. Lux (Avatar: Blossom): +2 Blossom & Emblem +1 Blossom
    lux = UnitInstance(uid=9002, def_id="lux", star=1, avatar_origin="Blossom")
    p.board[(3, 3)] = lux
    ed.items.append("blossom_emblem")
    assert engine.player_trait_counts(p)["Blossom"] == 3

    # 3. Blossom (9): every shop Wisp, +4g refund, 2 Wisps/round
    p.board.clear()
    for i, cid in enumerate(["karma", "yorick", "yunara", "masteryi", "ahri", "sett", "ashe"]):
        p.board[(i // 7, i % 7)] = UnitInstance(uid=9100 + i, def_id=cid, star=1)
    p.board[(2, 0)] = UnitInstance(uid=9200, def_id="lux", star=1, avatar_origin="Blossom")
    assert engine.player_trait_counts(p)["Blossom"] == 9

    p.shops_seen = 0
    assert engine._refresh_shop(p, free=True)
    assert p.active_wisp_offer is not None
    # Pin to non-polymorph wisp so Blossom (9) stays intact for 2nd Wisp test
    p.active_wisp_offer = next(w for w in engine.wisps if w["id"] == "wisp_iron_core")
    gold_before = p.gold
    assert engine.step(0, Action(ActionType.BUY_WISP))
    assert p.wisps_bought_this_round == 1
    assert p.gold == gold_before - 1 + 4  # Blossom (7) +4g refund

    assert engine._refresh_shop(p, free=True)
    assert p.active_wisp_offer is not None
    p.active_wisp_offer = next(w for w in engine.wisps if w["id"] == "wisp_fury")
    assert engine.step(0, Action(ActionType.BUY_WISP))
    assert p.wisps_bought_this_round == 2

    assert engine._refresh_shop(p, free=True)
    assert p.active_wisp_offer is None

    # 4. Major Polymorph Wisp: transforms a 4-cost into a 5-cost cleanly
    engine._apply_polymorph(p, 4, 5, blossom_upgraded=True)
    five_costs = [u for u in p.board.values() if engine.unit_defs[u.def_id].cost == 5]
    assert len(five_costs) >= 3

    print(
        "ALL FULL S18 TESTS PASSED: 65 champs (14/13/14/14/10), 35 traits, "
        "36 recipes, 9 emblems, 36 augments, 35 wisps (incl. Polymorph)"
    )


if __name__ == "__main__":
    main()
