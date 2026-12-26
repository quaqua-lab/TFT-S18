"""Record a full 8-player TFT S18 match (diverse archetypes or optional MaskablePPO P0) to JSONL replay."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tft_s18.core import ActionType, Phase, TFTGameEngine
from tft_s18.core.replay import save_replay
from tft_s18.rl.action_space import ActionCodec
from tft_s18.rl.bots import EconExpertPolicy
from tft_s18.rl.obs_encoder import ObservationEncoder
from tft_s18.tui.state_helpers import (
    compute_trait_lines,
    format_combat_summary,
    format_item_bag,
    format_item_list,
)

VERTICAL_TRAITS = [
    "Blossom",
    "Elderwood",
    "Riftbeast",
    "Inferno",
    "Blackthorn",
    "Coven",
    "Sprykin",
]

DUAL_PAIRS = [
    ("Blossom", "Spellweaver"),
    ("Elderwood", "Executioner"),
    ("Coven", "Invoker"),
    ("Inferno", "Rapidfire"),
    ("Fae", "Hunter"),
    ("Blackthorn", "Brawler"),
    ("Lunar", "Rapidfire"),
    ("Primal", "Adaptor"),
]


def build_diverse_bots(seed: int) -> dict[int, EconExpertPolicy]:
    rng = random.Random(seed + 1337)
    v_choices = rng.sample(VERTICAL_TRAITS, k=2)
    d_choices = rng.sample(DUAL_PAIRS, k=2)
    configs: list[tuple[str, tuple[str, ...]]] = [
        ("fast8", ()),
        ("reroll_1cost", ()),
        ("reroll_2cost", ()),
        ("reroll_3cost", ()),
        ("vertical", (v_choices[0],)),
        ("vertical", (v_choices[1],)),
        ("dual_trait", d_choices[0]),
        ("dual_trait", d_choices[1]),
    ]
    return {
        pid: EconExpertPolicy(strategy=strat, focus_traits=traits)
        for pid, (strat, traits) in enumerate(configs)
    }


def record_match(seed: int, out_path: Path, model_path: str | None = None) -> Path:
    cfg = ROOT / "data" / "s18" / "sample_config.json"
    engine = TFTGameEngine(cfg, seed=seed, record_replay=True)
    bots = build_diverse_bots(seed)

    ppo_model = None
    encoder = ObservationEncoder(engine)
    if model_path:
        from sb3_contrib import MaskablePPO
        ppo_model = MaskablePPO.load(model_path)

    while engine.state.phase != Phase.GAME_OVER:
        for pid in range(8):
            if engine.state.phase == Phase.GAME_OVER:
                break
            p = engine.state.players[pid]
            if not p.alive or p.planning_done:
                continue
            if pid == 0 and ppo_model is not None:
                actions_this_turn = 0
                aug_rerolls_used = 0
                while engine.state.phase != Phase.GAME_OVER and p.alive and not p.planning_done:
                    obs = encoder.encode(engine, 0)
                    mask = ActionCodec.action_masks(
                        engine,
                        0,
                        allow_aug_reroll=(aug_rerolls_used < 1),
                        force_end_planning=(actions_this_turn >= 25),
                    )
                    act_id, _ = ppo_model.predict(obs, action_masks=mask, deterministic=True)
                    action = ActionCodec.decode(engine, 0, int(act_id))
                    if action.kind == ActionType.REROLL_AUGMENT:
                        aug_rerolls_used += 1
                    engine.step(0, action)
                    actions_this_turn += 1
            else:
                bots[pid].act_full_phase(engine, pid)

    placements = {f"P{p.player_id}": p.placement for p in engine.state.players}
    archetypes = {
        f"P{pid}": (f"PPO({Path(model_path).name})" if (pid == 0 and model_path) else bots[pid].strategy_label())
        for pid in range(8)
    }
    saved = save_replay(
        out_path=out_path,
        seed=seed,
        config_name="sample_config.json",
        replay_log=engine.replay_log,
        metadata={
            "model_p0": model_path or bots[0].strategy_label(),
            "placements": placements,
            "archetypes": archetypes,
        },
    )
    print(f"Saved replay ({len(engine.replay_log)} steps) -> {saved}")
    print("\n=== 名次與策略分布 ===")
    for p in sorted(engine.state.players, key=lambda x: x.placement):
        print(f"  #{p.placement} P{p.player_id} | {archetypes[f'P{p.player_id}']} | Lv.{p.level} HP:{p.hp}")

    winner = min(engine.state.players, key=lambda x: x.placement)
    print(f"\n=== 冠軍 P{winner.player_id} ({archetypes[f'P{winner.player_id}']}) 最終陣容與裝備 ===")
    active_traits = [t for t in compute_trait_lines(engine, winner) if t.startswith("●")]
    print("  特性:", " | ".join(active_traits) or "(無)")
    for (r, c), unit in sorted(winner.board.items()):
        udef = engine.unit_defs[unit.def_id]
        stars = "★" * unit.star
        items_txt = format_item_list(unit.items) or "(無)"
        print(f"  ({r},{c}) {stars}{udef.name} ({udef.cost}g) {items_txt}")
    print(f"  未裝備道具欄: {format_item_bag(winner).replace(chr(10), ' ')}")

    print("\n=== P0 最後戰鬥統計 ===")
    print(format_combat_summary(engine, 0))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a TFT S18 replay JSONL file.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(ROOT / "replays" / "demo_match.jsonl"))
    parser.add_argument("--model", type=str, default=None, help="Optional MaskablePPO .zip for P0")
    args = parser.parse_args()
    record_match(seed=args.seed, out_path=Path(args.out), model_path=args.model)


if __name__ == "__main__":
    main()
