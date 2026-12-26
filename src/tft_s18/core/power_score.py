"""Anti-reward-hacking Board Power & Combat Efficiency scoring system (0-100) for TFT S18."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .economy import EconomyRules

if TYPE_CHECKING:
    from .engine import TFTGameEngine

_AD_ITEMS = frozenset({
    "deathblade", "infinity_edge", "giant_slayer", "last_whisper",
    "runaans_hurricane", "bloodthirster", "steraks_gage", "edge_of_night",
    "red_buff", "guinsoo", "quicksilver", "titans_resolve",
})
_AP_ITEMS = frozenset({
    "rabadons_deathcap", "jeweled_gauntlet", "archangels_staff", "blue_buff",
    "spear_of_shojin", "nashors_tooth", "morellonomicon", "statikk_shiv",
    "adaptive_helm", "hextech_gunblade", "ionic_spark", "crownguard",
})
_TANK_ITEMS = frozenset({
    "warmog", "gargoyle", "bramble_vest", "dragons_claw", "sunfire_cape",
    "redemption", "protectors_vow", "steadfast_heart", "evenshroud",
    "crownguard", "ionic_spark", "adaptive_helm",
})


def compute_board_power_score(
    engine: TFTGameEngine,
    player_id: int,
) -> dict[str, float]:
    """
    Compute a 0..100 absolute Board Power Score across 4 anti-hacking dimensions:
      1. roster (0..35): star * cost^1.35 + high-cost 2★/3★ cap + frontline/backline positioning
      2. combat_eff (0..25): win surviving ratio * speed factor + main carry effective DPS
      3. items (0..20): completed item utilization + AD/AP/Tank role fit - bench-stuck penalty
      4. synergy_econ (0..20): active trait breakpoint tiers + stage-appropriate econ conversion
    """
    p = engine.state.players[player_id]
    stage = engine.state.stage
    unit_defs = engine.unit_defs
    item_defs = engine.item_defs

    # ------------------------------------------------------------------
    # 1. Roster & High-Cost Cap Quality (0..35)
    # ------------------------------------------------------------------
    raw_roster = 0.0
    pos_correct = 0
    board_units = list(p.board.items())
    for (r, _c), u in board_units:
        udef = unit_defs[u.def_id]
        star_w = 1.0 if u.star == 1 else (2.35 if u.star == 2 else 4.8)
        cost_w = float(udef.cost) ** 1.35
        unit_val = star_w * cost_w
        # Extra late-game cap credit for 2★/3★ 4-cost and 5-cost carries/tanks
        if udef.cost >= 4 and u.star >= 2:
            unit_val *= 1.18
        if udef.team_slots >= 2 or udef.is_avatar:
            unit_val *= 1.12
        raw_roster += unit_val

        # Frontline (range <= 1) on rows 0..1, ranged (range >= 3) on rows 2..3
        if (udef.attack_range <= 1 and r <= 1) or (udef.attack_range >= 3 and r >= 2) or (udef.attack_range == 2):
            pos_correct += 1

    # Calibrated so a capped Lv.8-9 board (multiple 2★ 4/5-costs) reaches ~32-35 pts
    roster_norm = min(1.0, raw_roster / 115.0)
    pos_ratio = (pos_correct / len(board_units)) if board_units else 0.0
    roster_score = 31.0 * roster_norm + 4.0 * pos_ratio

    # ------------------------------------------------------------------
    # 2. Combat Efficiency & Suppression (0..25) — anti-stall design
    # ------------------------------------------------------------------
    combat_score = 10.0  # Neutral baseline before first PvP combat
    for pa_id, pb_id, res in reversed(engine.last_combats):
        if player_id != pa_id and player_id != pb_id:
            continue
        is_a = player_id == pa_id
        team_idx = 0 if is_a else 1
        won = (res.winner == 0) if is_a else (res.winner == 1)
        surv = res.surviving_a if is_a else res.surviving_b
        team_stats = [s for s in res.unit_stats if s.get("team") == team_idx]
        team_n = max(1, len(team_stats))
        surv_ratio = min(1.0, surv / team_n)
        dur = max(1.0, float(res.duration_sec))
        # Faster decisive wins score higher (prevents overtime stall farming)
        speed_factor = max(0.25, min(1.0, 1.0 - (dur / 32.0)))
        max_carry_dps = max(
            (float(s.get("damage_dealt", 0.0)) / dur for s in team_stats),
            default=0.0,
        )
        dps_norm = min(1.0, max_carry_dps / 380.0)
        if won:
            combat_score = 9.0 + 10.0 * (0.65 * surv_ratio + 0.35 * speed_factor) + 6.0 * dps_norm
        else:
            combat_score = 3.0 + 6.0 * dps_norm + 2.0 * (1.0 - min(1.0, dur / 30.0))
        break
    combat_score = max(0.0, min(25.0, combat_score))

    # ------------------------------------------------------------------
    # 3. Item Fit & Utilization (0..20)
    # ------------------------------------------------------------------
    completed_equipped = 0
    fit_hits = 0.0
    fit_total = 0.0
    for _pos, u in board_units:
        udef = unit_defs[u.def_id]
        is_tank = udef.skill_type in ("shield", "stun_damage")
        is_phys = udef.skill_damage_type == "physical"
        for iid in u.items:
            idef = item_defs.get(iid, {})
            itype = idef.get("type")
            if itype in ("completed", "emblem"):
                completed_equipped += 1
            if itype == "completed":
                fit_total += 1.0
                if iid == "thieves_gloves":
                    fit_hits += 1.0
                elif is_tank and iid in _TANK_ITEMS:
                    fit_hits += 1.0
                elif (not is_tank) and is_phys and iid in _AD_ITEMS:
                    fit_hits += 1.0
                elif (not is_tank) and (not is_phys) and iid in _AP_ITEMS:
                    fit_hits += 1.0
                else:
                    fit_hits += 0.35  # Neutral / hybrid item

    bench_stuck_completed = sum(
        1 for iid in p.items if item_defs.get(iid, {}).get("type") == "completed"
    )
    equip_util = min(1.0, completed_equipped / 7.0)
    fit_ratio = (fit_hits / fit_total) if fit_total > 0 else 0.5
    stuck_penalty = (2.5 * bench_stuck_completed) if stage >= 4 else (0.8 * bench_stuck_completed)
    item_score = max(0.0, min(20.0, 12.0 * equip_util + 8.0 * fit_ratio - stuck_penalty))

    # ------------------------------------------------------------------
    # 4. Synergy Depth & Econ-to-Board Conversion (0..20)
    # ------------------------------------------------------------------
    t_counts = engine.player_trait_counts(p)
    trait_pts = 0.0
    for tr, cnt in t_counts.items():
        tdef = engine.config["traits"].get(tr)
        if not tdef:
            continue
        tier_idx = -1
        for i, bp in enumerate(tdef["breakpoints"]):
            if cnt >= bp:
                tier_idx = i
        if tier_idx >= 0:
            # Higher trait tiers (gold/prismatic verticals) earn escalating credit
            trait_pts += 1.5 + 1.4 * tier_idx
    synergy_part = 13.0 * min(1.0, trait_pts / 14.0)

    if stage <= 3:
        econ_part = 7.0 * (EconomyRules.interest(p.gold) / 5.0)
    else:
        # Late game rewards converting gold into Lv.8/9 + high-cost board rather than dying rich
        lvl_part = min(1.0, max(0.0, (p.level - 5) / 4.0))
        high_cost_on_board = sum(
            1 for _pos, u in board_units if unit_defs[u.def_id].cost >= 4
        )
        hc_part = min(1.0, high_cost_on_board / 4.0)
        econ_part = 7.0 * (0.55 * lvl_part + 0.45 * hc_part)
    synergy_econ_score = max(0.0, min(20.0, synergy_part + econ_part))

    total = round(min(100.0, roster_score + combat_score + item_score + synergy_econ_score), 2)
    return {
        "total": total,
        "roster": round(roster_score, 2),
        "combat_eff": round(combat_score, 2),
        "items": round(item_score, 2),
        "synergy_econ": round(synergy_econ_score, 2),
    }


def rank_gated_power_bonus(
    placement: int,
    power_score: float,
    max_bonus: float = 1.25,
) -> float:
    """
    Rank-gated terminal bonus capped at <=25% of the 1st-vs-2nd placement gap (5.0):
      - 1st place: 100% of max_bonus * (power_score / 100)
      - 2nd-4th  :  40% of max_bonus * (power_score / 100)
      - 5th-8th  :   0% (never distract from avoiding bottom-4)
    """
    norm = max(0.0, min(1.0, float(power_score) / 100.0))
    if placement == 1:
        return max_bonus * norm
    if 2 <= placement <= 4:
        return 0.4 * max_bonus * norm
    return 0.0
