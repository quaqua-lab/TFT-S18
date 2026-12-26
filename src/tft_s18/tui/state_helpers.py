"""Pure-Python text formatting helpers for the TFT S18 Textual TUI (Official zh-TW)."""

from __future__ import annotations

from typing import Mapping

from tft_s18.core.economy import EconomyRules
from tft_s18.core.engine import TFTGameEngine
from tft_s18.core.types import PlayerState, UnitDef, UnitInstance
from tft_s18.data_zh import (
    ITEM_SHORT_ZH,
    augment_zh,
    champ_zh,
    item_short_zh,
    item_zh,
    trait_zh,
    wisp_zh,
)


COST_COLOR: dict[int, str] = {
    1: "#94a3b8",  # 1費 灰銀
    2: "#4ade80",  # 2費 翠綠
    3: "#60a5fa",  # 3費 湛藍
    4: "#c084fc",  # 4費 紫晶
    5: "#fbbf24",  # 5費 璀璨金
}


def cost_color(cost: int) -> str:
    return COST_COLOR.get(cost, "#e6edf3")

# Kept exported for backward compatibility with existing tests/imports
ITEM_SHORT: dict[str, str] = ITEM_SHORT_ZH


def item_short_name(item_id: str) -> str:
    return item_short_zh(item_id)


def format_item_list(items: list[str] | tuple[str, ...]) -> str:
    if not items:
        return ""
    return "".join(f"[{item_short_zh(i)}]" for i in items)


def format_item_bag(player: PlayerState) -> str:
    lines: list[str] = []
    if getattr(player, 'magnetic_removers', 0) > 0:
        lines.append(f"[裝備卸除器×{player.magnetic_removers}]")
    if not player.items:
        return "\n".join(lines) if lines else "(無未裝備道具)"
    chunk_size = 4
    for i in range(0, len(player.items), chunk_size):
        chunk = player.items[i : i + chunk_size]
        lines.append(" ".join(f"[{item_zh(x)}]" for x in chunk))
    return "\n".join(lines)


def format_unit_cell(
    unit: UnitInstance | None,
    unit_defs: Mapping[str, UnitDef],
    selected: bool = False,
) -> str:
    if unit is None:
        return "[·]" if selected else "·"
    udef = unit_defs[unit.def_id]
    stars = "★" * unit.star
    name = champ_zh(unit.def_id, udef.name)
    if udef.is_avatar and unit.avatar_origin:
        name = f"拉克絲:{trait_zh(unit.avatar_origin)[:2]}"
    items_str = format_item_list(unit.items)
    marker = "▸" if selected else ""
    if items_str:
        return f"{marker}{stars}{name}\n{items_str}"
    return f"{marker}{stars}{name}\n({udef.cost}g)"


def compute_trait_lines(engine: TFTGameEngine, p: PlayerState) -> list[str]:
    counts = engine.player_trait_counts(p)
    rows: list[tuple[int, int, str]] = []
    for tr, cnt in counts.items():
        tr_label = trait_zh(tr)
        tdef = engine.config["traits"].get(tr)
        if not tdef:
            rows.append((0, cnt, f"○ {tr_label} {cnt}"))
            continue
        bps = tdef["breakpoints"]
        active_bp = 0
        for bp in bps:
            if cnt >= bp:
                active_bp = bp
        icon = "●" if active_bp > 0 else "○"
        bp_str = "/".join(str(b) for b in bps)
        rows.append((1 if active_bp > 0 else 0, cnt, f"{icon} {tr_label} {cnt} ({bp_str})"))

    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [r[2] for r in rows] if rows else ["(尚無場上羈絆)"]


def format_shop_card(engine: TFTGameEngine, p: PlayerState, idx: int) -> tuple[str, bool]:
    if idx == 4 and p.active_wisp_offer is not None:
        w = p.active_wisp_offer
        cat_map = {
            "gold_xp": "經濟/經驗",
            "combat": "戰鬥",
            "champion": "英雄",
            "shop": "商店",
            "item": "道具",
            "risky": "風險",
            "misc": "特殊",
        }
        cat = cat_map.get(w["category"], w["category"])
        w_name = wisp_zh(w["id"], w["name"])
        return f"✦ 神火 [{cat}]\n{w_name}\n{w['cost']}g", True

    cid = p.shop[idx]
    if cid is None:
        return f"[{idx + 1}] (已售空)", False
    udef = engine.unit_defs[cid]
    name = champ_zh(cid, udef.name)
    traits = "/".join(trait_zh(t) for t in udef.traits[:2])
    return f"[{idx + 1}] {name} ({udef.cost}g)\n{traits}", False


def format_lobby_lines(
    engine: TFTGameEngine,
    scout_pid: int,
    human_pid: int = 0,
) -> list[tuple[int, str]]:
    ordered = sorted(
        engine.state.players,
        key=lambda x: (not x.alive, -x.hp, x.player_id),
    )
    out: list[tuple[int, str]] = []
    for rank, p in enumerate(ordered, start=1):
        tag = "YOU" if p.player_id == human_pid else f"P{p.player_id}"
        ptr = "▶" if p.player_id == scout_pid else " "
        status = f"HP:{p.hp:3d} Lv{p.level} {p.gold:2d}g" if p.alive else f"淘汰 (#{p.placement})"
        out.append((p.player_id, f"{ptr}#{rank} {tag:<3} {status}"))
    return out


def _format_unit_stat_line(
    st: dict,
    unit_defs: Mapping[str, UnitDef],
    use_markup: bool = False,
) -> str:
    udef = unit_defs.get(st["def_id"])
    name = champ_zh(st["def_id"], udef.name if udef else st["def_id"])
    cost = udef.cost if udef else 1
    stars = "★" * int(st.get("star", 1))
    dealt = int(round(float(st.get("damage_dealt", 0.0))))
    taken = int(round(float(st.get("damage_taken", 0.0))))
    items_str = format_item_list(st.get("items", []))
    ko = "" if st.get("alive", True) else "†"
    item_part = f" {items_str}" if items_str else ""
    label = f"{stars}{name}{ko}"
    if use_markup:
        col = cost_color(cost)
        label = f"[{col}]{label}[/]"
    return f"  {label}{item_part}\n    出:{dealt:4d} 承:{taken:4d}"


def format_combat_summary(
    engine: TFTGameEngine,
    human_pid: int = 0,
    use_markup: bool = False,
) -> str:
    if not engine.last_combats:
        return "尚未進行玩家對戰"
    for pa_id, pb_id, res in engine.last_combats:
        if pa_id == human_pid or pb_id == human_pid:
            is_a = pa_id == human_pid
            opp_id = pb_id if is_a else pa_id
            won = (res.winner == 0 and is_a) or (res.winner == 1 and not is_a)
            outcome = "勝" if won else ("平" if res.winner == -1 else "敗")
            dmg = res.damage_to_a if is_a else res.damage_to_b
            header = (
                f"上回對戰 P{opp_id}: [{outcome}] 扣血 -{dmg}\n"
                f"耗時 {res.duration_sec:.2f}s ({res.ticks} ticks)"
            )
            stats = getattr(res, "unit_stats", None) or []
            if stats:
                own_team = 0 if is_a else 1
                own_units = sorted(
                    [s for s in stats if s["team"] == own_team],
                    key=lambda s: (-float(s.get("damage_dealt", 0.0)), -float(s.get("damage_taken", 0.0))),
                )
                opp_units = sorted(
                    [s for s in stats if s["team"] != own_team],
                    key=lambda s: (-float(s.get("damage_dealt", 0.0)), -float(s.get("damage_taken", 0.0))),
                )
                lines = [header, "— 我方 (出=造成 / 承=承受) —"]
                for s in own_units:
                    lines.append(_format_unit_stat_line(s, engine.unit_defs, use_markup=use_markup))
                lines.append(f"— 敵方 P{opp_id} —")
                for s in opp_units:
                    lines.append(_format_unit_stat_line(s, engine.unit_defs, use_markup=use_markup))
                return "\n".join(lines)

            top_dps = sorted(res.dps_by_unit.items(), key=lambda kv: -kv[1])[:3]
            dps_lines = " | ".join(f"#{uid}:{int(val)}" for uid, val in top_dps)
            return f"{header}\nTop DPS: {dps_lines or '-'}"
    return "上回為 PVE 野怪回合（已領取戰利品）"


def format_header_bar(engine: TFTGameEngine, human_pid: int, scout_pid: int) -> str:
    p = engine.state.players[human_pid]
    interest = EconomyRules.interest(p.gold)
    req_xp = engine.economy.xp_to_level.get(p.level, 0)
    streak_txt = f"W{p.streak}" if p.streak > 0 else (f"L{-p.streak}" if p.streak < 0 else "-")
    scout_txt = "自己盤面" if scout_pid == human_pid else f"偵察中: P{scout_pid}"
    slots_used = engine.player_slots_used(p)
    phase_zh = {
        "carousel": "聯合徵召",
        "augment": "增幅裝置",
        "planning": "備戰階段",
        "combat": "戰鬥階段",
        "game_over": "對戰結束",
    }.get(engine.state.phase.value, engine.state.phase.value.upper())
    return (
        f"Stage {engine.state.stage}-{engine.state.round_in_stage} "
        f"[{phase_zh}]  |  "
        f"HP {p.hp}  |  💰 {p.gold}g (+{interest}息)  |  "
        f"連勝/敗 {streak_txt}  |  Lv.{p.level} ({p.xp}/{req_xp} XP)  |  "
        f"人口 {slots_used}/{p.level}  |  {scout_txt}"
    )


def format_augment_lines(aug_ids: list[str]) -> str:
    if not aug_ids:
        return "(尚未選擇)"
    return "\n".join(f"◆ {augment_zh(a)}" for a in aug_ids)
