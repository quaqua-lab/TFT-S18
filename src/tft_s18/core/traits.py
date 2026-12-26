"""Shared S18 trait counting, Emblem, Avatar (Lux), Apex Predator (Elder Dragon), and Blossom rules."""

from __future__ import annotations

from typing import Any, Mapping

from .types import UnitDef, UnitInstance


def board_slots_used(
    board: Mapping[tuple[int, int], UnitInstance],
    unit_defs: Mapping[str, UnitDef],
) -> int:
    """Count team slots occupied on board (Elder Dragon occupies 2 slots)."""
    return sum(unit_defs[u.def_id].team_slots for u in board.values())


def compute_trait_counts(
    board: Mapping[tuple[int, int], UnitInstance],
    unit_defs: Mapping[str, UnitDef],
    item_defs: Mapping[str, dict[str, Any]],
) -> dict[str, int]:
    """
    Compute S18 board trait counts with official exceptions:
      - Duplicate copies of the same champion count once.
      - Elder Dragon's Apex Predator adds +1 extra Riftbeast (total +2).
      - Lux's Avatar trait counts her chosen Origin twice (+2).
      - Emblems grant their trait to the holding unit.
    """
    counts: dict[str, int] = {}
    seen_champs: set[str] = set()

    for u in board.values():
        udef = unit_defs[u.def_id]
        if u.def_id not in seen_champs:
            seen_champs.add(u.def_id)
            for tr in udef.traits:
                counts[tr] = counts.get(tr, 0) + 1
            for tr, extra in udef.extra_trait_counts.items():
                counts[tr] = counts.get(tr, 0) + extra
            if udef.is_avatar and u.avatar_origin:
                counts[u.avatar_origin] = counts.get(u.avatar_origin, 0) + 2

        # Emblems apply per holding unit, but never double-count a trait the unit already has
        unit_traits = set(udef.traits)
        if udef.is_avatar and u.avatar_origin:
            unit_traits.add(u.avatar_origin)
        for iid in u.items:
            granted = item_defs.get(iid, {}).get("grants_trait")
            if granted and granted not in unit_traits:
                counts[granted] = counts.get(granted, 0) + 1
                unit_traits.add(granted)

    return counts


def active_blossom_tier(trait_counts: Mapping[str, int]) -> int:
    """Return active Blossom breakpoint (0, 3, 5, 7, 9, or 11)."""
    cnt = trait_counts.get("Blossom", 0)
    tier = 0
    for bp in (3, 5, 7, 9, 11):
        if cnt >= bp:
            tier = bp
    return tier


def max_wisps_per_round(trait_counts: Mapping[str, int]) -> int:
    """S18 Blossom (9) allows purchasing 2 Wisps per round instead of 1."""
    return 2 if active_blossom_tier(trait_counts) >= 9 else 1
