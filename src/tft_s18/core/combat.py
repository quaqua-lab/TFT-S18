"""Headless coarse-grained tick combat simulator (default 0.25s/tick) with S18 trait rules."""

from __future__ import annotations

import random
from typing import Any, Mapping, Protocol

from .economy import EconomyRules
from .traits import compute_trait_counts
from .types import CombatResult, CombatUnit, UnitDef, UnitInstance

STAR_HP_MULT = {1: 1.0, 2: 1.8, 3: 3.24}
STAR_AD_MULT = {1: 1.0, 2: 1.5, 3: 2.25}
STAR_SKILL_MULT = {1: 1.0, 2: 1.5, 3: 2.6}

EVEN_ROW_DIRS = ((-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0))
ODD_ROW_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1))


def hex_distance(r1: int, c1: int, r2: int, c2: int) -> int:
    x1 = c1 - (r1 - (r1 & 1)) // 2
    z1 = r1
    y1 = -x1 - z1
    x2 = c2 - (r2 - (r2 & 1)) // 2
    z2 = r2
    y2 = -x2 - z2
    return max(abs(x1 - x2), abs(y1 - y2), abs(z1 - z2))


class CombatResolver(Protocol):
    def resolve(
        self,
        board_a: Mapping[tuple[int, int], UnitInstance],
        board_b: Mapping[tuple[int, int], UnitInstance],
        buffs_a: Mapping[str, float],
        buffs_b: Mapping[str, float],
        stage: int,
        rng: random.Random,
    ) -> CombatResult: ...


class TickCombatResolver:
    def __init__(
        self,
        unit_defs: Mapping[str, UnitDef],
        trait_defs: Mapping[str, dict[str, Any]],
        item_defs: Mapping[str, dict[str, Any]],
        tick_dt: float = 0.25,
        max_time: float = 30.0,
        overtime_start: float = 20.0,
    ) -> None:
        self.unit_defs = unit_defs
        self.trait_defs = trait_defs
        self.item_defs = item_defs
        self.tick_dt = tick_dt
        self.max_time = max_time
        self.overtime_start = overtime_start

    def _compute_trait_bonuses(
        self, board: Mapping[tuple[int, int], UnitInstance]
    ) -> dict[str, dict[str, float]]:
        counts = compute_trait_counts(board, self.unit_defs, self.item_defs)
        active: dict[str, dict[str, float]] = {}
        for tr, cnt in counts.items():
            tdef = self.trait_defs.get(tr)
            if not tdef:
                continue
            tier_idx = -1
            for i, bp in enumerate(tdef["breakpoints"]):
                if cnt >= bp:
                    tier_idx = i
            if tier_idx >= 0:
                active[tr] = {
                    stat: float(vals[tier_idx]) for stat, vals in tdef["bonus"].items()
                }
        return active

    def _spawn_team(
        self,
        board: Mapping[tuple[int, int], UnitInstance],
        team: int,
        buffs: Mapping[str, float],
    ) -> list[CombatUnit]:
        trait_bonuses = self._compute_trait_bonuses(board)
        units: list[CombatUnit] = []

        for (r, c), inst in board.items():
            udef = self.unit_defs[inst.def_id]
            grid_r, grid_c = (r + 4, c) if team == 0 else (3 - r, 6 - c)

            max_hp = udef.hp * STAR_HP_MULT[inst.star] + buffs.get("hp", 0.0)
            ad = udef.ad * STAR_AD_MULT[inst.star] + buffs.get("ad", 0.0)
            ap = udef.ap + buffs.get("ap", 0.0)
            armor = udef.armor
            mr = udef.mr
            atk_spd = udef.attack_speed * (1.0 + buffs.get("as_pct", 0.0))
            start_mana = udef.start_mana
            mana_per_sec = 0.0
            crit_chance = 0.25

            unit_traits = set(udef.traits)
            if udef.is_avatar and inst.avatar_origin:
                unit_traits.add(inst.avatar_origin)
            for iid in inst.items:
                granted = self.item_defs.get(iid, {}).get("grants_trait")
                if granted:
                    unit_traits.add(granted)

            for tr in unit_traits:
                tb = trait_bonuses.get(tr)
                if not tb:
                    continue
                max_hp += tb.get("hp", 0.0)
                ad += tb.get("ad", 0.0)
                ap += tb.get("ap", 0.0)
                armor += tb.get("armor", 0.0)
                mr += tb.get("mr", 0.0)
                atk_spd *= 1.0 + tb.get("as_pct", 0.0)
                mana_per_sec += tb.get("mana_per_sec", 0.0)
                crit_chance += tb.get("crit_chance", 0.0)

            for item_id in inst.items:
                idef = self.item_defs.get(item_id, {})
                max_hp += float(idef.get("hp", 0.0))
                ad += float(idef.get("ad", 0.0))
                ap += float(idef.get("ap", 0.0))
                armor += float(idef.get("armor", 0.0))
                mr += float(idef.get("mr", 0.0))
                atk_spd *= 1.0 + float(idef.get("as", 0.0))
                start_mana += float(idef.get("start_mana", 0.0))
                crit_chance += float(idef.get("crit_chance", 0.0))

            units.append(
                CombatUnit(
                    uid=inst.uid,
                    def_id=inst.def_id,
                    team=team,
                    star=inst.star,
                    row=grid_r,
                    col=grid_c,
                    max_hp=max_hp,
                    hp=max_hp,
                    shield=0.0,
                    ad=ad,
                    ap=ap,
                    armor=armor,
                    mr=mr,
                    attack_speed=min(5.0, atk_spd),
                    attack_range=udef.attack_range,
                    max_mana=udef.max_mana,
                    mana=min(udef.max_mana, start_mana),
                    mana_per_sec=mana_per_sec,
                    crit_chance=min(1.0, crit_chance),
                    skill_type=udef.skill_type,
                    skill_power=udef.skill_power * STAR_SKILL_MULT[inst.star],
                    skill_radius=udef.skill_radius,
                    skill_damage_type=udef.skill_damage_type,
                    base_ad=udef.ad * STAR_AD_MULT[inst.star],
                    can_skill_crit=(
                        "jeweled_gauntlet" in inst.items
                        or "infinity_edge" in inst.items
                        or ("Executioner" in unit_traits and "Executioner" in trait_bonuses)
                    ),
                    items=tuple(inst.items),
                )
            )
        return units

    @staticmethod
    def _apply_damage(
        attacker: CombatUnit,
        defender: CombatUnit,
        raw_dmg: float,
        is_magic: bool,
        overtime_mult: float,
    ) -> None:
        resist = defender.mr if is_magic else defender.armor
        mitigation = 100.0 / (100.0 + max(0.0, resist))
        final_dmg = raw_dmg * mitigation * overtime_mult
        attacker.damage_dealt += final_dmg
        defender.damage_taken += final_dmg

        if defender.shield > 0.0:
            absorbed = min(defender.shield, final_dmg)
            defender.shield -= absorbed
            final_dmg -= absorbed

        if final_dmg > 0.0:
            defender.hp -= final_dmg
            defender.mana = min(defender.max_mana, defender.mana + min(15.0, final_dmg * 0.03))
            if defender.hp <= 0.0:
                defender.hp = 0.0
                defender.alive = False

    def _cast_skill(
        self,
        caster: CombatUnit,
        target: CombatUnit,
        all_units: list[CombatUnit],
        overtime_mult: float,
        occupied: set[tuple[int, int]] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        is_magic = caster.skill_damage_type != "physical"
        if is_magic:
            power = caster.skill_power * (caster.ap / 100.0)
        else:
            power = caster.skill_power * (caster.ad / max(1.0, caster.base_ad))
        if (
            caster.skill_type != "shield"
            and rng is not None
            and caster.can_skill_crit
            and rng.random() < caster.crit_chance
        ):
            power *= 1.4

        if caster.skill_type == "shield":
            caster.shield += power
            if caster.skill_radius > 0:
                ally_shield = power * 0.65
                for u in all_units:
                    if u is not caster and u.alive and u.team == caster.team:
                        if hex_distance(caster.row, caster.col, u.row, u.col) <= caster.skill_radius:
                            u.shield += ally_shield
        elif caster.skill_type == "damage":
            self._apply_damage(
                caster, target, power, is_magic=is_magic, overtime_mult=overtime_mult
            )
            if not target.alive and occupied is not None:
                occupied.discard((target.row, target.col))
        elif caster.skill_type in ("aoe_damage", "stun_damage"):
            radius = max(1, caster.skill_radius)
            for u in all_units:
                if u.alive and u.team != caster.team:
                    if hex_distance(target.row, target.col, u.row, u.col) <= radius:
                        self._apply_damage(
                            caster, u, power, is_magic=is_magic, overtime_mult=overtime_mult
                        )
                        if not u.alive and occupied is not None:
                            occupied.discard((u.row, u.col))
                        elif caster.skill_type == "stun_damage" and u.alive:
                            u.stun_timer = max(u.stun_timer, 1.25)
        caster.mana = 0.0

    @staticmethod
    def _step_toward(
        unit: CombatUnit,
        target: CombatUnit,
        occupied: set[tuple[int, int]],
    ) -> None:
        dirs = ODD_ROW_DIRS if (unit.row & 1) else EVEN_ROW_DIRS
        best_pos = (unit.row, unit.col)
        best_dist = hex_distance(unit.row, unit.col, target.row, target.col)
        for dr, dc in dirs:
            nr, nc = unit.row + dr, unit.col + dc
            if 0 <= nr < 8 and 0 <= nc < 7 and (nr, nc) not in occupied:
                d = hex_distance(nr, nc, target.row, target.col)
                if d < best_dist:
                    best_dist = d
                    best_pos = (nr, nc)
        if best_pos != (unit.row, unit.col):
            occupied.discard((unit.row, unit.col))
            unit.row, unit.col = best_pos
            occupied.add(best_pos)

    def resolve(
        self,
        board_a: Mapping[tuple[int, int], UnitInstance],
        board_b: Mapping[tuple[int, int], UnitInstance],
        buffs_a: Mapping[str, float],
        buffs_b: Mapping[str, float],
        stage: int,
        rng: random.Random,
    ) -> CombatResult:
        team_a = self._spawn_team(board_a, team=0, buffs=buffs_a)
        team_b = self._spawn_team(board_b, team=1, buffs=buffs_b)
        all_units = team_a + team_b
        by_uid = {u.uid: u for u in all_units}
        occupied = {(u.row, u.col) for u in all_units}

        dt = self.tick_dt
        elapsed = 0.0
        ticks = 0

        while elapsed < self.max_time:
            alive_a = [u for u in team_a if u.alive]
            alive_b = [u for u in team_b if u.alive]
            if not alive_a or not alive_b:
                break

            ticks += 1
            elapsed += dt
            in_overtime = elapsed >= self.overtime_start
            ot_as_mult = 2.0 if in_overtime else 1.0
            ot_dmg_mult = 1.5 if in_overtime else 1.0

            order = alive_a + alive_b
            rng.shuffle(order)

            for u in order:
                if not u.alive:
                    continue
                if u.mana_per_sec > 0.0:
                    u.mana = min(u.max_mana, u.mana + u.mana_per_sec * dt)
                if u.stun_timer > 0.0:
                    u.stun_timer = max(0.0, u.stun_timer - dt)
                    continue

                enemies = alive_b if u.team == 0 else alive_a
                target = by_uid.get(u.target_uid) if u.target_uid is not None else None
                if target is None or not target.alive:
                    live_enemies = [e for e in enemies if e.alive]
                    if not live_enemies:
                        break
                    target = min(
                        live_enemies,
                        key=lambda e: hex_distance(u.row, u.col, e.row, e.col),
                    )
                    u.target_uid = target.uid

                dist = hex_distance(u.row, u.col, target.row, target.col)
                if dist > u.attack_range:
                    u.move_timer += dt
                    if u.move_timer >= 0.5:
                        u.move_timer -= 0.5
                        self._step_toward(u, target, occupied)
                    continue

                if u.mana >= u.max_mana:
                    self._cast_skill(u, target, all_units, ot_dmg_mult, occupied=occupied, rng=rng)
                    continue

                u.atk_timer += u.attack_speed * ot_as_mult * dt
                while u.atk_timer >= 1.0 and target.alive:
                    u.atk_timer -= 1.0
                    is_crit = rng.random() < u.crit_chance
                    dmg = u.ad * (1.4 if is_crit else 1.0)
                    self._apply_damage(u, target, dmg, is_magic=False, overtime_mult=ot_dmg_mult)
                    u.mana = min(u.max_mana, u.mana + 10.0)
                    if not target.alive:
                        occupied.discard((target.row, target.col))
                        break

        surv_a = sum(1 for u in team_a if u.alive)
        surv_b = sum(1 for u in team_b if u.alive)
        if surv_a > 0 and surv_b == 0:
            winner = 0
            dmg_a, dmg_b = 0, EconomyRules.stage_player_damage(stage, surv_a)
        elif surv_b > 0 and surv_a == 0:
            winner = 1
            dmg_a, dmg_b = EconomyRules.stage_player_damage(stage, surv_b), 0
        else:
            winner = -1
            dmg_a = EconomyRules.stage_player_damage(stage, surv_b)
            dmg_b = EconomyRules.stage_player_damage(stage, surv_a)

        return CombatResult(
            winner=winner,
            surviving_a=surv_a,
            surviving_b=surv_b,
            damage_to_a=dmg_a,
            damage_to_b=dmg_b,
            duration_sec=round(elapsed, 2),
            ticks=ticks,
            dps_by_unit={u.uid: round(u.damage_dealt, 1) for u in all_units},
            damage_taken_by_unit={u.uid: round(u.damage_taken, 1) for u in all_units},
            unit_stats=[
                {
                    "uid": u.uid,
                    "def_id": u.def_id,
                    "team": u.team,
                    "star": u.star,
                    "items": list(u.items),
                    "damage_dealt": round(u.damage_dealt, 1),
                    "damage_taken": round(u.damage_taken, 1),
                    "alive": u.alive,
                }
                for u in all_units
            ],
        )
