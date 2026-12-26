"""Core data structures, enums, and action protocol for TFT S18."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any


class Phase(Enum):
    CAROUSEL = "carousel"
    AUGMENT = "augment"
    PLANNING = "planning"
    COMBAT = "combat"
    GAME_OVER = "game_over"


class ActionType(IntEnum):
    END_PLANNING = 0
    BUY_SHOP = 1          # arg1: shop_idx (0..4)
    SELL_UNIT = 2         # arg1: location (0=bench, 1=board), arg2: slot_idx
    REROLL = 3            # no args
    BUY_XP = 4            # no args
    MOVE_UNIT = 5         # arg1: src_code, arg2: dst_code (0..8 bench, 9..36 board)
    EQUIP_ITEM = 6        # arg1: item_idx, arg2: target_code (0..36)
    BUY_WISP = 7          # no args (rightmost slot during planning)
    PICK_AUGMENT = 8      # arg1: augment_offer_idx (0..2)
    REROLL_AUGMENT = 9    # arg1: augment_offer_idx (0..2)
    PICK_CAROUSEL = 10    # arg1: carousel_idx (0..8)
    USE_REMOVER = 11      # arg1: slot_code (0..8 bench, 9..36 board)


@dataclass(frozen=True, slots=True)
class Action:
    """Unified action protocol shared by RL agents, heuristic bots, and TUI."""

    kind: ActionType
    arg1: int = 0
    arg2: int = 0


@dataclass(slots=True)
class UnitDef:
    id: str
    name: str
    cost: int
    traits: tuple[str, ...]
    hp: float
    ad: float
    ap: float
    armor: float
    mr: float
    attack_speed: float
    attack_range: int
    max_mana: float
    start_mana: float
    skill_type: str
    skill_power: float
    skill_radius: int
    skill_damage_type: str = "magic"
    team_slots: int = 1
    extra_trait_counts: dict[str, int] = field(default_factory=dict)
    is_avatar: bool = False


@dataclass(slots=True)
class UnitInstance:
    uid: int
    def_id: str
    star: int = 1
    items: list[str] = field(default_factory=list)
    avatar_origin: str | None = None  # Chosen Origin for S18 Lux (Avatar)


@dataclass(slots=True)
class CombatUnit:
    """Mutable runtime state for one unit during coarse-grained tick combat."""

    uid: int
    def_id: str
    team: int  # 0 = Player A (bottom rows 4..7), 1 = Player B (top rows 0..3)
    star: int
    row: int
    col: int
    max_hp: float
    hp: float
    shield: float
    ad: float
    ap: float
    armor: float
    mr: float
    attack_speed: float
    attack_range: int
    max_mana: float
    mana: float
    mana_per_sec: float
    crit_chance: float
    skill_type: str
    skill_power: float
    skill_radius: int
    skill_damage_type: str = "magic"
    base_ad: float = 50.0
    can_skill_crit: bool = False
    atk_timer: float = 0.0
    move_timer: float = 0.0
    stun_timer: float = 0.0
    target_uid: int | None = None
    items: tuple[str, ...] = ()
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    alive: bool = True


@dataclass(slots=True)
class CombatResult:
    winner: int  # 0 = team A, 1 = team B, -1 = draw
    surviving_a: int
    surviving_b: int
    damage_to_a: int
    damage_to_b: int
    duration_sec: float
    ticks: int
    dps_by_unit: dict[int, float] = field(default_factory=dict)
    damage_taken_by_unit: dict[int, float] = field(default_factory=dict)
    unit_stats: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PlayerState:
    player_id: int
    hp: int = 100
    gold: int = 0
    level: int = 1
    xp: int = 0
    streak: int = 0  # positive = win streak, negative = loss streak
    alive: bool = True
    placement: int = 0
    board: dict[tuple[int, int], UnitInstance] = field(default_factory=dict)  # (0..3, 0..6)
    bench: list[UnitInstance | None] = field(default_factory=lambda: [None] * 9)
    items: list[str] = field(default_factory=list)
    magnetic_removers: int = 0
    shop: list[str | None] = field(default_factory=lambda: [None] * 5)
    active_wisp_offer: dict[str, Any] | None = None
    wisps_bought_this_round: int = 0
    round_buffs: dict[str, float] = field(default_factory=dict)
    augments: list[str] = field(default_factory=list)
    augment_offers: list[dict[str, Any]] = field(default_factory=list)
    free_rerolls: int = 0
    shops_seen: int = 0
    planning_done: bool = False


@dataclass(slots=True)
class GameState:
    stage: int = 1
    round_in_stage: int = 1
    phase: Phase = Phase.CAROUSEL
    players: list[PlayerState] = field(default_factory=list)
    carousel_pool: list[tuple[str, str]] = field(default_factory=list)  # (champ_id, item_id)
    turn_count: int = 0
