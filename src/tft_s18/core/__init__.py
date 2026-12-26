"""Core headless TFT S18 engine modules."""

from .combat import CombatResolver, TickCombatResolver
from .economy import EconomyRules
from .engine import TFTGameEngine
from .pool import SharedPool
from .types import Action, ActionType, CombatResult, GameState, Phase, PlayerState, UnitInstance

__all__ = [
    "Action",
    "ActionType",
    "CombatResolver",
    "CombatResult",
    "EconomyRules",
    "GameState",
    "Phase",
    "PlayerState",
    "SharedPool",
    "TFTGameEngine",
    "TickCombatResolver",
    "UnitInstance",
]
