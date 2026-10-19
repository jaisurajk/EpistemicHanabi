from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional
from src.card import Color


class ActionType(Enum):
    PLAY = auto()
    DISCARD = auto()
    REVEAL_COLOR = auto()
    REVEAL_RANK = auto()


@dataclass(frozen=True)
class Action:
    action_type: ActionType
    card_index: Optional[int] = None       # Hand slot index (0 to hand_size - 1)
    target_player: Optional[int] = None     # Target player index for hints
    color: Optional[Color] = None          # For REVEAL_COLOR
    rank: Optional[int] = None             # For REVEAL_RANK

    @classmethod
    def play(cls, card_index: int) -> "Action":
        return cls(action_type=ActionType.PLAY, card_index=card_index)

    @classmethod
    def discard(cls, card_index: int) -> "Action":
        return cls(action_type=ActionType.DISCARD, card_index=card_index)

    @classmethod
    def reveal_color(cls, target_player: int, color: Color) -> "Action":
        return cls(action_type=ActionType.REVEAL_COLOR, target_player=target_player, color=color)

    @classmethod
    def reveal_rank(cls, target_player: int, rank: int) -> "Action":
        return cls(action_type=ActionType.REVEAL_RANK, target_player=target_player, rank=rank)
    