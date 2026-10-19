from dataclasses import dataclass
from enum import Enum, auto
from typing import List


class Color(Enum):
    RED = "R"
    YELLOW = "Y"
    GREEN = "G"
    BLUE = "B"
    WHITE = "W"


@dataclass(frozen=True)
class Card:
    color: Color
    rank: int  # Standard Hanabi ranks: 1, 2, 3, 4, 5

    def __post_init__(self):
        if not (1 <= self.rank <= 5):
            raise ValueError(f"Invalid card rank: {self.rank}. Must be 1 to 5.")

    def __repr__(self) -> str:
        return f"{self.color.value}{self.rank}"


def create_standard_deck() -> List[Card]:
    """
    Standard Hanabi 50-card deck distribution:
    - 1s: 3 copies per color
    - 2s, 3s, 4s: 2 copies per color
    - 5s: 1 copy per color
    """
    deck: List[Card] = []
    rank_multiplicities = {1: 3, 2: 2, 3: 2, 4: 2, 5: 1}

    for color in Color:
        for rank, count in rank_multiplicities.items():
            for _ in range(count):
                deck.append(Card(color=color, rank=rank))
    return deck
