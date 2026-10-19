import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from src.card import Card, Color, create_standard_deck
from src.action import Action, ActionType


@dataclass
class HanabiState:
    num_players: int
    hands: List[List[Card]]
    deck: List[Card]
    fireworks: Dict[Color, int] = field(default_factory=lambda: {c: 0 for c in Color})
    discard_pile: List[Card] = field(default_factory=list)
    clue_tokens: int = 8
    life_tokens: int = 3
    current_player: int = 0
    turns_remaining_after_empty: Optional[int] = None
    is_game_over: bool = False

    @property
    def score(self) -> int:
        return sum(self.fireworks.values())


class HanabiGame:
    MAX_CLUE_TOKENS = 8
    MAX_LIFE_TOKENS = 3

    def __init__(self, num_players: int = 2, seed: Optional[int] = None):
        if not (2 <= num_players <= 5):
            raise ValueError("Hanabi requires 2 to 5 players.")
        self.num_players = num_players
        self.rng = random.Random(seed)
        self.state = self._initialize_state()

    @property
    def hand_size(self) -> int:
        # 2-3 players: 5 cards; 4-5 players: 4 cards
        return 5 if self.num_players in (2, 3) else 4

    def _initialize_state(self) -> HanabiState:
        deck = create_standard_deck()
        self.rng.shuffle(deck)

        hands: List[List[Card]] = []
        for _ in range(self.num_players):
            hand = [deck.pop() for _ in range(self.hand_size)]
            hands.append(hand)

        return HanabiState(
            num_players=self.num_players,
            hands=hands,
            deck=deck,
        )

    def get_legal_actions(self, player_idx: Optional[int] = None) -> List[Action]:
        if self.state.is_game_over:
            return []

        if player_idx is None:
            player_idx = self.state.current_player

        actions: List[Action] = []
        current_hand_len = len(self.state.hands[player_idx])

        # 1. Play actions (always available for any card currently in hand)
        for idx in range(current_hand_len):
            actions.append(Action.play(idx))

        # 2. Discard actions (legal only if clue tokens < MAX)
        if self.state.clue_tokens < self.MAX_CLUE_TOKENS:
            for idx in range(current_hand_len):
                actions.append(Action.discard(idx))

        # 3. Hint actions (legal only if clue tokens > 0)
        if self.state.clue_tokens > 0:
            for other_player in range(self.num_players):
                if other_player == player_idx:
                    continue

                target_hand = self.state.hands[other_player]
                present_colors = {c.color for c in target_hand}
                present_ranks = {c.rank for c in target_hand}

                for color in sorted(present_colors, key=lambda c: c.value):
                    actions.append(Action.reveal_color(other_player, color))
                for rank in sorted(present_ranks):
                    actions.append(Action.reveal_rank(other_player, rank))

        return actions

    def step(self, action: Action) -> Tuple[HanabiState, bool]:
        if self.state.is_game_over:
            raise RuntimeError("Cannot step in a game that has already finished.")

        legal_actions = self.get_legal_actions(self.state.current_player)
        if action not in legal_actions:
            raise ValueError(f"Illegal action {action} for player {self.state.current_player}.")

        p_idx = self.state.current_player
        player_hand = self.state.hands[p_idx]
        was_countdown_active_before_turn = (self.state.turns_remaining_after_empty is not None)

        # 1. Execute Action
        if action.action_type == ActionType.PLAY:
            card = player_hand.pop(action.card_index)
            if self.state.fireworks[card.color] == card.rank - 1:
                self.state.fireworks[card.color] = card.rank
                if card.rank == 5 and self.state.clue_tokens < self.MAX_CLUE_TOKENS:
                    self.state.clue_tokens += 1
            else:
                self.state.discard_pile.append(card)
                self.state.life_tokens -= 1
                if self.state.life_tokens == 0:
                    self.state.is_game_over = True
                    return self.state, True

            self._draw_card(p_idx)

        elif action.action_type == ActionType.DISCARD:
            card = player_hand.pop(action.card_index)
            self.state.discard_pile.append(card)
            self.state.clue_tokens = min(self.MAX_CLUE_TOKENS, self.state.clue_tokens + 1)
            self._draw_card(p_idx)

        elif action.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK):
            self.state.clue_tokens -= 1

        # 2. Check perfect score terminal condition (25 points)
        if self.state.score == 25:
            self.state.is_game_over = True
            return self.state, True

        # 3. Decrement only if the final countdown was already active prior to this turn
        if was_countdown_active_before_turn:
            self.state.turns_remaining_after_empty -= 1
            if self.state.turns_remaining_after_empty <= 0:
                self.state.is_game_over = True
                return self.state, True

        # Advance turn
        self.state.current_player = (self.state.current_player + 1) % self.num_players
        return self.state, self.state.is_game_over

    def _draw_card(self, player_idx: int) -> None:
        if self.state.deck:
            self.state.hands[player_idx].append(self.state.deck.pop())
            # If the drawn card emptied the deck, initialize the final lap
            if len(self.state.deck) == 0 and self.state.turns_remaining_after_empty is None:
                self.state.turns_remaining_after_empty = self.num_players
        elif self.state.turns_remaining_after_empty is None:
            # Trigger final turns countdown if deck is already exhausted
            self.state.turns_remaining_after_empty = self.num_players
