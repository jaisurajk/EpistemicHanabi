import pytest
from src.card import Card, Color, create_standard_deck
from src.action import Action, ActionType
from src.engine import HanabiGame


def test_standard_deck_properties():
    deck = create_standard_deck()
    assert len(deck) == 50

    for color in Color:
        color_cards = [c for c in deck if c.color == color]
        assert len(color_cards) == 10
        assert len([c for c in color_cards if c.rank == 1]) == 3
        assert len([c for c in color_cards if c.rank == 2]) == 2
        assert len([c for c in color_cards if c.rank == 3]) == 2
        assert len([c for c in color_cards if c.rank == 4]) == 2
        assert len([c for c in color_cards if c.rank == 5]) == 1


def test_game_initialization():
    game = HanabiGame(num_players=2, seed=42)
    assert len(game.state.hands[0]) == 5
    assert len(game.state.hands[1]) == 5
    assert len(game.state.deck) == 40
    assert game.state.clue_tokens == 8
    assert game.state.life_tokens == 3
    assert game.state.score == 0
    assert not game.state.is_game_over


def test_legal_actions_token_constraints():
    game = HanabiGame(num_players=2, seed=42)
    
    # Clue tokens at maximum (8): discard must NOT be permitted
    actions = game.get_legal_actions()
    assert not any(a.action_type == ActionType.DISCARD for a in actions)
    assert any(a.action_type == ActionType.PLAY for a in actions)
    assert any(a.action_type == ActionType.REVEAL_COLOR for a in actions)

    # Spend a clue
    hint_action = next(a for a in actions if a.action_type == ActionType.REVEAL_COLOR)
    game.step(hint_action)
    assert game.state.clue_tokens == 7

    # Player 2 can now discard
    p2_actions = game.get_legal_actions()
    assert any(a.action_type == ActionType.DISCARD for a in p2_actions)


def test_successful_play_advances_firework():
    game = HanabiGame(num_players=2, seed=42)
    # Rig player 0's hand with Red 1
    game.state.hands[0][0] = Card(Color.RED, 1)

    state, is_terminal = game.step(Action.play(card_index=0))
    assert state.fireworks[Color.RED] == 1
    assert state.score == 1
    assert state.life_tokens == 3
    assert not is_terminal


def test_illegal_play_causes_strike():
    game = HanabiGame(num_players=2, seed=42)
    # Red stack is 0; playing Red 2 is invalid
    game.state.hands[0][0] = Card(Color.RED, 2)

    state, _ = game.step(Action.play(card_index=0))
    assert state.fireworks[Color.RED] == 0
    assert state.life_tokens == 2
    assert Card(Color.RED, 2) in state.discard_pile


def test_three_strikes_ends_game():
    game = HanabiGame(num_players=2, seed=42)
    game.state.life_tokens = 1
    game.state.hands[0][0] = Card(Color.GREEN, 5)

    state, is_terminal = game.step(Action.play(card_index=0))
    assert state.life_tokens == 0
    assert state.is_game_over
    assert is_terminal


def test_empty_deck_triggers_final_round_termination():
    game = HanabiGame(num_players=2, seed=42)
    game.state.deck = [Card(Color.WHITE, 1)]  # Exactly one card remaining

    # Player 0 hints
    legal = game.get_legal_actions(0)
    hint = next(a for a in legal if a.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK))
    game.step(hint)
    assert game.state.turns_remaining_after_empty is None

    # Player 1 discards, drawing the last card
    game.step(Action.discard(0))
    assert len(game.state.deck) == 0
    assert game.state.turns_remaining_after_empty == 2  # num_players = 2

    # Final countdown turns
    legal_0 = game.get_legal_actions(0)
    game.step(next(a for a in legal_0 if a.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK)))
    assert game.state.turns_remaining_after_empty == 1
    assert not game.state.is_game_over

    legal_1 = game.get_legal_actions(1)
    game.step(next(a for a in legal_1 if a.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK)))
    assert game.state.is_game_over
    