import random
from src.engine import HanabiGame

if __name__ == "__main__":
    game = HanabiGame(num_players=2, seed=123)
    step_count = 0

    print("=== Initial Game State ===")
    print(f"Deck count:   {len(game.state.deck)}")
    print(f"Player 0:     {game.state.hands[0]}")
    print(f"Player 1:     {game.state.hands[1]}")
    print(f"Clues/Lives:  {game.state.clue_tokens}/{game.state.life_tokens}\n")

    while not game.state.is_game_over and step_count < 100:
        p_idx = game.state.current_player
        legal_actions = game.get_legal_actions(p_idx)
        action = random.choice(legal_actions)
        
        state, terminal = game.step(action)
        step_count += 1

    print(f"Game finished in {step_count} steps.")
    print(f"Final Score: {game.state.score}/25")
    print(f"Fireworks:   {game.state.fireworks}")
    print(f"Strikes left: {game.state.life_tokens}")
    