from typing import Optional
from src.action import Action, ActionType
from src.agents.base import BaseAgent, AgentObservation


class SimpleHeuristicAgent(BaseAgent):
    """
    Rule-based heuristic:
    1. If a partner holds a playable card and clues remain, hint it.
    2. If clue tokens are 0, discard oldest card (index 0).
    3. Otherwise, play slot 0 if clues > 4, else hint or discard safely.
    """

    def __init__(self, player_id: int, num_players: int):
        super().__init__(player_id=player_id, num_players=num_players)

    def act(self, observation: AgentObservation) -> Action:
        legal = observation.legal_actions

        # 1. Give clue to partner for an immediately playable card
        if observation.clue_tokens > 0:
            for p_id, hand in observation.partner_hands.items():
                for card in hand:
                    if observation.fireworks[card.color] == card.rank - 1:
                        color_hint = Action.reveal_color(p_id, card.color)
                        if color_hint in legal:
                            return color_hint
                        rank_hint = Action.reveal_rank(p_id, card.rank)
                        if rank_hint in legal:
                            return rank_hint

        # 2. If clues are low and discard is legal, discard oldest card (index 0)
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]
        if discards and observation.clue_tokens <= 2:
            oldest_discard = min(discards, key=lambda a: a.card_index if a.card_index is not None else 99)
            return oldest_discard

        # 3. If any safe discard exists, take it before risking a blind play
        if discards and observation.clue_tokens < 8:
            return discards[0]

        # 4. Fallback: play card 0
        plays = [a for a in legal if a.action_type == ActionType.PLAY]
        if plays:
            return plays[0]

        return legal[0]
    