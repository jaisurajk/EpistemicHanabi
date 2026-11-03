"""Named Outer State baseline."""

from .simple_heuristic import SimpleHeuristicAgent


class OuterStateAgent(SimpleHeuristicAgent):
    """Osawa's control baseline, exposed under its paper name."""


__all__ = ["OuterStateAgent"]
