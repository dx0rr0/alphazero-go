"""Plain Monte Carlo Tree Search: no network, positions are judged by random games.

Piece 1: the tree node and the selection formula (UCB1).
"""
import math

from gorules import GameState, Point


class Node:
    """One position in the search tree."""

    def __init__(self, state: GameState):
        self.state = state
        self.visits = 0
        self.wins = 0  # won by the player who moved INTO this node, not the player to move
        self.children: dict[Point, "Node"] = {}

    def untried_moves(self) -> list[Point]:
        """Legal moves that have no child yet."""
        return [move for move in self.state.legal_moves() if move not in self.children]


def ucb1_score(child: Node, parent_visits: int, exploration: float) -> float:
    """How much we want to visit this child next. The child needs at least one visit."""
    win_rate = child.wins / child.visits
    bonus = exploration * math.sqrt(math.log(parent_visits) / child.visits)
    return win_rate + bonus


def select_child(node: Node, exploration: float = 1.4) -> Node:
    """The child with the highest UCB1 score."""
    return max(node.children.values(),
               key=lambda child: ucb1_score(child, node.visits, exploration))
