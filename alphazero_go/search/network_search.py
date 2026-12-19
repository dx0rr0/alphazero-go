"""Tree search guided by the network (as in AlphaZero).

Two changes from plain MCTS (mcts.py):
- the policy head suggests which moves to look at first (the PUCT formula)
- the value head judges new positions, so there are no random games
"""
import math
from typing import Callable, TypeAlias

import torch

from alphazero_go.game.gorules import GameState, Point
from alphazero_go.network.network import PolicyValueNet, encode
from alphazero_go.players.players import Player

# Looks at a position and returns the probability of each legal move, and the value (+1 = Black wins).
Evaluator: TypeAlias = Callable[[GameState], tuple[dict[Point, float], float]]

EXPLORATION = 1.5  # c in PUCT. A usual starting value, not tuned yet.


class Node:
    """One position in the search tree."""

    def __init__(self, state: GameState, probability: float):
        self.state = state
        self.probability = probability  # the policy head's, for the move that leads here. Never changes
        self.visits = 0
        self.total_value = 0.0  # for the player who moved INTO this node, like wins in plain MCTS
        self.children: dict[Point, "Node"] = {}

    @property
    def average_value(self) -> float:
        """From -1 (always lost) to +1 (always won). Needs at least one visit."""
        return self.total_value / self.visits


def puct_score(child: Node, parent: Node, exploration: float) -> float:
    """How much we want to visit this child next: how well it has done, plus a bonus that is
    larger for moves the policy head likes and shrinks with every visit."""
    if child.visits:
        value = child.average_value
    else:
        # Nobody has tried it: assume it's as good as the position we are in. The minus is there
        # because the parent's average belongs to the opponent, who moved into it.
        value = -parent.average_value
    bonus = exploration * child.probability * math.sqrt(parent.visits) / (1 + child.visits)
    return value + bonus


def select_child(node: Node, exploration: float = EXPLORATION) -> Node:
    """The child with the highest PUCT score."""
    return max(node.children.values(),
               key=lambda child: puct_score(child, node, exploration))


def run_simulation(root: Node, evaluate: Evaluator, exploration: float = EXPLORATION) -> None:
    """Judge one new position and update the numbers along the way."""
    # 1. Select: walk down until a position that has no children yet.
    node = root
    path = [root]
    while node.children:
        node = select_child(node, exploration)
        path.append(node)

    if node.state.is_over():
        value = float(node.state.winner())  # the real result: 1 if Black won, -1 if White did
    else:
        # 2. Evaluate: one look from the network replaces the random game.
        probabilities, value = evaluate(node.state)
        # 3. Expand: add every legal move at once, each with its probability.
        for move, probability in probabilities.items():
            node.children[move] = Node(node.state.play(move), probability)

    # 4. Backpropagate.
    backpropagate(path, value)


def backpropagate(path: list[Node], value: float) -> None:
    """value is +1 when Black wins, so White sees it with the opposite sign."""
    for node in path:
        player_who_moved = -node.state.to_play  # 1 for Black, -1 for White
        node.visits += 1
        node.total_value += value * player_who_moved


def search(state: GameState, simulations: int, evaluate: Evaluator,
           exploration: float = EXPLORATION) -> Node:
    """Build a fresh tree from this position. Returns its root, whose children hold the visits."""
    root = Node(state, probability=1.0)
    for _ in range(simulations):
        run_simulation(root, evaluate, exploration)
    return root


def make_network_evaluator(network: PolicyValueNet) -> Evaluator:
    """Ask the network, and share the percentages among the legal moves only."""
    def evaluate(state: GameState) -> tuple[dict[Point, float], float]:
        legal_moves = state.legal_moves()
        with torch.inference_mode():
            scores, value = network(*encode([state]))
            # PASS is -1 and its score is the last one, so it can be used as an index too.
            probabilities = scores[0, legal_moves].softmax(dim=0)
        return dict(zip(legal_moves, probabilities.tolist())), value.item()
    return evaluate


def make_network_player(network: PolicyValueNet, simulations: int,
                        exploration: float = EXPLORATION) -> Player:
    """Searches with the network's help, then plays the most-visited move."""
    if simulations < 2:
        raise ValueError("the first simulation only looks at the current position; use 2 or more")
    evaluate = make_network_evaluator(network)

    def network_player(state: GameState) -> Point:
        root = search(state, simulations, evaluate, exploration)
        return max(root.children, key=lambda move: root.children[move].visits)
    return network_player
