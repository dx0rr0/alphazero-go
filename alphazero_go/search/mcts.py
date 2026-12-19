"""Plain Monte Carlo Tree Search: no network, positions are judged by random games.

Piece 1: the tree node and the selection formula (UCB1).
Piece 2: one simulation: select, expand, simulate, backpropagate.
Piece 3: a player that searches, then plays the most-visited move.
"""
import math
import random

from alphazero_go.game.gorules import Color, GameState, Point
from alphazero_go.players.players import Player

EXPLORATION = 0.7  # c in UCB1. Beat the textbook 1.4 in matches on 5x5 (see experiments/04_exploration_c).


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


def select_child(node: Node, exploration: float = EXPLORATION) -> Node:
    """The child with the highest UCB1 score."""
    return max(node.children.values(),
               key=lambda child: ucb1_score(child, node.visits, exploration))


def run_simulation(root: Node, rollout_player: Player, rng: random.Random,
                   exploration: float = EXPLORATION) -> None:
    """Grow the tree by one node and update the counts along the way."""
    node = root
    path = [root]

    # 1. Select: walk down while every move of this node has been tried.
    untried = node.untried_moves()
    while not untried and node.children:
        node = select_child(node, exploration)
        path.append(node)
        untried = node.untried_moves()

    # 2. Expand: add one untried move (there are none if the game is over here).
    if untried:
        move = rng.choice(untried)
        child = Node(node.state.play(move))
        node.children[move] = child
        node = child
        path.append(node)

    # 3. Simulate: play a fast game to the end. These positions are not added to the tree.
    state = node.state
    while not state.is_over():
        state = state.play(rollout_player(state))

    # 4. Backpropagate.
    backpropagate(path, state.winner())


def backpropagate(path: list[Node], winner: Color) -> None:
    for node in path:
        node.visits += 1
        player_who_moved = -node.state.to_play
        if player_who_moved == winner:
            node.wins += 1


def search(state: GameState, simulations: int, rollout_player: Player, rng: random.Random,
           exploration: float = EXPLORATION) -> Node:
    """Build a fresh tree from this position. Returns its root, whose children hold the visits."""
    root = Node(state)
    for _ in range(simulations):
        run_simulation(root, rollout_player, rng, exploration)
    return root


def make_mcts_player(simulations: int, rollout_player: Player, rng: random.Random,
                     exploration: float = EXPLORATION) -> Player:
    """A player that builds a fresh tree for every move it has to choose."""
    def mcts_player(state: GameState) -> Point:
        root = search(state, simulations, rollout_player, rng, exploration)
        return max(root.children, key=lambda move: root.children[move].visits)
    return mcts_player
