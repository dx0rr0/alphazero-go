"""The same search as network_search.py, much faster. network_search.py is the one to read first.

With the same answers from the network it makes the same choices, but it skips work that can't
change them:
- A position is only created when the search goes there, not when its parent is visited.
- Untried moves all start at the same value, so only the likeliest of them can be the best one.
- A position that the network already judged isn't judged again (the cache).
"""
import math
from typing import Callable, NamedTuple, TypeAlias

from alphazero_go.game.fast_rules import FastState, list_moves
from alphazero_go.game.gorules import PASS, WHITE, GameState, Point
from alphazero_go.network.fast_network import FastNetwork
from alphazero_go.network.network import PolicyValueNet
from alphazero_go.players.players import Player

EXPLORATION = 1.5  # as in network_search.py
CACHE_SIZE = 50_000  # positions, about 60 MB


class Judgement(NamedTuple):
    moves: list[Point]  # the legal ones, from the likeliest to the least likely
    probabilities: list[float]  # in the same order
    value: float  # +1 = Black wins


FastEvaluator: TypeAlias = Callable[[FastState], Judgement]


def rank(probabilities: dict[Point, float], value: float) -> Judgement:
    moves = sorted(probabilities, key=probabilities.get, reverse=True)
    return Judgement(moves, [probabilities[move] for move in moves], value)


class Node:
    """One position in the search tree."""
    __slots__ = ("state", "probability", "visits", "total_value", "sign", "moves", "probabilities", "tried", "value")

    def __init__(self, state: FastState | None, probability: float):
        self.state = state
        self.probability = probability
        self.visits = 0
        self.total_value = 0.0  # for the player who moved INTO this node
        self.moves: list[Point] | None = None  # None until the network judges the position
        self.probabilities: list[float] = []
        self.tried: list[Node] = []  # tried[i] is where moves[i] leads. Moves are tried in order
        self.value = 0.0  # the network's, or the real result if the game is over

    def change_probabilities(self, change: Callable[[float], float]) -> None:
        """Replace every probability, in the order of the board. Only before any move is tried."""
        probabilities = {move: change(child.probability) for move, child in self.children.items()}
        self.moves, self.probabilities, _ = rank(probabilities, self.value)

    @property
    def children(self) -> dict[Point, "Node"]:
        """Every legal move in the order of the board, with pass last, as in network_search.py."""
        untried = [Node(None, probability) for probability in self.probabilities[len(self.tried):]]
        found = dict(zip(self.moves or [], self.tried + untried))
        return {move: found[move] for move in sorted(found, key=board_order)}


def board_order(move: Point) -> float:
    return math.inf if move == PASS else move


def judge(node: Node, evaluate: FastEvaluator) -> None:
    state = node.state
    if state.passes >= 2:
        node.moves, node.value = [], float(state.winner())
    else:
        node.moves, node.probabilities, node.value = evaluate(state)


def run_simulation(root: Node, evaluate: FastEvaluator, exploration: float = EXPLORATION) -> None:
    """Judge one new position and update the numbers along the way. This runs hundreds of times
    per move, so the PUCT formula is written inside the loop instead of calling a function."""
    # 1. Select: walk down until a position that hasn't been judged, or the end of the game.
    node = root
    path = [root]
    while node.moves:
        tried = node.tried
        count = len(tried)
        root_of_visits = math.sqrt(node.visits)
        best = None
        if count < len(node.moves):  # the likeliest untried move: the score to beat
            best_score = (-(node.total_value / node.visits)
                          + exploration * node.probabilities[count] * root_of_visits)
            best_move = node.moves[count]
        else:
            best_score, best_move = -math.inf, None
        for index, child in enumerate(tried):
            visits = child.visits
            score = (child.total_value / visits
                     + exploration * child.probability * root_of_visits / (1 + visits))
            if score > best_score or (score == best_score
                                      and board_order(node.moves[index]) < board_order(best_move)):
                best, best_score, best_move = child, score, node.moves[index]
        if best is None:
            # 2. Expand: create the position, now that we go there.
            best = Node(node.state.play(best_move), node.probabilities[count])
            tried.append(best)
        node = best
        path.append(node)

    # 3. Evaluate.
    if node.moves is None:
        judge(node, evaluate)

    # 4. Backpropagate: the players alternate, so the sign does too.
    value = -node.value * node.state.to_play
    for node in reversed(path):
        node.visits += 1
        node.total_value += value
        value = -value


def start(state: GameState | FastState) -> Node:
    return Node(FastState.from_state(state) if isinstance(state, GameState) else state, probability=1.0)


def search(state: GameState | FastState, simulations: int, evaluate: FastEvaluator,
           exploration: float = EXPLORATION) -> Node:
    """Build a fresh tree from this position. Returns its root, whose children hold the visits."""
    root = start(state)
    for _ in range(simulations):
        run_simulation(root, evaluate, exploration)
    return root


def make_fast_evaluator(network: PolicyValueNet, size: int, cache_size: int = CACHE_SIZE) -> FastEvaluator:
    """Ask the network, and share the percentages among the legal moves only. Its weights are
    copied now, so if it studies more, it needs a new evaluator.

    The network only sees the stones, whose turn it is and whether the opponent passed, so its
    answer for a position can be used again, also in the search of a later move.
    """
    fast_network = FastNetwork(network, size)
    points = size * size
    cache: dict[tuple[int, int], Judgement] = {}

    def evaluate(state: FastState) -> Judgement:
        position = state.black | state.white << points
        if state.to_play == WHITE:
            position |= 1 << 2 * points
        if state.passes:
            position |= 2 << 2 * points
        # The same position can have other legal moves if the game came another way (ko). Without
        # captures there is no ko, so there's no need to work them out to look in the cache.
        legal = state.legal_points() if state.captures_so_far else -1
        judgement = cache.get((position, legal))
        if judgement is None:
            moves = list_moves(state.legal_points() if legal < 0 else legal)
            *scores, value = fast_network(position)
            highest = max(scores)
            shares = [math.exp(scores[move] - highest) for move in moves]  # PASS is -1: the last score
            total = sum(shares)
            order = sorted(range(len(moves)), key=shares.__getitem__, reverse=True)
            judgement = Judgement([moves[i] for i in order], [shares[i] / total for i in order], value)
            if len(cache) >= cache_size:
                cache.clear()
            cache[position, legal] = judgement
        return judgement
    return evaluate


def make_fast_player(network: PolicyValueNet, size: int, simulations: int,
                     exploration: float = EXPLORATION) -> Player:
    """Searches with the network's help, then plays the most-visited move."""
    if simulations < 2:
        raise ValueError("the first simulation only looks at the current position; use 2 or more")
    evaluate = make_fast_evaluator(network, size)

    def fast_player(state: GameState) -> Point:
        children = search(state, simulations, evaluate, exploration).children
        return max(children, key=lambda move: children[move].visits)
    return fast_player
