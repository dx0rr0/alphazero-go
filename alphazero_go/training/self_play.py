"""Self-play: the same network plays Black and White, and every position becomes a card to study.

A card has the question (the position) and the two answers the network should learn:
the share of visits of each move (policy) and who won the game (value).
"""
import random
from typing import NamedTuple

from alphazero_go.game.gorules import Color, GameState, Point
from alphazero_go.search.network_search import Evaluator, Node, run_simulation

# Without randomness, the same network would play the same game every time.
NOISE_SHARE = 0.25  # how much of the root's percentages is random (AlphaZero's value)
NOISE_CONCENTRATION = 0.4  # below 1, the noise favours a few moves at random, not all equally
VARIED_MOVES = 6  # the first moves are drawn in proportion to their visits


class Card(NamedTuple):
    state: GameState
    visit_shares: list[float]  # one per point, with pass last. They add up to 1
    legal_moves: list[Point]
    winner: Color  # 1 if Black won the game, -1 if White did


def add_noise(root: Node, rng: random.Random) -> None:
    """Mix random percentages into the root's, so the search also tries moves the network dislikes."""
    draws = [rng.gammavariate(NOISE_CONCENTRATION, 1) for _ in root.children]
    for child, draw in zip(root.children.values(), draws):
        child.probability = (1 - NOISE_SHARE) * child.probability + NOISE_SHARE * draw / sum(draws)


def choose_move(root: Node, moves_played: int, rng: random.Random) -> Point:
    """Early in the game, draw a move in proportion to its visits; later, the most visited one."""
    moves = list(root.children)
    visits = [child.visits for child in root.children.values()]
    if moves_played < VARIED_MOVES:
        return rng.choices(moves, visits)[0]
    return max(moves, key=lambda move: root.children[move].visits)


def visit_shares(root: Node) -> list[float]:
    shares = [0.0] * (len(root.state.board.points) + 1)
    total = sum(child.visits for child in root.children.values())
    for move, child in root.children.items():
        shares[move] = child.visits / total  # PASS is -1, so it lands in the last place
    return shares


def play_against_itself(evaluate: Evaluator, simulations: int, size: int, komi: float,
                        rng: random.Random) -> list[Card]:
    """One game. Returns a card for each of its positions."""
    if simulations < 2:
        raise ValueError("the first simulation only looks at the current position; use 2 or more")
    state = GameState.new_game(size, komi)
    positions = []
    while not state.is_over():
        root = Node(state, probability=1.0)
        run_simulation(root, evaluate)  # adds the moves, so there is something to add noise to
        add_noise(root, rng)
        for _ in range(simulations - 1):
            run_simulation(root, evaluate)
        positions.append((state, visit_shares(root), list(root.children)))
        state = state.play(choose_move(root, len(positions) - 1, rng))

    # Only now do we know who won, so every card of the game gets the same answer.
    winner = state.winner()
    return [Card(position, shares, legal_moves, winner) for position, shares, legal_moves in positions]
