"""Self-play: the same network plays Black and White, and every position becomes a card to study.

A card has the question (the position) and the two answers the network should learn:
the share of visits of each move (policy) and who won the game (value).
"""
import random
from typing import NamedTuple

from alphazero_go.game.fast_rules import FastState
from alphazero_go.game.gorules import Color, GameState, Point
from alphazero_go.search.fast_search import FastEvaluator, Node, run_simulation, start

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
    total, next_draw = sum(draws), iter(draws)
    root.change_probabilities(lambda probability: (1 - NOISE_SHARE) * probability
                              + NOISE_SHARE * next(next_draw) / total)


def choose_move(root: Node, moves_played: int, rng: random.Random) -> Point:
    """Early in the game, draw a move in proportion to its visits; later, the most visited one."""
    visits = {move: child.visits for move, child in root.children.items()}
    if moves_played < VARIED_MOVES:
        return rng.choices(list(visits), list(visits.values()))[0]
    return max(visits, key=visits.get)


def visit_shares(root: Node) -> list[float]:
    shares = [0.0] * (root.state.geometry.points + 1)
    children = root.children
    total = sum(child.visits for child in children.values())
    for move, child in children.items():
        shares[move] = child.visits / total  # PASS is -1, so it lands in the last place
    return shares


def play_against_itself(evaluate: FastEvaluator, simulations: int, size: int, komi: float,
                        rng: random.Random) -> list[Card]:
    """One game. Returns a card for each of its positions."""
    if simulations < 2:
        raise ValueError("the first simulation only looks at the current position; use 2 or more")
    state = GameState.new_game(size, komi)  # for the cards
    fast_state = FastState.from_state(state)  # the same position, for the search
    positions = []
    while not state.is_over():
        root = start(fast_state)
        run_simulation(root, evaluate)  # adds the moves, so there is something to add noise to
        add_noise(root, rng)
        for _ in range(simulations - 1):
            run_simulation(root, evaluate)
        positions.append((state, visit_shares(root), list(root.children)))
        move = choose_move(root, len(positions) - 1, rng)
        state, fast_state = state.play(move), fast_state.play(move)

    # Only now do we know who won, so every card of the game gets the same answer.
    winner = state.winner()
    return [Card(position, shares, legal_moves, winner) for position, shares, legal_moves in positions]
