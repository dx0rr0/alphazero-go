"""Where does the time of a move go? Searches the positions of a few games, in two ways:

1. With a stopwatch around each part of the search. Hardly slows anything down, so the times are real.
2. With Python's profiler, which times every function. It slows down small functions a lot, so it's
   for finding out which functions matter, not for the exact times.

Run with: uv run python experiments/11_where_the_time_goes/measure.py   (with nothing else running)
"""
import cProfile
import pstats
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from alphazero_go.game.gorules import GameState
from alphazero_go.network.network import load_network
from alphazero_go.search import network_search
from alphazero_go.training.self_play import choose_move

NETWORK = Path(__file__).parents[1] / "08_eight_versions/runs/eight_versions/0020.pt"
SIMULATIONS = 100
GAMES = 4
REPEATS = 7


class Stopwatch:
    """Times the functions it wraps. Inside a timed function no other one is timed, so the
    parts never overlap: play() counts as "legal moves" when legal_moves() calls it."""

    def __init__(self):
        self.seconds = defaultdict(float)
        self.running = False

    def wrap(self, name, function):
        def timed(*args, **kwargs):
            if self.running:
                return function(*args, **kwargs)
            self.running = True
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.seconds[name] += time.perf_counter() - start
                self.running = False
        return timed


def play_games(evaluate) -> tuple[list[GameState], list[network_search.Node]]:
    """The positions of a few games, and the search tree of each one."""
    positions, roots = [], []
    for game in range(GAMES):
        rng = random.Random(game)
        state, moves_played = GameState.new_game(5, 24.5), 0
        while not state.is_over():
            root = network_search.search(state, SIMULATIONS, evaluate)
            positions.append(state)
            roots.append(root)
            state = state.play(choose_move(root, moves_played, rng))
            moves_played += 1
    return positions, roots


def count_boards(root: network_search.Node) -> tuple[int, int]:
    """(boards created, boards visited at least once), without the root."""
    created = visited = 0
    to_visit = list(root.children.values())
    while to_visit:
        node = to_visit.pop()
        created += 1
        visited += node.visits > 0
        to_visit += node.children.values()
    return created, visited


def search_all(positions: list[GameState], evaluate) -> float:
    start = time.perf_counter()
    for state in positions:
        network_search.search(state, SIMULATIONS, evaluate)
    return time.perf_counter() - start


def search_with_stopwatch(positions: list[GameState], network) -> dict[str, float]:
    """Milliseconds per move that each part takes."""
    watch = Stopwatch()
    originals = (GameState.legal_moves, GameState.play, network_search.select_child, network_search.encode)
    GameState.legal_moves = watch.wrap("rules: find the legal moves", originals[0])
    GameState.play = watch.wrap("rules: create the next boards", originals[1])
    network_search.select_child = watch.wrap("search: choose where to go (PUCT)", originals[2])
    network_search.encode = watch.wrap("network: prepare its input", originals[3])
    try:
        evaluate = network_search.make_network_evaluator(watch.wrap("network: the layers", network))
        total = search_all(positions, evaluate)
    finally:
        (GameState.legal_moves, GameState.play,
         network_search.select_child, network_search.encode) = originals
    watch.seconds["everything else"] = total - sum(watch.seconds.values())
    return {name: 1000 * seconds / len(positions) for name, seconds in watch.seconds.items()}


def describe(times: list[float]) -> str:
    return f"{median(times):5.1f} ({min(times):.1f} to {max(times):.1f})"


def main() -> None:
    torch.set_num_threads(1)
    network = load_network(NETWORK)
    evaluate = network_search.make_network_evaluator(network)
    positions, roots = play_games(evaluate)
    moves = len(positions)
    created, visited = (sum(column) / moves for column in zip(*map(count_boards, roots)))
    print(f"{moves} positions, {SIMULATIONS} simulations each")
    print(f"boards stored per move: {created:.0f}, visited: {visited:.0f}")

    # The laptop's speed changes from one second to the next, so the two kinds of run alternate.
    plain, watched = [], []
    for _ in range(REPEATS):
        plain.append(1000 * search_all(positions, evaluate) / moves)
        watched.append(search_with_stopwatch(positions, network))
    print(f"\nwithout any stopwatch: {describe(plain)} ms per move")
    print(f"with the stopwatch:    {describe([sum(parts.values()) for parts in watched])} ms per move")
    for name in sorted(watched[0], key=lambda name: -median(parts[name] for parts in watched)):
        share = median(parts[name] / sum(parts.values()) for parts in watched)
        print(f"  {name:35} {describe([parts[name] for parts in watched])} ms  {share:4.0%}")

    print("\nThe empty board only (the most legal moves):")
    empty = [GameState.new_game(5, 24.5)] * 10
    print(f"  {describe([1000 * search_all(empty, evaluate) / len(empty) for _ in range(REPEATS)])} ms per move")

    profiler = cProfile.Profile()
    profiler.runcall(search_all, positions, evaluate)
    print("\nThe profiler (time inside each function itself):")
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(14)


if __name__ == "__main__":
    main()
