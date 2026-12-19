"""How much faster is the fast search, and does it still choose the same moves?

Run with: uv run python experiments/11_where_the_time_goes/faster.py   (with nothing else running)
"""
import time
from pathlib import Path
from statistics import median

import torch

from alphazero_go.game.fast_rules import FastState
from alphazero_go.network.network import load_network
from alphazero_go.search import fast_search, network_search
from measure import GAMES, NETWORK, REPEATS, SIMULATIONS, describe, play_games

FOUR_LAYERS = Path(__file__).parents[1] / "10_more_layers/runs/4_layers_0.pt"


def milliseconds(search, positions, evaluators) -> float:
    """Per move, with one evaluator for each position."""
    start = time.perf_counter()
    for position, evaluate in zip(positions, evaluators):
        search(position, SIMULATIONS, evaluate)
    return 1000 * (time.perf_counter() - start) / len(positions)


def main() -> None:
    torch.set_num_threads(1)
    for path in (NETWORK, FOUR_LAYERS):
        network = load_network(path)
        readable = network_search.make_network_evaluator(network)
        positions, readable_roots = play_games(readable)
        fast_positions = [FastState.from_state(position) for position in positions]

        def new_evaluators(count: int) -> list:
            return [fast_search.make_fast_evaluator(network, 5) for _ in range(count)]

        same_visits = same_move = 0
        for position, readable_root in zip(fast_positions, readable_roots):
            root = fast_search.search(position, SIMULATIONS, new_evaluators(1)[0])
            fast, slow = ({move: child.visits for move, child in tree.children.items()}
                          for tree in (root, readable_root))
            same_visits += fast == slow
            same_move += max(fast, key=fast.get) == max(slow, key=slow.get)

        times = {"readable": [], "fast, every move from scratch": [], "fast, remembering the game": []}
        for _ in range(REPEATS):
            times["readable"].append(
                milliseconds(network_search.search, positions, [readable] * len(positions)))
            times["fast, every move from scratch"].append(
                milliseconds(fast_search.search, fast_positions, new_evaluators(len(positions))))
            times["fast, remembering the game"].append(
                milliseconds(fast_search.search, fast_positions, new_evaluators(1) * len(positions)))
        print(f"\n{network.layers} layers: {len(positions)} positions of {GAMES} games, {SIMULATIONS} simulations")
        print(f"same visits in {same_visits}, same move in {same_move}")
        for name, values in times.items():
            print(f"  {name:30} {describe(values)} ms, {median(times['readable']) / median(values):4.1f}x")


if __name__ == "__main__":
    main()
