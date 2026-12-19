"""How long does one call to the network take? All sizes take turns, so a slow moment of the
laptop hits them equally. One thread, untrained weights (training doesn't change the speed).

Run with: uv run python experiments/06_network_size/latency.py
"""
import random
import statistics
import time

import torch

from alphazero_go.game.gorules import GameState
from alphazero_go.network.network import PolicyValueNet, encode
from alphazero_go.players.players import make_random_player
from alphazero_go.search.mcts import search

SIZES = [(filters, layers) for filters in (4, 16, 32) for layers in (2, 3, 4)]
ROUNDS = 1000


def main() -> None:
    torch.set_num_threads(1)
    empty = GameState.new_game(5)
    networks = {size: PolicyValueNet(*size) for size in SIZES}
    for positions in (1, 64):
        inputs = encode([empty] * positions)
        times = {size: [] for size in SIZES}
        with torch.inference_mode():
            for _ in range(ROUNDS):
                for size, network in networks.items():
                    start = time.perf_counter()
                    network(*inputs)
                    times[size].append(time.perf_counter() - start)
        print(f"{positions} position(s) per call, median milliseconds per position")
        for (filters, layers), seconds in times.items():
            print(f"  {filters:2} filters, {layers} layers: "
                  f"{1000 * statistics.median(seconds) / positions:.4f}")

    rng = random.Random(0)
    start = time.perf_counter()
    for _ in range(20):
        search(empty, 100, make_random_player(rng), rng)
    print(f"plain MCTS, 100 simulations, one move: {1000 * (time.perf_counter() - start) / 20:.0f} ms")


if __name__ == "__main__":
    main()
