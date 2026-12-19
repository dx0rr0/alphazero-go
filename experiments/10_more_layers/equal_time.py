"""4 layers against 2 layers with the same thinking time, instead of the same simulations.

Run after run.py, with: uv run python experiments/10_more_layers/equal_time.py [--only-time]
"""
import argparse
import pickle
import random
import time

import torch

from alphazero_go.evaluation.direct import play_direct_match
from alphazero_go.network.network import load_network
from alphazero_go.search.network_search import make_network_evaluator, search
from run import GAMES, LAYERS, RUNS, SEEDS

SIMULATIONS = 100  # of the 4-layer network


def seconds_per_move(layers: int, states: list) -> float:
    evaluate = make_network_evaluator(load_network(RUNS / f"{layers}_layers_0.pt"))
    start = time.perf_counter()
    for state in states:
        search(state, SIMULATIONS, evaluate)
    return (time.perf_counter() - start) / len(states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-time", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    games, _ = pickle.loads(GAMES.read_bytes())
    states = [card.state for card in random.Random(0).sample([card for game in games[-400:] for card in game], 60)]
    seconds_per_move(2, states[:10])  # warm up
    ratios = []
    for _ in range(5):  # in turns, so a slow moment of the laptop affects both
        two, four = (seconds_per_move(layers, states) for layers in LAYERS)
        ratios.append(four / two)
        print(f"2 layers {1000 * two:.1f} ms per move, 4 layers {1000 * four:.1f} ms: {four / two:.2f} times", flush=True)
    more = round(SIMULATIONS * sorted(ratios)[2])
    print(f"in the time 4 layers does {SIMULATIONS} simulations, 2 layers does about {more}", flush=True)
    if args.only_time:
        return
    for seed in SEEDS:
        print(f"4 layers ({SIMULATIONS}) vs 2 layers ({more}), seed {seed}:",
              play_direct_match(RUNS / f"4_layers_{seed}.pt", RUNS / f"2_layers_{seed}.pt", 200,
                                SIMULATIONS, more), flush=True)


if __name__ == "__main__":
    main()
