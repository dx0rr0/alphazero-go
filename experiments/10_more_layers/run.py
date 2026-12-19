"""Can a bigger network take over? New networks with 2 and 4 layers study the same cards, the last
10 iterations of experiment 8's self-play, and then play each other and the network that made them.

Run after experiment 9 (it saves the games), with: uv run python experiments/10_more_layers/run.py
"""
import argparse
import pickle
import time
from pathlib import Path

import torch

from alphazero_go.evaluation.direct import play_direct_match
from alphazero_go.game.gorules import BLACK, Board, GameState
from alphazero_go.network.network import PolicyValueNet, encode, save_network
from alphazero_go.training.study import eight_versions, measure, study, to_batch

EXPERIMENTS = Path(__file__).parents[1]
GAMES = EXPERIMENTS / "09_two_eyes" / "games.pkl"
TEACHER = EXPERIMENTS / "08_eight_versions" / "runs" / "eight_versions" / "0020.pt"
RUNS = Path(__file__).parent / "runs"
LAYERS, SEEDS = [2, 4], [0, 1]
GAMES_PER_ITERATION, VALIDATION_GAMES = 40, 4  # as in the training loop

# Experiment 9: White is safe, with eyes at D2 and E1, so the right value is -1.
TWO_EYES = GameState(Board.from_diagram("""
    5  . . X . .
    4  . X . X .
    3  . . X O O
    2  . X O . O
    1  . . O O ."""), BLACK, komi=24.5)


def load_cards() -> tuple[dict, dict]:
    """The cards to study and, from whole games kept apart, the ones for validation."""
    games, iterations = pickle.loads(GAMES.read_bytes())
    studied, apart = [], []
    for number, (game, iteration) in enumerate(zip(games, iterations)):
        if iteration > max(iterations) - 10:
            (apart if number % GAMES_PER_ITERATION < VALIDATION_GAMES else studied).extend(game)
    return to_batch(studied), to_batch(apart)


def train_student(layers: int, seed: int, steps: int, studied: dict, apart: dict,
                  with_versions: bool = True) -> Path:
    torch.manual_seed(seed)
    network = PolicyValueNet(layers=layers)
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-3)
    generator = torch.Generator().manual_seed(seed)
    to_study = eight_versions(studied) if with_versions else studied
    seconds = 0.0
    for part in range(1, 5):
        start = time.perf_counter()
        study(network, optimizer, to_study, steps // 4, 256, generator)
        seconds += time.perf_counter() - start
        (policy, value), (new_policy, new_value) = measure(network, studied), measure(network, apart)
        print(f"  {layers} layers, seed {seed}, {part * (steps // 4)} steps, {seconds:.0f} s: "
              f"policy {policy:.3f} / {new_policy:.3f}, value {value:.3f} / {new_value:.3f}", flush=True)
    with torch.inference_mode():
        print(f"  two eyes: value {network(*encode([TWO_EYES]))[1].item():+.2f}", flush=True)
    path = RUNS / f"{layers}_layers_{seed}{'' if with_versions else '_one_version'}.pt"
    save_network(network, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000, help="as many as experiment 8 did in total")
    parser.add_argument("--games", type=int, default=200, help="per match")
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)

    studied, apart = load_cards()
    print(f"{len(studied['winner'])} cards to study (x8), {len(apart['winner'])} for validation")
    print("errors: studied / kept apart")
    students = {(layers, seed): train_student(layers, seed, args.steps, studied, apart)
                for seed in SEEDS for layers in LAYERS}
    for seed in SEEDS:
        print(f"4 layers vs 2 layers, seed {seed}:",
              play_direct_match(students[4, seed], students[2, seed], args.games), flush=True)
    for (layers, seed), path in students.items():
        print(f"{layers} layers, seed {seed}, vs the network that made the cards:",
              play_direct_match(path, TEACHER, args.games), flush=True)


if __name__ == "__main__":
    main()
