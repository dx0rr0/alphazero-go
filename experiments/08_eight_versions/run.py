"""Does studying every card in its 8 turned and mirrored versions help?

Trains from zero like experiment 7 (100 simulations), but with the 8 versions, and plays
against that experiment's network after the same minutes of training. Run experiment 7 first.

Run with: uv run python experiments/08_eight_versions/run.py
"""
import json
from pathlib import Path

import torch

from alphazero_go.evaluation.direct import play_direct_match
from alphazero_go.game.gorules import GameState
from alphazero_go.network.network import encode, load_network
from alphazero_go.training.loop import TrainingSettings, train

WITHOUT = Path(__file__).parents[1] / "07_first_training" / "runs" / "100_simulations"
WITH = Path(__file__).parent / "runs" / "eight_versions"
MINUTES = 5
CHECKPOINTS = [1 / 8, 1 / 4, 1 / 2, 1]  # share of the training time


def network_after(minutes: float, folder: Path, log: list[dict]) -> Path:
    """The first network that had trained for at least these minutes."""
    iteration = min(len(log), sum(entry["minutes"] < minutes for entry in log) + 1)
    return folder / f"{iteration:04}.pt"


def print_first_move(path: Path) -> None:
    with torch.inference_mode():
        scores, value = load_network(path)(*encode([GameState.new_game(5)]))
    for row in (100 * scores[0].softmax(dim=0))[:25].view(5, 5).tolist():
        print("   " + " ".join(f"{percentage:5.1f}" for percentage in row))
    print(f"   value {value.item():+.2f}", flush=True)


def main() -> None:
    log_without = json.loads((WITHOUT / "log.json").read_text())["log"]
    log_with = train(TrainingSettings(minutes=MINUTES, simulations=100, eight_versions=True), WITH)
    for name, log in [("without", log_without), ("with", log_with)]:
        print(f"{name}: {len(log)} iterations, {log[-1]['games']} games, {log[-1]['minutes']:.1f} min "
              f"({log[-1]['minutes_playing']:.1f} playing), last errors: "
              + ", ".join(f"{key} {log[-1][key]:.3f}" for key in
                          ("training_policy", "validation_policy", "training_value", "validation_value")), flush=True)
    for share in CHECKPOINTS:
        first = network_after(share * MINUTES, WITH, log_with)
        second = network_after(share * MINUTES, WITHOUT, log_without)
        print(f"after {share * MINUTES:.1f} min ({first.stem} vs {second.stem}), with beats without:",
              play_direct_match(first, second), flush=True)
    for name, folder in [("without", WITHOUT), ("with", WITH)]:
        print(f"first move, {name}:")
        print_first_move(max(folder.glob("*.pt")))


if __name__ == "__main__":
    main()
