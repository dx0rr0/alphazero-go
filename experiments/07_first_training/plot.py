"""Draws the plots from a finished run: progress.png, losses.png and first_move.png.

Run with: uv run python experiments/07_first_training/plot.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, without opening windows
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap

from alphazero_go.game.gorules import GameState
from alphazero_go.network.network import encode, load_network

BLUE, ORANGE = "#257de0", "#f47230"
INK, GRAY, GRID = "#191919", "#666666", "#e6e6e6"
WHITE_TO_BLUE = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE])
SMOOTHING = 5  # iterations averaged for the share of games White wins

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": GRAY, "text.color": INK,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 11})


def plot_progress(results: dict, folder: Path) -> None:
    figure, (wins, white) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for color, (simulations, result) in zip((BLUE, ORANGE), results.items()):
        label = f"{simulations} simulations in self-play"
        rates = [match["wins"] / match["games"] for match in result["matches"]]
        errors = [100 * math.sqrt(rate * (1 - rate) / match["games"])
                  for rate, match in zip(rates, result["matches"])]
        wins.errorbar([match["minutes"] for match in result["matches"]], [100 * rate for rate in rates],
                      errors, color=color, linewidth=2, marker="o", markersize=7, elinewidth=1, label=label)
        log = result["log"]
        smooth = [100 * sum(entry["white_wins"] for entry in log[max(0, i + 1 - SMOOTHING):i + 1])
                  / len(log[max(0, i + 1 - SMOOTHING):i + 1]) for i in range(len(log))]
        white.plot([entry["minutes"] for entry in log], smooth, color=color, linewidth=2, label=label)
    wins.set(title="Wins against plain MCTS (100 simulations), %")
    white.set(title=f"Self-play games White wins, % (average of {SMOOTHING} iterations)")
    for axis in (wins, white):
        axis.axhline(50, color=GRAY, linewidth=1, linestyle=":")
        axis.set(ylim=(0, 104), xlabel="minutes of training")
    figure.legend(*white.get_legend_handles_labels(), frameon=False, loc="outside lower left", ncols=2)
    figure.savefig(folder / "progress.png", dpi=130)
    plt.close(figure)


def plot_losses(results: dict, folder: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey="row", layout="constrained")
    for column, (simulations, result) in enumerate(results.items()):
        minutes = [entry["minutes"] for entry in result["log"]]
        for row, (head, title) in enumerate([("policy", "Policy error"), ("value", "Value error")]):
            axis = axes[row][column]
            for color, kind, label in [(BLUE, "training", "training: games it studies"),
                                       (ORANGE, "validation", "validation: games kept apart")]:
                axis.plot(minutes, [entry[f"{kind}_{head}"] for entry in result["log"]],
                          color=color, linewidth=2, label=label)
            axis.set(title=f"{title}, {simulations} simulations")
        axes[1][column].set_xlabel("minutes of training")
    for row_axes in axes:
        row_axes[0].set_ylim(bottom=0)  # only now, so the top leaves room for both columns
    axes[0][0].legend(frameon=False)
    figure.savefig(folder / "losses.png", dpi=130)
    plt.close(figure)


def plot_first_move(results: dict, folder: Path) -> None:
    """The policy head's percentages on the empty board, without search."""
    columns = max(len(result["matches"]) for result in results.values())
    figure, axes = plt.subplots(len(results), columns, figsize=(2.1 * columns, 2.6 * len(results)),
                                squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.set_visible(False)
    drawn = []
    for row_axes, (simulations, result) in zip(axes, results.items()):
        for axis, match in zip(row_axes, result["matches"]):
            network = load_network(folder / f"{simulations}_simulations" / f"{match['iteration']:04}.pt")
            with torch.inference_mode():
                scores, value = network(*encode([GameState.new_game(5)]))
            drawn.append((axis, simulations, match, 100 * scores[0].softmax(dim=0), value.item()))
    most = max(20, *(percentages.max().item() for _, _, _, percentages, _ in drawn))
    for axis, simulations, match, percentages, value in drawn:
        axis.set_visible(True)
        board = percentages[:25].view(5, 5)
        axis.imshow(board, cmap=WHITE_TO_BLUE, vmin=0, vmax=most)
        for row in range(5):
            for column in range(5):
                dark = board[row, column] > 0.6 * most
                axis.text(column, row, f"{board[row, column]:.0f}", ha="center", va="center",
                          fontsize=8, color="white" if dark else INK)
        axis.set_xticks(range(5), "ABCDE")
        axis.set_yticks(range(5), "54321")
        axis.tick_params(length=0, labelsize=8)
        axis.grid(False)
        axis.set_title(f"{simulations} sims, {match['minutes']:.1f} min\npass {percentages[25]:.0f}%, value {value:+.2f}",
                       fontsize=9)
    figure.suptitle("First move on the empty board: the policy head's percentages", x=0.01, ha="left", fontsize=11)
    figure.savefig(folder / "first_move.png", dpi=130)
    plt.close(figure)


def plot_everything(folder: Path) -> None:
    results = json.loads((folder / "results.json").read_text())
    plot_progress(results, folder)
    plot_losses(results, folder)
    plot_first_move(results, folder)


if __name__ == "__main__":
    plot_everything(Path(__file__).parent / "runs")
