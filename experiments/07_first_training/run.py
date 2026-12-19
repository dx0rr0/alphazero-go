"""Training from zero by self-play: 50 or 100 simulations per move, with the same training time.

Run with: uv run python experiments/07_first_training/run.py --minutes 5
"""
import argparse
import json
import time
from pathlib import Path

from alphazero_go.evaluation.match import NetworkSettings, Settings, play_match
from alphazero_go.training.loop import TrainingSettings, train
from plot import plot_everything

SIMULATIONS = [50, 100]
CHECKPOINTS = [0, 1 / 8, 1 / 4, 1 / 2, 1]  # share of the training time
OPPONENT = Settings(100)  # plain MCTS
MATCH_SIMULATIONS = 100  # for both players, however the network was trained
MATCH_GAMES = 100


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=5, help="training time of each option")
    parser.add_argument("--games", type=int, default=MATCH_GAMES, help="per checkpoint match")
    parser.add_argument("--folder", type=Path, default=Path(__file__).parent / "runs")
    args = parser.parse_args()

    results = {}
    for simulations in SIMULATIONS:
        folder = args.folder / f"{simulations}_simulations"
        start = time.perf_counter()
        log = train(TrainingSettings(minutes=args.minutes, simulations=simulations), folder)
        print(f"{simulations} simulations: {len(log)} iterations, {log[-1]['games']} games, "
              f"{sum(entry['cards'] for entry in log)} cards, {log[-1]['minutes']:.1f} min "
              f"({log[-1]['minutes_playing']:.1f} playing), {time.perf_counter() - start:.0f} s in all",
              flush=True)

        # The matches don't count as training time.
        start = time.perf_counter()
        matches = []
        for share in CHECKPOINTS:
            iteration = sum(entry["minutes"] < share * args.minutes for entry in log) + 1 if share else 0
            iteration = min(iteration, len(log))
            if matches and matches[-1]["iteration"] == iteration:
                continue  # a short run can have two checkpoints in the same iteration
            network = NetworkSettings(str(folder / f"{iteration:04}.pt"), MATCH_SIMULATIONS)
            match = play_match(network, OPPONENT, games=args.games, komi=24.5)
            matches.append({"iteration": iteration,
                            "minutes": log[iteration - 1]["minutes"] if iteration else 0,
                            "games": args.games, "wins": match.wins, "wins_as_black": match.wins_as_black})
            print(f"  iteration {iteration:3}, {matches[-1]['minutes']:.2f} min: wins {match.wins}/{args.games}, "
                  f"as Black {match.wins_as_black}/{args.games // 2}", flush=True)
        print(f"  matches took {time.perf_counter() - start:.0f} s", flush=True)
        results[simulations] = {"log": log, "matches": matches}
    (args.folder / "results.json").write_text(json.dumps(results, indent=1))
    plot_everything(args.folder)


if __name__ == "__main__":
    main()
