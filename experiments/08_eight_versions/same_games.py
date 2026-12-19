"""The same comparison as run.py, but after the same number of self-play games instead of the
same minutes, because the laptop wasn't equally fast in both runs. Run it after run.py.

Run with: uv run python experiments/08_eight_versions/same_games.py
"""
from alphazero_go.evaluation.direct import play_direct_match
from run import WITH, WITHOUT

ITERATIONS = [3, 6, 13, 20]  # of 40 games each


def main() -> None:
    for iteration in ITERATIONS:
        file = f"{iteration:04}.pt"
        print(f"after {40 * iteration} games, with beats without:",
              play_direct_match(WITH / file, WITHOUT / file), flush=True)


if __name__ == "__main__":
    main()
