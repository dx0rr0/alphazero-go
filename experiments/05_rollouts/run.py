"""Do smarter random games make MCTS stronger? See README.md for the results.

Run with: uv run python experiments/05_rollouts/run.py
"""
from alphazero_go.evaluation.match import Settings, play_match


def main() -> None:
    baseline = Settings(100, exploration=1.4, rollout="A")
    print(play_match(baseline._replace(rollout="C"), baseline, games=100), flush=True)


if __name__ == "__main__":
    main()
