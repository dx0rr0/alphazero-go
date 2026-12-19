"""How much stronger does more thinking make MCTS? See README.md for the results.

Run with: uv run python experiments/03_scaling/run.py
"""
from alphazero_go.evaluation.match import Settings, play_match


def main() -> None:
    baseline = Settings(100, exploration=1.4, rollout="A")
    for simulations in (200, 400):
        challenger = baseline._replace(simulations=simulations)
        print(play_match(challenger, baseline, games=100), flush=True)


if __name__ == "__main__":
    main()
