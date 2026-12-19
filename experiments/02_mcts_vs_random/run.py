"""Does plain MCTS beat a random player? See README.md for the results.

Run with: uv run python experiments/02_mcts_vs_random/run.py
"""
from alphazero_go.evaluation.match import RANDOM, Settings, play_match


def main() -> None:
    for simulations in (10, 100):
        mcts = Settings(simulations, exploration=1.4, rollout="A")
        print(play_match(mcts, RANDOM, games=100), flush=True)


if __name__ == "__main__":
    main()
