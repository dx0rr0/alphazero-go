"""Which exploration constant c makes MCTS strongest? See README.md for the results.

Run with: uv run python experiments/04_exploration_c/run.py
"""
from alphazero_go.evaluation.match import Settings, play_match


def main() -> None:
    # (simulations for both players, challenger's c, seed). The baseline always has c = 1.4.
    matches = [(100, 0.3, 0),
               (100, 0.7, 0), (100, 0.7, 1),
               (400, 0.7, 1), (400, 0.7, 2)]
    for simulations, exploration, seed in matches:
        baseline = Settings(simulations, exploration=1.4, rollout="A")
        challenger = baseline._replace(exploration=exploration)
        print(play_match(challenger, baseline, games=100, seed=seed), flush=True)


if __name__ == "__main__":
    main()
