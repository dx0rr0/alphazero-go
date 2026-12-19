"""The two final networks: against each other, and against a much stronger plain MCTS.

Run after run.py, with: uv run python experiments/07_first_training/final_nets.py
"""
from pathlib import Path

from alphazero_go.evaluation.direct import play_direct_match
from alphazero_go.evaluation.match import NetworkSettings, Settings, play_match

RUNS = Path(__file__).parent / "runs"
SIMULATIONS = 100  # for both networks, however they were trained


def final_network(simulations: int) -> Path:
    return max((RUNS / f"{simulations}_simulations").glob("*.pt"))


def main() -> None:
    print("trained with 50 vs trained with 100:",
          play_direct_match(final_network(50), final_network(100), 200, SIMULATIONS), flush=True)
    for simulations in (50, 100):
        network = NetworkSettings(str(final_network(simulations)), SIMULATIONS)
        print(play_match(network, Settings(1600), games=40, komi=24.5), flush=True)


if __name__ == "__main__":
    main()
