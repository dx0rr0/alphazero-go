"""Play a match between any two players.

A player is 'random' or MCTS settings: simulations,exploration,rollout. Rollouts: A = random,
B = never pass unless forced, C = B and never fill your own eye. A trained network is
network.pt,simulations.

Run with: uv run python scripts/match.py 400,0.7,A 100,0.7,A --games 100
"""
import argparse

from alphazero_go.evaluation.match import parse_settings, play_match


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=parse_settings)
    parser.add_argument("second", type=parse_settings)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--komi", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error("--games must be even, so each player gets each colour equally often")
    print(play_match(**vars(args)))


if __name__ == "__main__":
    main()
