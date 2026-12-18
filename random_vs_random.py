"""Play many random-vs-random games and count who wins.

Run with: uv run python random_vs_random.py --games 1000 --komi 24.5
"""
import argparse
import random
import statistics
import time

from gorules import BLACK, WHITE
from players import make_random_player, play_game


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--komi", type=float, default=24.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    player = make_random_player(rng)  # the same random player plays both sides

    wins = {BLACK: 0, WHITE: 0}
    game_lengths = []
    board_differences = []  # black - white on the board, before komi
    start = time.perf_counter()
    for _ in range(args.games):
        final_state, moves_played = play_game(player, player, args.size, args.komi)
        wins[final_state.winner()] += 1
        game_lengths.append(moves_played)
        board_differences.append(final_state.score() + args.komi)
    seconds = time.perf_counter() - start

    print(f"{args.games} games, {args.size}x{args.size}, komi {args.komi}")
    print(f"White wins: {100 * wins[WHITE] / args.games:.1f}%   "
          f"Black wins: {100 * wins[BLACK] / args.games:.1f}%")
    print(f"Board difference (black - white, before komi): "
          f"mean {statistics.mean(board_differences):+.1f}, "
          f"min {min(board_differences):+.0f}, max {max(board_differences):+.0f}")
    print(f"Game length in moves: mean {statistics.mean(game_lengths):.0f}, "
          f"min {min(game_lengths)}, max {max(game_lengths)}")
    print(f"Speed: {args.games / seconds:.1f} games/s, "
          f"{sum(game_lengths) / seconds:.0f} moves/s")


if __name__ == "__main__":
    main()
