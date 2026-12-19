"""Random against random: who wins at each komi? See README.md for the results.

Run with: uv run python experiments/01_random_vs_random/run.py
"""
import argparse
import random
import statistics
import time

from alphazero_go.game.gorules import BLACK, WHITE
from alphazero_go.players.players import make_random_player, play_game


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--komi", type=float, nargs="+", default=[24.5, 0.5])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for komi in args.komi:
        play_games(args.games, args.size, komi, args.seed)


def play_games(games: int, size: int, komi: float, seed: int) -> None:
    rng = random.Random(seed)
    player = make_random_player(rng)  # the same random player plays both sides

    wins = {BLACK: 0, WHITE: 0}
    game_lengths = []
    board_differences = []  # black - white on the board, before komi
    start = time.perf_counter()
    for _ in range(games):
        final_state, moves_played = play_game(player, player, size, komi)
        wins[final_state.winner()] += 1
        game_lengths.append(moves_played)
        board_differences.append(final_state.score() + komi)
    seconds = time.perf_counter() - start

    print(f"{games} games, {size}x{size}, komi {komi}")
    print(f"White wins: {100 * wins[WHITE] / games:.1f}%   "
          f"Black wins: {100 * wins[BLACK] / games:.1f}%")
    print(f"Board difference (black - white, before komi): "
          f"mean {statistics.mean(board_differences):+.1f}, "
          f"min {min(board_differences):+.0f}, max {max(board_differences):+.0f}")
    print(f"Game length in moves: mean {statistics.mean(game_lengths):.0f}, "
          f"min {min(game_lengths)}, max {max(game_lengths)}")
    print(f"Speed: {games / seconds:.1f} games/s, "
          f"{sum(game_lengths) / seconds:.0f} moves/s")


if __name__ == "__main__":
    main()
