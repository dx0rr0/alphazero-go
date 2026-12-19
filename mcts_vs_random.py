"""Match: MCTS against the random player, half the games with each colour.

Run with: uv run python mcts_vs_random.py --games 100 --simulations 100 --komi 0.5
"""
import argparse
import math
import random
import time
from functools import partial
from multiprocessing import Pool

from gorules import BLACK, WHITE
from mcts import make_mcts_player
from players import make_random_player, play_game


def mcts_wins_game(game_number: int, size: int, komi: float, simulations: int, seed: int) -> bool:
    """Play one game. MCTS is Black in even-numbered games and White in odd ones."""
    rng = random.Random(f"{seed}-{game_number}")  # every game has its own random numbers
    random_player = make_random_player(rng)
    mcts_player = make_mcts_player(simulations, random_player, rng)
    if game_number % 2 == 0:
        final_state, _ = play_game(mcts_player, random_player, size, komi)
        return final_state.winner() == BLACK
    final_state, _ = play_game(random_player, mcts_player, size, komi)
    return final_state.winner() == WHITE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--komi", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error("--games must be even, so MCTS gets each colour equally often")

    play_one = partial(mcts_wins_game, size=args.size, komi=args.komi,
                       simulations=args.simulations, seed=args.seed)
    start = time.perf_counter()
    with Pool(args.processes) as pool:
        results = pool.map(play_one, range(args.games), chunksize=1)
    seconds = time.perf_counter() - start

    win_rate = sum(results) / args.games
    standard_error = math.sqrt(win_rate * (1 - win_rate) / args.games)
    print(f"{args.games} games, {args.size}x{args.size}, komi {args.komi}, "
          f"{args.simulations} simulations per move")
    print(f"MCTS wins: {100 * win_rate:.1f}% (standard error {100 * standard_error:.1f})")
    print(f"  as Black: {sum(results[0::2])}/{args.games // 2}   "
          f"as White: {sum(results[1::2])}/{args.games // 2}")
    print(f"Time: {seconds:.0f} s")


if __name__ == "__main__":
    main()
