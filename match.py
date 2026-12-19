"""Match between two MCTS players with different settings, half the games with each colour.

A player is written as simulations,exploration,rollout. Rollouts: A = random,
B = never pass unless forced, C = B and never fill your own eye.

Run with: uv run python match.py 400,1.4,A 100,1.4,A --games 100
"""
import argparse
import math
import random
import time
from functools import partial
from multiprocessing import Pool
from typing import NamedTuple

from gorules import BLACK, WHITE
from mcts import make_mcts_player
from players import (Player, make_eye_player, make_no_pass_player, make_random_player,
                     play_game)

ROLLOUTS = {"A": make_random_player, "B": make_no_pass_player, "C": make_eye_player}


class Settings(NamedTuple):
    simulations: int
    exploration: float
    rollout: str


def parse_settings(text: str) -> Settings:
    simulations, exploration, rollout = text.split(",")
    if rollout not in ROLLOUTS:
        raise ValueError(f"unknown rollout {rollout}")
    return Settings(int(simulations), float(exploration), rollout)


class TimedPlayer:
    """Wraps a player and measures how long it thinks."""

    def __init__(self, player: Player):
        self.player = player
        self.seconds = 0.0
        self.moves = 0

    def __call__(self, state):
        start = time.perf_counter()
        move = self.player(state)
        self.seconds += time.perf_counter() - start
        self.moves += 1
        return move


def build_player(settings: Settings, rng: random.Random) -> TimedPlayer:
    rollout_player = ROLLOUTS[settings.rollout](rng)
    return TimedPlayer(make_mcts_player(settings.simulations, rollout_player, rng,
                                        settings.exploration))


def play_one(game_number: int, first: Settings, second: Settings,
             size: int, komi: float, seed: int) -> tuple[bool, float, int, float, int]:
    """One game: did the first player win, and each player's thinking time and moves."""
    rng = random.Random(f"{seed}-{game_number}")
    first_player, second_player = build_player(first, rng), build_player(second, rng)
    if game_number % 2 == 0:
        final_state, _ = play_game(first_player, second_player, size, komi)
        first_won = final_state.winner() == BLACK
    else:
        final_state, _ = play_game(second_player, first_player, size, komi)
        first_won = final_state.winner() == WHITE
    return (first_won, first_player.seconds, first_player.moves,
            second_player.seconds, second_player.moves)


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

    start = time.perf_counter()
    with Pool(args.processes) as pool:
        games = pool.map(partial(play_one, first=args.first, second=args.second, size=args.size,
                                 komi=args.komi, seed=args.seed),
                         range(args.games), chunksize=1)
    seconds = time.perf_counter() - start

    wins = [game[0] for game in games]
    win_rate = sum(wins) / args.games
    standard_error = math.sqrt(win_rate * (1 - win_rate) / args.games)
    first_think = sum(game[1] for game in games) / sum(game[2] for game in games)
    second_think = sum(game[3] for game in games) / sum(game[4] for game in games)
    print(f"{tuple(args.first)} vs {tuple(args.second)}: "
          f"first wins {100 * win_rate:.0f}% (standard error {100 * standard_error:.1f}), "
          f"as Black {sum(wins[0::2])}/{args.games // 2}, "
          f"as White {sum(wins[1::2])}/{args.games // 2}; "
          f"seconds per move {first_think:.3f} vs {second_think:.3f}; "
          f"match took {seconds:.0f} s")


if __name__ == "__main__":
    main()
