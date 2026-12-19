"""A match between two networks."""
import random
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import torch

from alphazero_go.game.gorules import BLACK, GameState
from alphazero_go.network.network import load_network
from alphazero_go.search.fast_search import make_fast_evaluator, search, start
from alphazero_go.training.self_play import choose_move


class DirectResult(NamedTuple):
    wins: int  # of the first network
    wins_as_black: int
    games: int
    different_games: int

    def __str__(self) -> str:
        half = self.games // 2
        return (f"{self.wins}/{self.games}, as Black {self.wins_as_black}/{half}, "
                f"as White {self.wins - self.wins_as_black}/{half}; {self.different_games} different games")


def play_one(game_number: int, first: Path, second: Path, simulations: tuple[int, int]) -> tuple[bool, tuple]:
    """One game, with the first moves drawn in proportion to their visits. Without that,
    two networks would repeat the same game. The first network is Black in even games."""
    torch.set_num_threads(1)  # one game on every core
    rng = random.Random(f"direct-{game_number}")
    players = [(make_fast_evaluator(load_network(path), 5), count)
               for path, count in zip((first, second), simulations)]
    first_is_black = game_number % 2 == 0
    if not first_is_black:
        players.reverse()
    state, moves = start(GameState.new_game(5, 24.5)).state, []
    while not state.is_over():
        evaluate, count = players[len(moves) % 2]
        root = search(state, count, evaluate)
        moves.append(choose_move(root, len(moves), rng))
        state = state.play(moves[-1])
    return (state.winner() == BLACK) == first_is_black, tuple(moves)


def play_direct_match(first: Path, second: Path, games: int = 200, simulations: int = 100,
                      second_simulations: int | None = None, processes: int = 8) -> DirectResult:
    """Both networks use the same simulations per move, unless second_simulations is given."""
    both = (simulations, second_simulations or simulations)
    with Pool(processes) as pool:
        results = pool.map(partial(play_one, first=first, second=second, simulations=both),
                           range(games), chunksize=1)
    won = [first_won for first_won, _ in results]
    return DirectResult(sum(won), sum(won[0::2]), games, len({moves for _, moves in results}))
