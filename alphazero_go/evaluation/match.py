"""Matches between two players, half the games with each colour."""
import math
import random
import time
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from typing import NamedTuple

import torch

from alphazero_go.game.gorules import BLACK, WHITE
from alphazero_go.network.network import load_network
from alphazero_go.players.players import (Player, make_eye_player, make_no_pass_player,
                                          make_random_player, play_game)
from alphazero_go.search.mcts import EXPLORATION, make_mcts_player
from alphazero_go.search.fast_search import make_fast_player

# The random players that can finish MCTS's simulated games.
ROLLOUTS = {"A": make_random_player, "B": make_no_pass_player, "C": make_eye_player}


class Settings(NamedTuple):
    """An MCTS player. With 0 simulations there is no search: the rollout player plays directly."""
    simulations: int
    exploration: float = EXPLORATION
    rollout: str = "A"


RANDOM = Settings(simulations=0)


class NetworkSettings(NamedTuple):
    """A trained network, saved in a file, with its search."""
    path: str
    simulations: int


AnySettings = Settings | NetworkSettings


def parse_settings(text: str) -> AnySettings:
    """Read 'simulations,exploration,rollout', such as '400,0.7,A', 'random', or
    'network.pt,simulations' for a trained network."""
    if text == "random":
        return RANDOM
    if ".pt," in text:
        path, simulations = text.rsplit(",", 1)
        return NetworkSettings(path, int(simulations))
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


def build_player(settings: AnySettings, size: int, rng: random.Random) -> TimedPlayer:
    if isinstance(settings, NetworkSettings):
        torch.set_num_threads(1)  # a match already runs one game on every core
        return TimedPlayer(make_fast_player(load_network(settings.path), size, settings.simulations))
    player = ROLLOUTS[settings.rollout](rng)
    if settings.simulations > 0:
        player = make_mcts_player(settings.simulations, player, rng, settings.exploration)
    return TimedPlayer(player)


class GameResult(NamedTuple):
    first_won: bool
    first_seconds: float
    first_moves: int
    second_seconds: float
    second_moves: int


def play_one(game_number: int, first: AnySettings, second: AnySettings,
             size: int, komi: float, seed: int) -> GameResult:
    """One game. The first player is Black in even-numbered games and White in odd ones."""
    rng = random.Random(f"{seed}-{game_number}")  # every game has its own random numbers
    first_player, second_player = build_player(first, size, rng), build_player(second, size, rng)
    if game_number % 2 == 0:
        final_state, _ = play_game(first_player, second_player, size, komi)
        first_won = final_state.winner() == BLACK
    else:
        final_state, _ = play_game(second_player, first_player, size, komi)
        first_won = final_state.winner() == WHITE
    return GameResult(first_won, first_player.seconds, first_player.moves,
                      second_player.seconds, second_player.moves)


@dataclass
class MatchResult:
    first: AnySettings
    second: AnySettings
    games: list[GameResult]
    seconds: float

    @property
    def wins(self) -> int:
        return sum(game.first_won for game in self.games)

    @property
    def win_rate(self) -> float:
        return self.wins / len(self.games)

    @property
    def standard_error(self) -> float:
        return math.sqrt(self.win_rate * (1 - self.win_rate) / len(self.games))

    @property
    def wins_as_black(self) -> int:
        return sum(game.first_won for game in self.games[0::2])

    def __str__(self) -> str:
        per_color = len(self.games) // 2
        wins_as_black = self.wins_as_black
        first_think = (sum(game.first_seconds for game in self.games)
                       / sum(game.first_moves for game in self.games))
        second_think = (sum(game.second_seconds for game in self.games)
                        / sum(game.second_moves for game in self.games))
        return (f"{describe(self.first)} vs {describe(self.second)}: "
                f"first wins {self.wins}/{len(self.games)} = {100 * self.win_rate:.1f}% "
                f"(standard error {100 * self.standard_error:.1f}), "
                f"as Black {wins_as_black}/{per_color}, "
                f"as White {self.wins - wins_as_black}/{per_color}; "
                f"seconds per move {first_think:.3f} vs {second_think:.3f}; "
                f"match took {self.seconds:.0f} s")


def describe(settings: AnySettings) -> str:
    if isinstance(settings, NetworkSettings):
        return f"{settings.path},{settings.simulations}"
    if settings == RANDOM:
        return "random"
    return f"{settings.simulations},{settings.exploration},{settings.rollout}"


def play_match(first: AnySettings, second: AnySettings, games: int = 100, size: int = 5,
               komi: float = 0.5, seed: int = 0, processes: int = 8) -> MatchResult:
    if games < 2 or games % 2:
        raise ValueError("games must be even, so each player gets each colour equally often")
    play = partial(play_one, first=first, second=second, size=size, komi=komi, seed=seed)
    start = time.perf_counter()
    with Pool(processes) as pool:
        results = pool.map(play, range(games), chunksize=1)
    return MatchResult(first, second, results, time.perf_counter() - start)
