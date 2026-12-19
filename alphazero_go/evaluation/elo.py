"""Elo: one number per player, worked out from games between many players.

A difference of 100 points means winning about 64% of the games, 200 about 76%, 400 about 91%.
Only differences mean something, so one player (the anchor) is fixed at 0.
"""
import math
import random
import time
from functools import lru_cache
from typing import Callable, NamedTuple

import numpy as np
import torch

from alphazero_go.game.gorules import BLACK, GameState
from alphazero_go.network.network import load_network
from alphazero_go.players.players import make_random_player
from alphazero_go.search import fast_search, mcts, network_search
from alphazero_go.training.self_play import choose_move

PLAIN_MCTS = "plain MCTS"
POINTS = 400 / math.log(10)  # Elo points per unit of log-odds


class Rating(NamedTuple):
    elo: float
    error: float  # standard error of the difference with the anchor


def win_chance(elo_difference: float) -> float:
    return 1 / (1 + math.exp(-elo_difference / POINTS))


def fit_elo(results: dict[tuple[str, str], tuple[int, int]], anchor: str) -> dict[str, Rating]:
    """The ratings that best explain all the results at once.

    results: (first, second) -> (wins of the first, games). The players must be connected
    through their games. Half a win is added to each side of every pair, because a player that
    won every game would otherwise be infinitely better.
    """
    names = sorted({name for pair in results for name in pair})
    number = {name: i for i, name in enumerate(names)}
    strength = np.zeros(len(names))
    free = [i for i in range(len(names)) if i != number[anchor]]
    for _ in range(100):
        slope = np.zeros(len(names))
        information = np.zeros((len(names), len(names)))
        for (first, second), (wins, games) in results.items():
            i, j = number[first], number[second]
            expected = 1 / (1 + math.exp(strength[j] - strength[i]))
            surprise = (wins + 0.5) - (games + 1) * expected
            slope[i] += surprise
            slope[j] -= surprise
            weight = (games + 1) * expected * (1 - expected)
            information[[i, j], [i, j]] += weight
            information[[i, j], [j, i]] -= weight
        step = np.linalg.solve(information[np.ix_(free, free)], slope[free])
        strength[free] += np.clip(step, -1, 1)  # small steps, so it can't overshoot
        if abs(step).max() < 1e-9:
            break
    errors = np.zeros(len(names))
    errors[free] = np.sqrt(np.diag(np.linalg.inv(information[np.ix_(free, free)])))
    return {name: Rating(POINTS * strength[i], POINTS * errors[i]) for name, i in number.items()}


def think_for(seconds: float, simulate: Callable[[], None]) -> int:
    """Run simulations until the time is up. Returns how many there were (at least 2, because
    the first one only looks at the current position)."""
    end = time.perf_counter() + seconds
    count = 0
    while count < 2 or time.perf_counter() < end:
        simulate()
        count += 1
    return count


class Entrant(NamedTuple):
    """A player of the ratings."""
    search: str  # "fast", "readable" (network_search.py) or "plain" (no network)
    network: str | None = None  # its file


def new_thinker(entrant: Entrant, size: int, seconds: float, rng: random.Random):
    """Returns a function that thinks about a position: state -> (root of its tree, simulations).
    A new one for every game, so that nobody remembers positions from earlier games."""
    if entrant.search == "plain":
        rollout_player = make_random_player(rng)
        new_root, simulate = mcts.Node, lambda root: mcts.run_simulation(root, rollout_player, rng)
    elif entrant.search == "readable":
        evaluate = network_search.make_network_evaluator(load_once(entrant.network))
        new_root = lambda state: network_search.Node(state, probability=1.0)
        simulate = lambda root: network_search.run_simulation(root, evaluate)
    elif entrant.search == "fast":
        fast_evaluate = fast_search.make_fast_evaluator(load_once(entrant.network), size)
        new_root = fast_search.start
        simulate = lambda root: fast_search.run_simulation(root, fast_evaluate)
    else:
        raise ValueError(f"unknown search: {entrant.search}")

    def think(state: GameState):
        root = new_root(state)
        return root, think_for(seconds, lambda: simulate(root))
    return think


load_once = lru_cache(load_network)


class TimedGame(NamedTuple):
    black: str  # names of the players
    white: str
    black_won: bool
    simulations: tuple[float, float]  # average per move, for Black and for White


def play_timed_game(job: tuple[str, str, str], entrants: dict[str, Entrant], seconds: float,
                    size: int = 5, komi: float = 24.5) -> TimedGame:
    """One game where both players think the same time per move. The first moves are drawn in
    proportion to their visits, so the games are different. job: Black, White, random seed."""
    torch.set_num_threads(1)  # there is already one game on every core
    black, white, seed = job
    rng = random.Random(seed)
    thinkers = [new_thinker(entrants[name], size, seconds, rng) for name in (black, white)]
    state = GameState.new_game(size, komi)
    counts = ([], [])
    moves_played = 0
    while not state.is_over():
        root, simulations = thinkers[moves_played % 2](state)
        counts[moves_played % 2].append(simulations)
        state = state.play(choose_move(root, moves_played, rng))
        moves_played += 1
    averages = tuple(sum(side) / len(side) for side in counts)
    return TimedGame(black, white, state.winner() == BLACK, averages)
