"""Players and a game loop.

A player is any function that takes a GameState and returns a move (a point or PASS).
Step 2's MCTS player will have the same shape, so play_game works for both.
"""
import random
from typing import Callable

from gorules import GameState, Point

Player = Callable[[GameState], Point]


def make_random_player(rng: random.Random) -> Player:
    """Option A: uniform over all legal moves, PASS included."""
    def random_player(state: GameState) -> Point:
        return rng.choice(state.legal_moves())
    return random_player


def play_game(black: Player, white: Player, size: int = 5,
              komi: float = 0.0) -> tuple[GameState, int]:
    """Play one game to the end. Returns the final state and the number of moves (passes count)."""
    state = GameState.new_game(size, komi)
    moves_played = 0
    while not state.is_over():
        player = black if moves_played % 2 == 0 else white
        state = state.play(player(state))
        moves_played += 1
    return state, moves_played
