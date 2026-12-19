"""Players and a game loop.

A player is any function that takes a GameState and returns a move (a point or PASS).
The MCTS player has the same shape, so play_game works for both.
"""
import random
from typing import Callable

from alphazero_go.game.gorules import EMPTY, PASS, GameState, IllegalMove, Point

Player = Callable[[GameState], Point]


def make_random_player(rng: random.Random) -> Player:
    """Option A: uniform over all legal moves, PASS included."""
    def random_player(state: GameState) -> Point:
        return first_legal_move(state, empty_points(state) + [PASS], rng)
    return random_player


def make_no_pass_player(rng: random.Random) -> Player:
    """Option B: like A, but pass only when no stone can be played."""
    def no_pass_player(state: GameState) -> Point:
        return first_legal_move(state, empty_points(state), rng)
    return no_pass_player


def make_eye_player(rng: random.Random) -> Player:
    """Option C: like B, but never fill your own eye."""
    def eye_player(state: GameState) -> Point:
        candidates = [point for point in empty_points(state) if not is_own_eye(state, point)]
        return first_legal_move(state, candidates, rng)
    return eye_player


def empty_points(state: GameState) -> list[Point]:
    return [point for point, color in enumerate(state.board.points) if color == EMPTY]


def is_own_eye(state: GameState, point: Point) -> bool:
    """Every neighbour is a stone of the player to move (a simple test: it also accepts false eyes)."""
    return all(state.board.points[neighbor] == state.to_play
               for neighbor in state.board.neighbors(point))


def first_legal_move(state: GameState, candidates: list[Point], rng: random.Random) -> Point:
    """A uniformly random legal candidate, or PASS if none is legal.

    Trying them in random order until one works is much faster than listing every legal move.
    """
    rng.shuffle(candidates)
    for move in candidates:
        try:
            state.play(move)
        except IllegalMove:
            continue
        return move
    return PASS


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
