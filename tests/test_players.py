"""Tests for players.py. Run with: uv run pytest -q"""
import random

from alphazero_go.game.gorules import BLACK, PASS, WHITE, Board, GameState
from alphazero_go.players.players import (is_own_eye, make_eye_player, make_no_pass_player,
                                          make_random_player, play_game)


def test_random_games_end_with_a_winner():
    player = make_random_player(random.Random(0))
    for _ in range(20):
        final_state, moves_played = play_game(player, player, size=5, komi=24.5)
        assert final_state.is_over()
        assert moves_played >= 2  # at least the two passes
        assert final_state.winner() in (BLACK, WHITE)  # .5 komi: never a draw


def test_same_seed_same_game():
    first, _ = play_game(*[make_random_player(random.Random(7))] * 2)
    second, _ = play_game(*[make_random_player(random.Random(7))] * 2)
    assert first.board.points == second.board.points


def test_random_player_can_pick_every_legal_move():
    player = make_random_player(random.Random(0))
    state = GameState.new_game(3)
    assert {player(state) for _ in range(500)} == set(state.legal_moves())


def test_eye_player_passes_instead_of_filling_its_eyes():
    # Black owns the board with two eyes, A3 and C1. White has no legal stone to play.
    board = Board.from_diagram("""
        A B C
    3   . X X
    2   X X X
    1   X X .
    """)
    state = GameState(board, to_play=BLACK)
    assert is_own_eye(state, board.to_point("A3"))
    assert make_eye_player(random.Random(0))(state) == PASS
    assert make_no_pass_player(random.Random(0))(state) != PASS
