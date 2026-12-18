"""Tests for players.py. Run with: uv run pytest -q"""
import random

from gorules import BLACK, WHITE
from players import make_random_player, play_game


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
