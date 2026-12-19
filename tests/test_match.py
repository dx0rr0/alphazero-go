"""Tests for match.py. Run with: uv run pytest -q"""
import pytest

from alphazero_go.evaluation.match import (RANDOM, GameResult, MatchResult, Settings,
                                           parse_settings, play_match, play_one)


def test_parse_settings():
    assert parse_settings("400,0.7,C") == Settings(400, 0.7, "C")
    assert parse_settings("random") == RANDOM
    with pytest.raises(ValueError):
        parse_settings("400,0.7,Z")


def test_same_seed_same_game():
    setup = dict(first=Settings(5), second=RANDOM, size=5, komi=0.5, seed=3)
    first, second = play_one(0, **setup), play_one(0, **setup)
    assert (first.first_won, first.first_moves) == (second.first_won, second.first_moves)


def test_match_counts_wins():
    games = [GameResult(won, 1.0, 10, 1.0, 10) for won in (True, True, True, False)]
    result = MatchResult(Settings(100), RANDOM, games, seconds=1.0)
    assert (result.wins, result.win_rate) == (3, 0.75)


def test_odd_number_of_games_is_rejected():
    with pytest.raises(ValueError):
        play_match(RANDOM, RANDOM, games=3)
