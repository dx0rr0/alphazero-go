"""Tests for elo.py. Run with: uv run pytest -q"""
import pytest

from alphazero_go.evaluation.elo import PLAIN_MCTS, Entrant, fit_elo, play_timed_game, think_for, win_chance
from alphazero_go.network.network import PolicyValueNet, save_network


def test_what_a_difference_means():
    assert win_chance(0) == 0.5
    assert win_chance(191) == pytest.approx(0.75, abs=0.001)
    assert win_chance(-400) == pytest.approx(1 / 11)


def test_75_percent_is_191_points():
    ratings = fit_elo({("a", "b"): (7500, 10000)}, anchor="b")
    assert ratings["a"].elo == pytest.approx(191, abs=1)
    assert ratings["b"] == (0, 0)


def test_players_that_never_met_are_compared_through_others():
    ratings = fit_elo({("a", "b"): (7500, 10000), ("b", "c"): (7500, 10000)}, anchor="c")
    assert ratings["a"].elo == pytest.approx(382, abs=2)
    assert ratings["a"].error > ratings["b"].error  # further from the anchor, so less certain


def test_winning_every_game_is_not_infinite():
    few, many = (fit_elo({("a", "b"): (games, games)}, anchor="b")["a"] for games in (10, 100))
    assert 0 < few.elo < many.elo < 2000


def test_more_games_make_the_error_smaller():
    few, many = (fit_elo({("a", "b"): (games // 2, games)}, anchor="b")["a"] for games in (20, 2000))
    assert many.error < few.error / 5


def test_thinking_stops_when_the_time_is_up():
    assert think_for(0, lambda: None) == 2
    assert think_for(0.02, lambda: None) > 100


@pytest.mark.parametrize("search", ["fast", "readable"])
def test_a_network_can_play_plain_mcts_by_time(tmp_path, search):
    save_network(PolicyValueNet(filters=4), tmp_path / "net.pt")
    entrants = {"net": Entrant(search, str(tmp_path / "net.pt")), PLAIN_MCTS: Entrant("plain")}
    game = play_timed_game(("net", PLAIN_MCTS, "0"), entrants, 0.001, size=3)
    assert (game.black, game.white) == ("net", PLAIN_MCTS)
    assert min(game.simulations) >= 2
