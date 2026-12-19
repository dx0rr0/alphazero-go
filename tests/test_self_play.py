"""Tests for self_play.py. Run with: uv run pytest -q"""
import random

import pytest

from alphazero_go.game.gorules import PASS, GameState
from alphazero_go.search.network_search import Node, run_simulation
from alphazero_go.training.self_play import (VARIED_MOVES, add_noise, choose_move,
                                             play_against_itself, visit_shares)


def knows_nothing(state: GameState) -> tuple[dict[int, float], float]:
    moves = state.legal_moves()
    return {move: 1 / len(moves) for move in moves}, 0.0


def play(seed: int, komi: float = 24.5):
    return play_against_itself(knows_nothing, 10, 3, komi, random.Random(seed))


def test_every_card_has_the_winner_of_the_game():
    cards = play(0)
    final_state = cards[-1].state.play(PASS)  # a game always ends with a second pass
    assert final_state.is_over()
    assert {card.winner for card in cards} == {final_state.winner()} == {-1}
    assert cards[0].state.board.points == [0] * 9


def test_visit_shares_add_up_to_one_and_skip_illegal_moves():
    for card in play(1):
        assert len(card.visit_shares) == 10
        assert sum(card.visit_shares) == pytest.approx(1)
        legal = {move % 10 for move in card.state.legal_moves()}  # PASS (-1) -> 9, the last place
        assert all(share == 0 for move, share in enumerate(card.visit_shares) if move not in legal)


def test_games_differ_but_a_seed_repeats_its_game():
    def boards(seed):
        return [card.state.board.points for card in play(seed)]
    assert boards(2) == boards(2)
    assert boards(2) != boards(3)


def test_noise_changes_the_percentages_and_keeps_their_sum():
    root = Node(GameState.new_game(5), 1.0)
    run_simulation(root, knows_nothing)
    before = [child.probability for child in root.children.values()]
    add_noise(root, random.Random(0))
    after = [child.probability for child in root.children.values()]
    assert after != before
    assert sum(after) == pytest.approx(1)
    assert min(after) >= 0.75 * before[0] - 1e-12


def test_late_moves_are_the_most_visited():
    root = Node(GameState.new_game(5), 1.0)
    for _ in range(40):
        run_simulation(root, knows_nothing)
    root.children[7].visits = 20
    rng = random.Random(0)
    assert {choose_move(root, VARIED_MOVES, rng) for _ in range(20)} == {7}
    assert len({choose_move(root, 0, rng) for _ in range(20)}) > 1
    assert visit_shares(root)[7] == max(visit_shares(root))
