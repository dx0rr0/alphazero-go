"""Tests for network_search.py. Most use an invented evaluator, so the right answer is known.

Run with: uv run pytest -q
"""
import pytest
import torch

from alphazero_go.game.gorules import BLACK, PASS, WHITE, GameState
from alphazero_go.network.network import PolicyValueNet
from alphazero_go.search.network_search import (Node, make_network_evaluator, make_network_player,
                                                search, select_child)

A5, C3 = 0, 12


def most_visited(root: Node) -> int:
    return max(root.children, key=lambda move: root.children[move].visits)


def same_for_every_move(state: GameState) -> dict[int, float]:
    moves = state.legal_moves()
    return {move: 1 / len(moves) for move in moves}


def knows_nothing(state: GameState) -> tuple[dict[int, float], float]:
    return same_for_every_move(state), 0.0


def test_first_visits_go_to_the_move_the_policy_likes():
    def likes_the_centre(state):
        return {move: 0.8 if move == C3 else 0.2 / 25 for move in state.legal_moves()}, 0.0
    root = search(GameState.new_game(5), 2, likes_the_centre)
    assert root.children[C3].visits == 1


@pytest.mark.parametrize("player", [BLACK, WHITE])
def test_bad_results_overrule_the_policy(player):
    """The policy loves A5, but whoever plays there loses."""
    def evaluate(state):
        moves = state.legal_moves()
        if A5 in moves:
            probabilities = {move: 0.9 if move == A5 else 0.1 / (len(moves) - 1) for move in moves}
        else:
            probabilities = same_for_every_move(state)
        return probabilities, -player if state.board.points[A5] == player else player
    state = GameState.new_game(5)
    if player == WHITE:
        state = state.play(C3)
    root = search(state, 100, evaluate)
    assert most_visited(root) != A5


@pytest.mark.parametrize("player, komi", [(BLACK, -0.5), (WHITE, 0.5)])
def test_passes_to_win_when_ahead_and_the_opponent_just_passed(player, komi):
    """Only the real result of a finished game can show this: the evaluator knows nothing."""
    state = GameState.new_game(5, komi).play(PASS)
    if player == BLACK:
        state = GameState(state.board, BLACK, state.seen_boards, passes=1, komi=komi)
    assert most_visited(search(state, 100, knows_nothing)) == PASS


def test_every_simulation_is_one_visit():
    root = search(GameState.new_game(5), 50, knows_nothing)
    assert root.visits == 50
    assert sum(child.visits for child in root.children.values()) == 49  # the first one was the root


@pytest.mark.parametrize("winner", [BLACK, WHITE])
def test_tries_every_move_once_when_one_side_wins_everywhere(winner):
    """At komi 24.5 the network will think White always wins. Neither side should get stuck on
    its first move (untried moves looking bad) or treat untried moves as better."""
    root = search(GameState.new_game(5), 60, lambda state: (same_for_every_move(state), winner))
    visits = [child.visits for child in root.children.values()]
    assert min(visits) >= 2 and max(visits) <= 3


def test_a_good_average_beats_an_equal_bonus():
    state = GameState.new_game(5)
    root = Node(state, 1.0)
    root.visits = 20
    for move, total_value in [(A5, 1.0), (C3, 6.0)]:
        child = Node(state.play(move), 0.5)
        child.visits, child.total_value = 10, total_value
        root.children[move] = child
    assert select_child(root) is root.children[C3]


def test_network_evaluator_gives_percentages_only_to_legal_moves():
    state = GameState.new_game(5).play(C3)
    probabilities, value = make_network_evaluator(PolicyValueNet())(state)
    assert set(probabilities) == set(state.legal_moves())
    assert sum(probabilities.values()) == pytest.approx(1)
    assert -1 <= value <= 1


def test_network_evaluator_matches_each_score_to_its_move():
    network = PolicyValueNet()
    with torch.no_grad():
        network.move_head.weight.zero_()
        network.move_head.bias.zero_()
        network.pass_head.weight.zero_()
        network.pass_head.bias.fill_(10)
    probabilities, _ = make_network_evaluator(network)(GameState.new_game(5))
    assert max(probabilities, key=probabilities.get) == PASS


def test_network_player_plays_a_legal_move():
    state = GameState.new_game(5)
    assert make_network_player(PolicyValueNet(), 10)(state) in state.legal_moves()
