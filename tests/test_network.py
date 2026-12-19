"""Tests for the network. Run with: uv run pytest -q"""
import pytest
import torch

from alphazero_go.game.gorules import PASS, GameState
from alphazero_go.network.network import PolicyValueNet, encode
from alphazero_go.network.policy_player import make_policy_player


@pytest.mark.parametrize("size, outputs", [(2, 5), (5, 26), (7, 50)])
def test_same_network_runs_on_any_board_size(size, outputs):
    network = PolicyValueNet(filters=4, layers=2)
    scores, value = network(*encode([GameState.new_game(size)] * 3))
    assert scores.shape == (3, outputs)
    assert value.shape == (3,)
    assert (value.abs() <= 1).all()


def test_encode_shows_stones_turn_and_pass():
    state = GameState.new_game(5).play(0)  # Black on A5
    after_pass = state.play(PASS)
    stones, to_play, passed = encode([state, after_pass])
    assert stones[0, 0, 0] == 1 and stones[0].abs().sum() == 1
    assert to_play.tolist() == [-1, 1]
    assert passed.tolist() == [0, 1]


def test_turn_and_pass_change_the_answer():
    torch.manual_seed(0)
    network = PolicyValueNet(filters=8, layers=2)
    stones, to_play, passed = encode([GameState.new_game(5)])
    scores, _ = network(stones, to_play, passed)
    assert not torch.allclose(scores, network(stones, -to_play, passed)[0])
    assert not torch.allclose(scores, network(stones, to_play, 1 - passed)[0])


@pytest.mark.parametrize("layers, reaches", [(3, False), (4, True)])
def test_four_layers_are_needed_to_see_the_opposite_corner(layers, reaches):
    torch.manual_seed(0)
    network = PolicyValueNet(filters=16, layers=layers)
    empty, corner = GameState.new_game(5), GameState.new_game(5)
    corner.board.points[4] = 1  # E5
    scores, _ = network(*encode([empty, corner]))
    a1 = 20
    assert (scores[0, a1] != scores[1, a1]).item() == reaches


def test_policy_player_skips_illegal_moves():
    network = PolicyValueNet(filters=4, layers=2)
    with torch.no_grad():  # every move scores the same, pass far below
        network.move_head.weight.zero_()
        network.pass_head.weight.zero_()
        network.pass_head.bias.fill_(-100)
    state = GameState.new_game(5).play(0)
    assert make_policy_player(network)(state) not in (0, PASS)
