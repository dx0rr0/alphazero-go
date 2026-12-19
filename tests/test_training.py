"""Tests for study.py and loop.py. Run with: uv run pytest -q"""
import json

import torch

from alphazero_go.evaluation.match import NetworkSettings, parse_settings, play_match, RANDOM
from alphazero_go.game.gorules import PASS, GameState
from alphazero_go.network.network import PolicyValueNet, encode, load_network, save_network
from alphazero_go.training.loop import TrainingSettings, train
from alphazero_go.training.self_play import Card
from alphazero_go.training.study import losses, measure, study, to_batch


def cards() -> list[Card]:
    """Two positions with different answers: on the empty board play C3 and Black wins; after
    Black A5, pass and White wins."""
    start = GameState.new_game(5)
    centre = [0.0] * 26
    centre[12] = 1.0
    passing = [0.0] * 26
    passing[PASS] = 1.0
    after = start.play(0)
    return [Card(start, centre, start.legal_moves(), 1), Card(after, passing, after.legal_moves(), -1)]


def test_studying_learns_both_answers():
    torch.manual_seed(0)
    network = PolicyValueNet()
    batch = to_batch(cards())
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-3)
    study(network, optimizer, batch, 300, 16, torch.Generator().manual_seed(0))
    policy_loss, value_loss = measure(network, batch)
    assert policy_loss < 0.05 and value_loss < 0.05
    scores, value = network(*encode([card.state for card in cards()]))
    assert scores.argmax(dim=1).tolist() == [12, 25]
    assert value[0] > 0.8 and value[1] < -0.8


def test_illegal_moves_dont_count_in_the_policy_error():
    network = PolicyValueNet()
    batch = to_batch(cards()[1:])  # A5 is taken
    before = losses(network, batch)[0].item()
    assert not batch["legal"][0, 0] and batch["legal"].sum() == 25
    batch["legal"][0, 0] = True
    assert losses(network, batch)[0].item() > before  # now A5 takes some of the percentage


def test_saved_network_gives_the_same_answers(tmp_path):
    network = PolicyValueNet(filters=8, layers=3)
    save_network(network, tmp_path / "net.pt")
    inputs = encode([GameState.new_game(5)])
    assert torch.equal(network(*inputs)[0], load_network(tmp_path / "net.pt")(*inputs)[0])


def test_the_loop_saves_every_network_and_can_play_a_match(tmp_path):
    settings = TrainingSettings(minutes=0.0001, simulations=4, games=4, validation_games=1,
                                steps=2, filters=4, size=3, processes=2)
    log = train(settings, tmp_path)
    assert [entry["iteration"] for entry in log] == [1]
    assert json.loads((tmp_path / "log.json").read_text())["log"] == log
    untrained, trained = load_network(tmp_path / "0000.pt"), load_network(tmp_path / "0001.pt")
    assert not torch.equal(untrained.move_head.weight, trained.move_head.weight)
    player = parse_settings(f"{tmp_path / '0001.pt'},4")
    assert isinstance(player, NetworkSettings)
    assert len(play_match(player, RANDOM, games=2, size=3, processes=2).games) == 2
