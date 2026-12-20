"""Tests for study.py and loop.py. Run with: uv run pytest -q"""
import json

import torch

from alphazero_go.evaluation.match import NetworkSettings, parse_settings, play_match, RANDOM
from alphazero_go.game.gorules import PASS, GameState
from alphazero_go.network.network import PolicyValueNet, encode, load_network, save_network
from alphazero_go.training.loop import TrainingSettings, train
from alphazero_go.training.self_play import Card
from alphazero_go.training.study import eight_versions, losses, measure, study, to_batch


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


def test_eight_versions_turn_the_visits_with_the_stones():
    state = GameState.new_game(5).play(6).play(12)  # Black B4, White C3
    shares = [0.0] * 26
    shares[8], shares[17], shares[PASS] = 0.6, 0.3, 0.1  # D4, C2, pass
    versions = eight_versions(to_batch([Card(state, shares, state.legal_moves(), 1)]))
    assert len({tuple(stones.flatten().tolist()) for stones in versions["stones"]}) == 4  # B4 is on a diagonal
    assert len({tuple(row.tolist()) for row in versions["shares"]}) == 8
    assert versions["winner"].tolist() == [1.0] * 8 and versions["to_play"].tolist() == [1.0] * 8
    for stones, row, legal in zip(versions["stones"], versions["shares"], versions["legal"]):
        assert torch.equal(legal[:25], stones.flatten() == 0) and legal[PASS]
        assert abs(row[PASS].item() - 0.1) < 1e-6
    # Clockwise: B4 -> D4, so D4 -> D2 and C2 -> B3.
    clockwise = [row for stones, row in zip(versions["stones"], versions["shares"])
                 if stones[1, 3] == 1 and row[18] > 0.5]
    assert len(clockwise) == 1 and abs(clockwise[0][11].item() - 0.3) < 1e-6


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


def test_training_can_start_from_a_network_and_continue_later(tmp_path):
    settings = TrainingSettings(minutes=0.001, simulations=4, games=4, validation_games=1, steps=2,
                                handful=8, filters=4, size=3, komi=0.5, processes=2)
    torch.manual_seed(5)
    first = PolicyValueNet(filters=4)
    save_network(first, tmp_path / "first.pt")
    log = train(settings, tmp_path / "run", start_from=tmp_path / "first.pt")
    started = load_network(tmp_path / "run/0000.pt").state_dict()
    assert all(torch.equal(values, started[name]) for name, values in first.state_dict().items())

    longer = train(settings._replace(minutes=log[-1]["minutes"] + 0.001), tmp_path / "run", resume=True)
    assert longer[:len(log)] == log and len(longer) > len(log)
    assert longer[-1]["games"] == 4 * len(longer)


def test_training_can_also_study_the_cards_of_another_training(tmp_path, monkeypatch):
    settings = TrainingSettings(minutes=0.001, simulations=4, games=4, validation_games=1, steps=2,
                                handful=8, filters=4, size=3, komi=0.5, processes=2)
    train(settings, tmp_path / "other")
    others = torch.load(tmp_path / "other/to_resume.pt")["training"]
    studied = []
    monkeypatch.setattr("alphazero_go.training.loop.study", lambda network, optimizer, cards, *rest: studied.append(cards))
    log = train(settings._replace(seed=1), tmp_path / "run", also_study=tmp_path / "other")
    own = torch.load(tmp_path / "run/to_resume.pt")["training"]
    assert len(studied) == len(log)
    for cards in studied:
        for number, batch in enumerate(others):
            before = sum(len(b["winner"]) for b in others[:number])
            assert torch.equal(cards["stones"][before:before + len(batch["winner"])], batch["stones"])
    assert len(studied[-1]["winner"]) == sum(len(b["winner"]) for b in [*others, *own])
