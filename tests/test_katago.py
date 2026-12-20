import random

import pytest

from alphazero_go.game.gorules import BLACK, PASS, GameState
from alphazero_go.players.katago import FOLDER, KataGo, to_move, to_text


def test_the_names_of_the_points():
    assert [to_text(move, 7) for move in (0, 6, 42, 48, PASS)] == ["A7", "G7", "A1", "G1", "pass"]
    assert all(to_move(to_text(move, 7), 7) == move for move in [*range(49), PASS])


@pytest.mark.skipif(not (FOLDER / "program/katago.exe").exists(), reason="KataGo isn't downloaded")
def test_katago_follows_the_same_rules():
    """A random player against KataGo: each one has to accept every move of the other."""
    katago = KataGo(sorted((FOLDER / "networks").iterdir())[0])
    rng = random.Random(0)
    for _ in range(3):
        katago.new_game(7, 9.5, seconds=0.01)
        state = GameState.new_game(7, 9.5)
        while not state.is_over():
            legal = state.legal_moves()
            if state.to_play == BLACK:
                move = rng.choice(legal[:-1] or legal)
                katago.tell(BLACK, move)
            else:
                move, simulations = katago.choose(state.to_play)
                assert move in legal and simulations > 0
            state = state.play(move)
        assert state.winner() != BLACK
    katago.close()
