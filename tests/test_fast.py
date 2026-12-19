"""The fast versions must do exactly the same as the readable ones. Run with: uv run pytest -q"""
import random

import pytest
import torch

from alphazero_go.game.fast_rules import FastState
from alphazero_go.game.gorules import BLACK, PASS, WHITE, Board, GameState
from alphazero_go.network.fast_network import FastNetwork
from alphazero_go.network.network import PolicyValueNet, encode
from alphazero_go.search import fast_search, network_search


def network_input(state: FastState) -> int:
    points = state.geometry.points
    return (state.black | state.white << points | (state.to_play == WHITE) << 2 * points
            | (state.passes > 0) << 2 * points + 1)


@pytest.mark.parametrize("size, games", [(2, 200), (3, 200), (5, 100), (7, 15)])
def test_random_games_follow_the_same_rules(size, games):
    """Random players fill their own eyes, so these games have many captures and kos."""
    rng = random.Random(size)
    kos = 0
    for _ in range(games):
        state = GameState.new_game(size, komi=rng.choice([-0.5, 0, 0.5, 3]))
        fast = FastState.from_state(state)
        for _ in range(6 * size * size):
            legal = state.legal_moves()
            for version in (fast, FastState.from_state(state)):
                assert version.legal_moves() == legal
                assert version.winner() == state.winner()
            fresh = GameState(state.board, state.to_play)  # without the earlier boards: no ko
            kos += len(fresh.legal_moves()) != len(legal)
            move = rng.choice(legal[:-1] or legal)  # only pass when there is nothing else
            state, fast = state.play(move), fast.play(move)
            assert (fast.to_play, fast.passes) == (state.to_play, state.passes)
            if state.is_over():
                break
        assert fast.is_over() == state.is_over() and (state.legal_moves() == fast.legal_moves())
    assert kos > 10  # the rule that is easiest to get wrong did come up


def test_a_board_can_repeat_without_a_capture_in_the_last_move():
    """White has two stones, Black captures both, White captures back with one stone, Black
    passes. White's second stone would capture nothing, but it would repeat the first board."""
    board = Board.from_diagram("""
            A B C D E
        5   O O . O .
        4   X X O . .
        3   . . . . .
        2   . . . . .
        1   . . . . .
    """)
    c5, b5, a5 = 2, 1, 0
    state = GameState(board, BLACK)
    fast = FastState.from_state(state)
    for move in (c5, b5, PASS):
        state, fast = state.play(move), fast.play(move)
    assert fast.captured_by(1 << a5, fast.black) == 0
    assert a5 not in state.legal_moves()
    assert fast.legal_moves() == state.legal_moves()


@pytest.mark.parametrize("size, filters, layers", [(5, 32, 2), (5, 8, 1), (5, 16, 4), (3, 8, 2), (7, 32, 3)])
def test_the_fast_network_gives_the_same_answers(size, filters, layers):
    torch.manual_seed(layers)
    network = PolicyValueNet(filters, layers)
    fast_network = FastNetwork(network, size)
    rng = random.Random(0)
    state = GameState.new_game(size)
    for _ in range(40):
        answers = fast_network(network_input(FastState.from_state(state)))
        with torch.inference_mode():
            scores, value = network(*encode([state]))
        assert answers == pytest.approx(scores[0].tolist() + value.tolist(), abs=1e-5)
        state = state.play(rng.choice(state.legal_moves()))
        if state.is_over():
            state = GameState.new_game(size)


def visits(root) -> dict[int, int]:
    return {move: child.visits for move, child in root.children.items()}


@pytest.mark.parametrize("size, komi", [(3, 0.5), (3, -0.5), (5, 24.5), (5, 0.5)])
@pytest.mark.parametrize("trained_on", [0, 1])
def test_the_fast_search_visits_every_move_as_often(size, komi, trained_on):
    """Whole games with both searches and the same network answers. One evaluator is used for all
    the games, so its cache is tested too."""
    torch.manual_seed(trained_on)
    network = PolicyValueNet(8, 2)
    with torch.no_grad():  # stronger opinions than an untrained network has
        network.move_head.weight *= 30
        network.value_head.weight *= 10
    evaluate = fast_search.make_fast_evaluator(network, size)
    without_cache = fast_search.make_fast_evaluator(network, size, cache_size=1)

    def evaluate_slowly(state: GameState) -> tuple[dict[int, float], float]:
        moves, probabilities, value = without_cache(FastState.from_state(state))
        found = dict(zip(moves, probabilities))
        return {move: found[move] for move in state.legal_moves()}, value

    rng = random.Random(size)
    for _ in range(3):
        state = GameState.new_game(size, komi)
        fast = FastState.from_state(state)
        for _ in range(40):
            readable_root = network_search.search(state, 60, evaluate_slowly)
            root = fast_search.search(fast, 60, evaluate)
            assert visits(root) == visits(readable_root)
            assert root.total_value == readable_root.total_value
            move = rng.choice([move for move, count in visits(root).items() if count])
            state, fast = state.play(move), fast.play(move)
            if state.is_over():
                break


def test_moves_that_look_the_same_are_tried_in_the_same_order():
    def same_for_every_move(state):
        moves = state.legal_moves()
        return {move: 1 / len(moves) for move in moves}, 0.0
    for simulations in (2, 5, 30, 100):
        readable_root = network_search.search(GameState.new_game(5), simulations, same_for_every_move)
        root = fast_search.search(GameState.new_game(5), simulations,
                                  lambda state: fast_search.rank(*same_for_every_move(state)))
        assert visits(root) == visits(readable_root)
