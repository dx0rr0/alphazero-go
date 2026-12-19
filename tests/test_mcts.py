"""Tests for mcts.py. Run with: uv run pytest -q"""
import random

from alphazero_go.game.gorules import GameState, PASS, WHITE
from alphazero_go.search.mcts import (Node, backpropagate, make_mcts_player, run_simulation,
                                      select_child)
from alphazero_go.players.players import make_random_player

X, Y, Z = 12, 7, 0  # three arbitrary first moves: C3, C4, A5


def node_with_children(stats: dict[int, tuple[int, int]]) -> Node:
    """A root whose children have the given (wins, visits)."""
    root = Node(GameState.new_game(5))
    for move, (wins, visits) in stats.items():
        child = Node(root.state.play(move))
        child.wins, child.visits = wins, visits
        root.children[move] = child
        root.visits += visits
    return root


def test_select_prefers_a_barely_tried_move():
    root = node_with_children({X: (30, 41), Y: (10, 20), Z: (2, 8)})
    assert select_child(root, exploration=1.4) is root.children[Z]


def test_select_returns_to_the_best_move_after_two_more_losses():
    root = node_with_children({X: (30, 41), Y: (10, 20), Z: (2, 10)})
    assert select_child(root, exploration=1.4) is root.children[X]


def test_without_exploration_select_takes_the_best_win_rate():
    root = node_with_children({X: (30, 41), Y: (10, 20), Z: (2, 8)})
    assert select_child(root, exploration=0) is root.children[X]


def test_untried_moves_leaves_out_existing_children():
    root = node_with_children({X: (1, 1), PASS: (0, 1)})
    untried = root.untried_moves()
    assert len(untried) == 24  # 25 points + PASS, minus the two tried
    assert X not in untried and PASS not in untried


def test_backpropagate_gives_the_win_only_to_the_winners_moves():
    root = node_with_children({X: (30, 40)})
    x = root.children[X]
    w1 = Node(x.state.play(Y))  # White's reply
    w1.wins, w1.visits = 6, 7
    backpropagate([root, x, w1], WHITE)
    assert (x.wins, x.visits) == (30, 41)
    assert (w1.wins, w1.visits) == (7, 8)


def test_each_simulation_adds_one_visit_and_one_node():
    rng = random.Random(0)
    root = Node(GameState.new_game(5, komi=24.5))
    for _ in range(26):
        run_simulation(root, make_random_player(rng), rng)
    assert root.visits == 26
    assert len(root.children) == 26  # every first move tried exactly once
    assert all(child.visits == 1 for child in root.children.values())


def test_search_finds_the_winning_pass():
    # Black has the only stone and White just passed: passing now wins at once.
    rng = random.Random(0)
    root = Node(GameState.new_game(5, komi=0.5).play(X).play(PASS))
    for _ in range(500):
        run_simulation(root, make_random_player(rng), rng)
    most_visited = max(root.children, key=lambda move: root.children[move].visits)
    assert most_visited == PASS
    assert root.children[PASS].wins == root.children[PASS].visits


def test_mcts_player_plays_the_winning_pass_and_keeps_the_state():
    rng = random.Random(0)
    player = make_mcts_player(200, make_random_player(rng), rng)
    state = GameState.new_game(5, komi=0.5).play(X).play(PASS)
    points_before = list(state.board.points)
    assert player(state) == PASS
    assert state.board.points == points_before
