"""Tests for mcts.py. Run with: uv run pytest -q"""
from gorules import GameState, PASS
from mcts import Node, select_child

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
    assert select_child(root) is root.children[Z]


def test_select_returns_to_the_best_move_after_two_more_losses():
    root = node_with_children({X: (30, 41), Y: (10, 20), Z: (2, 10)})
    assert select_child(root) is root.children[X]


def test_without_exploration_select_takes_the_best_win_rate():
    root = node_with_children({X: (30, 41), Y: (10, 20), Z: (2, 8)})
    assert select_child(root, exploration=0) is root.children[X]


def test_untried_moves_leaves_out_existing_children():
    root = node_with_children({X: (1, 1), PASS: (0, 1)})
    untried = root.untried_moves()
    assert len(untried) == 24  # 25 points + PASS, minus the two tried
    assert X not in untried and PASS not in untried
