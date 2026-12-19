"""Tests for life.py. Run with: uv run pytest -q"""
from alphazero_go.game.gorules import BLACK, WHITE, Board
from alphazero_go.game.life import safe_stones


def names(text: str, color: int) -> set[str]:
    board = Board.from_diagram(text)
    return {board.to_name(point) for point in safe_stones(board, color)}


def test_two_eyes_are_safe_even_when_they_join_two_groups():
    # D2 and E1 are eyes. C2-C1-D1 and D3-E3-E2 only touch through them.
    text = """
        5  . . X . .
        4  . X . X .
        3  . X X O O
        2  . X O . O
        1  . . O O ."""
    assert names(text, WHITE) == {"C2", "C1", "D1", "D3", "E3", "E2"}
    assert names(text, BLACK) == set()


def test_one_eye_is_not_enough():
    text = """
        5  . . . . .
        4  . . . X X
        3  . . X O O
        2  . . X O .
        1  . . X O O"""
    assert names(text, WHITE) == set()


def test_a_false_eye_does_not_count():
    # E4 can be captured by playing E3, because it is only joined to the rest through that point.
    text = """
        5  . X X X X
        4  X X X X O
        3  X . X O .
        2  X . X O O
        1  X X X O ."""
    assert names(text, WHITE) == set()


def test_an_empty_board_has_no_safe_stones():
    assert safe_stones(Board(5), BLACK) == set() == safe_stones(Board(5), WHITE)
