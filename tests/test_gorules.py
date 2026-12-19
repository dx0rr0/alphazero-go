r"""Tests for gorules.py. Each test is a board from our lessons.
Run with:  uv run pytest -q
"""
import pytest

from alphazero_go.game.gorules import Board, GameState, EMPTY, BLACK, WHITE, PASS, IllegalMove


def names(board, points):
    return sorted(board.to_name(p) for p in points)


# The very first lesson board: the White group C4-C3-D3.
LESSON_1 = """
    A B C D E
5   . . . . .
4   . X O . .
3   . X O O .
2   . . X . .
1   . . . . .
"""


def test_point_numbering():
    b = Board(5)
    assert b.to_point("A5") == 0
    assert b.to_point("E1") == 24
    assert b.to_name(b.to_point("C3")) == "C3"


def test_neighbors_corner_edge_middle():
    b = Board(5)
    assert names(b, b.neighbors(b.to_point("A5"))) == ["A4", "B5"]  # corner: 2
    assert len(b.neighbors(b.to_point("C5"))) == 3  # edge: 3
    assert len(b.neighbors(b.to_point("C3"))) == 4  # middle: 4


def test_lesson_1_white_group():
    b = Board.from_diagram(LESSON_1)
    group, liberties = b.group_and_liberties(b.to_point("C4"))
    assert names(b, group) == ["C3", "C4", "D3"]
    assert names(b, liberties) == ["C5", "D2", "D4", "E3"]  # D4 counted once


def test_diagonal_stones_are_separate_groups():
    # The suicide lesson board: every stone touches the others only diagonally.
    b = Board.from_diagram("""
        A B C D E
    5   . O X . .
    4   O X . . .
    3   X . . . .
    2   . . . . .
    1   . . . . .
    """)
    group, liberties = b.group_and_liberties(b.to_point("B4"))
    assert names(b, group) == ["B4"]
    assert b.points[b.to_point("B5")] == WHITE
    assert b.points[b.to_point("A3")] == BLACK


def test_diagram_round_trip():
    b = Board.from_diagram(LESSON_1)
    assert Board.from_diagram(str(b)).points == b.points


# ---- piece 2: playing moves ------------------------------------------------------


def test_cannot_play_on_a_stone():
    b = Board.from_diagram(LESSON_1)
    with pytest.raises(IllegalMove):
        b.play(b.to_point("C4"), BLACK)


def test_capture_two_stones():
    # The capture lesson: Black D5 takes White C5 and C4.
    b = Board.from_diagram("""
        A B C D E
    5   . X O . .
    4   . X O X .
    3   . . X . .
    2   . . . . .
    1   . . . . .
    """)
    captured = b.play(b.to_point("D5"), BLACK)
    assert names(b, captured) == ["C4", "C5"]
    assert str(b) == str(Board.from_diagram("""
        A B C D E
    5   . X . X .
    4   . X . X .
    3   . . X . .
    2   . . . . .
    1   . . . . .
    """))


def test_move_without_liberties_is_legal_if_it_captures():
    # The A5 lesson: captures are resolved before the suicide check.
    b = Board.from_diagram("""
        A B C D E
    5   . O X . .
    4   O X . . .
    3   X . . . .
    2   . . . . .
    1   . . . . .
    """)
    captured = b.play(b.to_point("A5"), BLACK)
    assert names(b, captured) == ["A4", "B5"]


def test_suicide_is_illegal_and_leaves_board_unchanged():
    # The B5 lesson: Black's group A5-A4 would have no liberties.
    diagram = """
        A B C D E
    5   X . O . .
    4   X O . . .
    3   O . . . .
    2   . . . . .
    1   . . . . .
    """
    b = Board.from_diagram(diagram)
    with pytest.raises(IllegalMove):
        b.play(b.to_point("B5"), BLACK)
    assert b.points == Board.from_diagram(diagram).points


def test_white_captures_where_black_cannot_play():
    # Same board: B5 is suicide for Black but a capture for White.
    b = Board.from_diagram("""
        A B C D E
    5   X . O . .
    4   X O . . .
    3   O . . . .
    2   . . . . .
    1   . . . . .
    """)
    captured = b.play(b.to_point("B5"), WHITE)
    assert names(b, captured) == ["A4", "A5"]


# ---- piece 3: GameState (turn, ko, passes) ---------------------------------------


# The ko lesson board.
KO_BOARD = """
    A B C D E
5   . . . . .
4   . X O . .
3   X O . O .
2   . X O . .
1   . . . . .
"""


def test_new_game_black_first_and_every_point_legal():
    state = GameState.new_game(5)
    assert state.to_play == BLACK
    assert len(state.legal_moves()) == 25 + 1  # every point, plus pass


def test_turn_alternates_and_play_does_not_change_old_state():
    state = GameState.new_game(5)
    after = state.play(state.board.to_point("C3"))
    assert after.to_play == WHITE
    assert state.board.points == Board(5).points  # the old state is untouched


def test_ko_black_captures_then_white_cannot_recapture_at_once():
    state = GameState(Board.from_diagram(KO_BOARD), to_play=BLACK)
    b = state.board
    state = state.play(b.to_point("C3"))  # Black captures B3
    with pytest.raises(IllegalMove):
        state.play(b.to_point("B3"))  # White's recapture would recreate the start board


def test_ko_white_can_recapture_after_a_move_elsewhere():
    state = GameState(Board.from_diagram(KO_BOARD), to_play=BLACK)
    b = state.board
    state = state.play(b.to_point("C3"))  # Black captures B3
    state = state.play(b.to_point("E5"))  # White plays elsewhere (a "ko threat")
    state = state.play(b.to_point("E4"))  # Black answers elsewhere
    state = state.play(b.to_point("B3"))  # now White's recapture makes a NEW board: legal
    assert state.board.points[b.to_point("C3")] == 0


def test_two_passes_end_the_game():
    state = GameState.new_game(5).play(PASS)
    assert not state.is_over()
    state = state.play(PASS)
    assert state.is_over()
    assert state.legal_moves() == []


def test_a_stone_resets_the_pass_count():
    state = GameState.new_game(5).play(PASS)
    state = state.play(state.board.to_point("C3"))
    assert state.passes == 0


# ---- piece 4: scoring -----------------------------------------------------------


def test_scoring_lesson_1():
    b = Board.from_diagram("""
        A B C D E
    5   . X O . .
    4   X X O . .
    3   . X O O O
    2   X X O . .
    1   . X O . .
    """)
    assert b.area_score() == (10, 15)


def test_scoring_lesson_2_region_touching_both_counts_for_nobody():
    b = Board.from_diagram("""
        A B C D E
    5   . X O . .
    4   X X . . .
    3   X . X O .
    2   . X X O O
    1   X . X O .
    """)
    assert b.area_score() == (13, 6)


def test_empty_board_and_one_stone():
    state = GameState.new_game(5)
    assert state.board.area_score() == (0, 0)  # the empty region touches nobody
    state = state.play(state.board.to_point("C3"))
    assert state.board.area_score() == (25, 0)  # the whole board touches only Black


def test_komi_decides_the_winner():
    board = Board.from_diagram("""
        A B C D E
    5   . X O . .
    4   X X O . .
    3   . X O O O
    2   X X O . .
    1   . X O . .
    """)
    assert GameState(board, komi=0).winner() == WHITE  # 10 vs 15
    assert GameState(board, komi=0).score() == -5
    assert GameState(board, komi=-5).winner() == EMPTY  # a draw
