"""The same rules as gorules.py, about 10 times faster. gorules.py is the one to read first.

The stones of each colour are the bits of one integer: bit 0 is A5, bit 1 is B5, and so on (the
same numbers as in gorules.py). One operation on an integer works on all the points at once:

    stones << 5     every stone moved one row down (on 5x5)
    black | white   all the occupied points
"""
from functools import lru_cache

from alphazero_go.game.gorules import BLACK, EMPTY, PASS, WHITE, Color, GameState, Point

Bits = int  # a set of points, one bit each


class Geometry:
    """What never changes for a board size."""

    def __init__(self, size: int):
        self.size, self.points = size, size * size
        self.all = (1 << self.points) - 1
        first_column = sum(1 << (row * size) for row in range(size))
        self.not_first_column = self.all & ~first_column
        self.not_last_column = self.all & ~(first_column << (size - 1))
        self.neighbors = {1 << point: self.next_to(1 << point) for point in range(self.points)}

    def next_to(self, points: Bits) -> Bits:
        """The points directly up, down, left and right of any of these."""
        return ((points << self.size | points >> self.size | (points & self.not_last_column) << 1
                 | (points & self.not_first_column) >> 1) & self.all)

    def spread(self, start: Bits, allowed: Bits) -> Bits:
        """Everything connected to start through allowed points (the flood fill of gorules.py)."""
        size, not_first, not_last = self.size, self.not_first_column, self.not_last_column
        group = start
        while True:
            bigger = group | (group << size | group >> size | (group & not_last) << 1
                              | (group & not_first) >> 1) & allowed
            if bigger == group:
                return group
            group = bigger


def list_moves(points: Bits) -> list[Point]:
    """The numbers of these points in order, with pass at the end."""
    moves = []
    while points:
        lowest = points & -points  # x & -x keeps only the lowest bit of x
        moves.append(lowest.bit_length() - 1)
        points ^= lowest
    moves.append(PASS)
    return moves


geometry_of = lru_cache(Geometry)


class FastState:
    """Like GameState: it never changes, and play() returns a new one."""
    __slots__ = ("geometry", "black", "white", "to_play", "passes", "komi", "seen", "captures_so_far")

    def __init__(self, geometry: Geometry, black: Bits, white: Bits, to_play: Color, passes: int,
                 komi: float, seen: frozenset[int], captures_so_far: bool):
        self.geometry, self.black, self.white = geometry, black, white
        self.to_play, self.passes, self.komi = to_play, passes, komi
        self.seen = seen  # every board so far, as one integer: black, then white
        self.captures_so_far = captures_so_far  # if False, no board can come back

    @classmethod
    def from_state(cls, state: GameState) -> "FastState":
        geometry = geometry_of(state.board.size)

        def bits(points, color: Color) -> Bits:
            return sum(1 << point for point, stone in enumerate(points) if stone == color)
        points = state.board.points
        seen = frozenset(bits(board, BLACK) | bits(board, WHITE) << geometry.points
                         for board in state.seen_boards)
        # Without captures, every board has one more stone than the one before it.
        stones = len(points) - points.count(EMPTY)
        return cls(geometry, bits(points, BLACK), bits(points, WHITE), state.to_play, state.passes,
                   state.komi, seen, captures_so_far=stones != len(seen) - 1)

    def is_over(self) -> bool:
        return self.passes >= 2

    def captured_by(self, stone: Bits, enemy: Bits) -> Bits:
        """The enemy stones that a stone on this empty point would capture."""
        geometry = self.geometry
        captured = 0
        to_check = geometry.neighbors[stone] & enemy
        if to_check:
            other_empty = geometry.all & ~(self.black | self.white | stone)
            while to_check:
                group = geometry.spread(to_check & -to_check, enemy)
                if not geometry.next_to(group) & other_empty:
                    captured |= group
                to_check &= ~group
        return captured

    def legal_moves(self) -> list[Point]:
        return [] if self.is_over() else list_moves(self.legal_points())

    def legal_points(self) -> Bits:
        """The legal moves apart from passing, which is always allowed."""
        geometry = self.geometry
        own, enemy = (self.black, self.white) if self.to_play == BLACK else (self.white, self.black)
        empty = geometry.all & ~(own | enemy)
        # With an empty point next to it, a stone has a liberty: it can't be suicide.
        legal = empty & geometry.next_to(empty)
        surrounded = empty & ~legal
        while surrounded:
            stone = surrounded & -surrounded
            surrounded ^= stone
            friends = geometry.neighbors[stone] & own
            group = geometry.spread(stone, own) if friends else stone
            if geometry.next_to(group) & empty & ~stone or self.captured_by(stone, enemy):
                legal |= stone
        if self.captures_so_far:
            legal = self.without_ko(legal, own, enemy)
        return legal

    def without_ko(self, legal: Bits, own: Bits, enemy: Bits) -> Bits:
        """Remove the moves that would repeat an earlier board."""
        to_check = legal
        while to_check:
            stone = to_check & -to_check
            to_check ^= stone
            if self.board_after(stone, own, enemy) in self.seen:
                legal ^= stone
        return legal

    def board_after(self, stone: Bits, own: Bits, enemy: Bits) -> int:
        own, enemy = own | stone, enemy & ~self.captured_by(stone, enemy)
        black, white = (own, enemy) if self.to_play == BLACK else (enemy, own)
        return black | white << self.geometry.points

    def play(self, move: Point) -> "FastState":
        """Play a move that is known to be legal: it isn't checked again."""
        if move == PASS:
            return FastState(self.geometry, self.black, self.white, -self.to_play, self.passes + 1,
                             self.komi, self.seen, self.captures_so_far)
        stone = 1 << move
        if self.to_play == BLACK:
            captured = self.captured_by(stone, self.white)
            black, white = self.black | stone, self.white & ~captured
        else:
            captured = self.captured_by(stone, self.black)
            black, white = self.black & ~captured, self.white | stone
        return FastState(self.geometry, black, white, -self.to_play, 0, self.komi,
                         self.seen | {black | white << self.geometry.points},
                         self.captures_so_far or captured != 0)

    def winner(self) -> Color:
        geometry = self.geometry
        margin = self.black.bit_count() - self.white.bit_count() - self.komi
        empty = geometry.all & ~(self.black | self.white)
        while empty:
            region = geometry.spread(empty & -empty, empty)
            empty ^= region
            border = geometry.next_to(region)
            touches_black, touches_white = border & self.black, border & self.white
            if touches_black and not touches_white:
                margin += region.bit_count()
            elif touches_white and not touches_black:
                margin -= region.bit_count()
        return BLACK if margin > 0 else WHITE if margin < 0 else EMPTY
