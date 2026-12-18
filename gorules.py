"""Go rules engine.

Piece 1: the board, groups and liberties.
Piece 2: playing a move (steps 1-4 of the move procedure in notes.md).
Piece 3: GameState: whose turn, ko (step 5), passes and the end of the game.
Piece 4: scoring (Tromp-Taylor area) on Board, komi and the winner on GameState.

How points are numbered: 0 .. size*size - 1, row by row from the top.
On a 5x5 board A5 is 0, E5 is 4, A4 is 5, ... E1 is 24:

        A  B  C  D  E
    5   0  1  2  3  4
    4   5  6  7  8  9
    3  10 11 12 13 14
    2  15 16 17 18 19
    1  20 21 22 23 24
"""

from typing import TypeAlias

Point: TypeAlias = int  # an index 0 .. size*size - 1 (see the table above)
Color: TypeAlias = int  # EMPTY, BLACK or WHITE

EMPTY, BLACK, WHITE = 0, 1, -1  # WHITE == -BLACK, so "the opponent of color" is just -color
SYMBOLS = {EMPTY: ".", BLACK: "X", WHITE: "O"}
COLUMNS = "ABCDEFGHJKLMNOPQRST"  # Go boards skip the letter I (too easy to confuse with J)
PASS = -1  # the "pass" move: not a point on the board


class IllegalMove(Exception):
    pass


class Board:
    def __init__(self, size: int):
        self.size = size
        self.points: list[Color] = [EMPTY] * (size * size)

    def copy(self) -> "Board":
        new = Board(self.size)
        new.points = self.points.copy()
        return new

    # ---- names like "C4" <-> point numbers ---------------------------------

    def to_point(self, name: str) -> Point:
        column = COLUMNS.index(name[0].upper())
        row_from_bottom = int(name[1:])
        return (self.size - row_from_bottom) * self.size + column

    def to_name(self, point: Point) -> str:
        row, column = divmod(point, self.size)
        return f"{COLUMNS[column]}{self.size - row}"

    # ---- the two building blocks ---------------------------------------------

    def neighbors(self, point: Point) -> list[Point]:
        """The points directly up, down, left and right of point: 2 to 4 of them."""
        row, column = divmod(point, self.size)
        result = []
        if row > 0:
            result.append(point - self.size)  # up
        if row < self.size - 1:
            result.append(point + self.size)  # down
        if column > 0:
            result.append(point - 1)  # left
        if column < self.size - 1:
            result.append(point + 1)  # right
        return result

    def group_and_liberties(self, point: Point) -> tuple[set[Point], set[Point]]:
        """Start at the stone on point and spread to every touching stone of the same colour
        (a "flood fill"). Returns (the set of points in the group, the set of its liberties)."""
        color = self.points[point]
        group = {point}
        liberties = set()
        to_visit = [point]
        while to_visit:
            current = to_visit.pop()
            for neighbor in self.neighbors(current):
                if self.points[neighbor] == EMPTY:
                    liberties.add(neighbor)
                elif self.points[neighbor] == color and neighbor not in group:
                    group.add(neighbor)
                    to_visit.append(neighbor)
        return group, liberties

    # ---- playing a move --------------------------------------------------------

    def play(self, point: Point, color: Color) -> set[Point]:
        """Steps 1-4 of the move procedure. Changes the board and returns the captured points.
        If the move is illegal, raises IllegalMove and leaves the board as it was."""
        # 1. The point must be empty.
        if self.points[point] != EMPTY:
            raise IllegalMove(f"{self.to_name(point)} is not empty")

        # 2. Place the stone.
        self.points[point] = color

        # 3. Remove enemy groups touching the point that now have no liberties.
        captured = set()
        for neighbor in self.neighbors(point):
            if self.points[neighbor] == -color:
                group, liberties = self.group_and_liberties(neighbor)
                if not liberties:
                    captured |= group
        for stone in captured:
            self.points[stone] = EMPTY

        # 4. Suicide: the new stone's group must have at least one liberty.
        #    A capture always frees a point next to the new stone, so only check when nothing was captured.
        if not captured:
            _, liberties = self.group_and_liberties(point)
            if not liberties:
                self.points[point] = EMPTY  # undo step 2 (step 3 removed nothing)
                raise IllegalMove(f"{self.to_name(point)} is suicide")

        return captured

    # ---- scoring (Tromp-Taylor area) -------------------------------------------

    def empty_region(self, point: Point) -> tuple[set[Point], set[Color]]:
        """The same flood fill as group_and_liberties, but over EMPTY points.
        Returns (the connected empty points, the set of colours that touch the region)."""
        region = {point}
        touches = set()
        to_visit = [point]
        while to_visit:
            current = to_visit.pop()
            for neighbor in self.neighbors(current):
                if self.points[neighbor] == EMPTY:
                    if neighbor not in region:
                        region.add(neighbor)
                        to_visit.append(neighbor)
                else:
                    touches.add(self.points[neighbor])
        return region, touches

    def area_score(self) -> tuple[int, int]:
        """(black, white): each side's stones plus the empty regions touched only by that side.
        Regions touched by both colours, or by none, count for nobody."""
        black = self.points.count(BLACK)
        white = self.points.count(WHITE)
        counted = set()
        for point in range(len(self.points)):
            if self.points[point] != EMPTY or point in counted:
                continue
            region, touches = self.empty_region(point)
            counted |= region
            if touches == {BLACK}:
                black += len(region)
            elif touches == {WHITE}:
                white += len(region)
        return black, white

    # ---- drawing boards like the ones in our lessons -------------------------

    @classmethod
    def from_diagram(cls, text: str) -> "Board":
        """Build a board from a drawing like:
                A B C D E
            5   . X O . .
            4   . X O . .
            ...
        """
        rows = []
        for line in text.strip().splitlines():
            tokens = line.split()
            if tokens and tokens[0].isdigit():  # skip the "A B C D E" header
                rows.append(tokens[1:])
        board = cls(len(rows))
        color_of = {symbol: color for color, symbol in SYMBOLS.items()}
        for row, symbols in enumerate(rows):
            for column, symbol in enumerate(symbols):
                board.points[row * board.size + column] = color_of[symbol]
        return board

    def __str__(self) -> str:
        lines = ["    " + " ".join(COLUMNS[: self.size])]
        for row in range(self.size):
            row_colors = self.points[row * self.size : (row + 1) * self.size]
            lines.append(f"{self.size - row:<4}" + " ".join(SYMBOLS[c] for c in row_colors))
        return "\n".join(lines)


class GameState:
    """Where we are in a game: the stones, whose turn it is, and the history ko needs.

    A GameState never changes. play() returns a NEW GameState, so the tree search can
    try a move and still have the old state to come back to.
    """

    def __init__(self, board: Board, to_play: Color = BLACK,
                 seen_boards: frozenset = None, passes: int = 0, komi: float = 0.0):
        self.board = board
        self.to_play = to_play
        self.komi = komi  # extra points for White, agreed before the game
        # Every board seen so far in the game (as tuples, because lists can't go in a set).
        self.seen_boards = seen_boards if seen_boards is not None else frozenset([tuple(board.points)])
        self.passes = passes  # passes in a row; two means the game is over

    @classmethod
    def new_game(cls, size: int, komi: float = 0.0) -> "GameState":
        return cls(Board(size), komi=komi)

    def is_over(self) -> bool:
        return self.passes >= 2

    def play(self, move: Point) -> "GameState":
        """Play move (a point, or PASS) for the player to move. Returns the next state.
        Raises IllegalMove if the move breaks any rule."""
        if self.is_over():
            raise IllegalMove("the game is over")

        if move == PASS:
            return GameState(self.board, -self.to_play, self.seen_boards, self.passes + 1, self.komi)

        board = self.board.copy()
        board.play(move, self.to_play)  # steps 1-4; raises IllegalMove

        # 5. Ko (positional superko): the new board must never have appeared before.
        new_board = tuple(board.points)
        if new_board in self.seen_boards:
            raise IllegalMove(f"{board.to_name(move)} repeats an earlier position (ko)")

        return GameState(board, -self.to_play, self.seen_boards | {new_board}, 0, self.komi)

    def legal_moves(self) -> list[Point]:
        """Every move the player to move may make. Passing is always allowed."""
        if self.is_over():
            return []
        moves = []
        for point in range(len(self.board.points)):
            if self.board.points[point] == EMPTY:
                try:
                    self.play(point)
                    moves.append(point)
                except IllegalMove:
                    pass
        return moves + [PASS]

    def score(self) -> float:
        """Black's area minus White's area minus komi: positive means Black is ahead."""
        black, white = self.board.area_score()
        return black - white - self.komi

    def winner(self) -> Color:
        """Who wins if the game is scored now: BLACK, WHITE, or EMPTY for a draw."""
        margin = self.score()
        if margin > 0:
            return BLACK
        if margin < 0:
            return WHITE
        return EMPTY
