"""Which stones can never be captured, even if their owner passes for the rest of the game.

This is Benson's algorithm. An area surrounded by one colour is "vital" for a group when every
empty point of the area touches the group. A group with two vital areas is safe: the opponent
would have to fill both, and can't fill the last point of either. The classic case is two eyes.
"""
from alphazero_go.game.gorules import EMPTY, Board, Color, Point


def _areas(board: Board, color: Color, of_color: bool) -> list[frozenset[Point]]:
    """Connected areas made only of `color` (its groups), or only of everything else."""
    areas, seen = [], set()
    for start in range(len(board.points)):
        if start in seen or (board.points[start] == color) != of_color:
            continue
        area, to_visit = {start}, [start]
        while to_visit:
            for neighbor in board.neighbors(to_visit.pop()):
                if neighbor not in area and (board.points[neighbor] == color) == of_color:
                    area.add(neighbor)
                    to_visit.append(neighbor)
        seen |= area
        areas.append(frozenset(area))
    return areas


def safe_stones(board: Board, color: Color) -> set[Point]:
    groups = _areas(board, color, of_color=True)
    surrounded = _areas(board, color, of_color=False)
    touching = {group: {neighbor for stone in group for neighbor in board.neighbors(stone)} for group in groups}
    while True:
        safe = [group for group in groups
                if sum(all(point in touching[group] for point in area if board.points[point] == EMPTY)
                       for area in surrounded) >= 2]
        # An area only protects if every group around it is safe too.
        unsafe = [group for group in groups if group not in safe]
        protected = [area for area in surrounded if not any(touching[group] & area for group in unsafe)]
        if len(safe) == len(groups) and len(protected) == len(surrounded):
            return set().union(*groups)
        groups, surrounded = safe, protected
