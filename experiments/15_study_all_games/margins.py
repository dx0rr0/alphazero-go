"""By how many points do we lose to KataGo late? How often do we end without a single point?

Run with: uv run python experiments/15_study_all_games/margins.py   (after run.py play)
"""
import json
from pathlib import Path

from alphazero_go.evaluation.against_katago import KOMI, SIZE
from alphazero_go.game.gorules import GameState

FOLDER = Path(__file__).parent


def our_points(game: dict) -> int:
    state = GameState.new_game(SIZE, KOMI)
    for move in game["moves"]:
        state = state.play(move)
    return state.board.area_score()[0 if game["we_are_black"] else 1]


if __name__ == "__main__":
    before = json.loads((FOLDER.parent / "13_katago/games.json").read_text())
    now = json.loads((FOLDER / "games.json").read_text())
    matches = {"5x5 network, no 7x7 training, against KataGo late": before["late"],
               **{name: games for name, games in now.items() if "KataGo" in name}}
    for name, games in matches.items():
        points = [our_points(game) for game in games]
        print(f"{name}: {points.count(0)} of {len(points)} games without a single point")
