"""KataGo as an opponent. It's a separate program: we write commands to it and read its answers
(the Go Text Protocol, GTP). experiments/13_katago/README.md says how to get it.
"""
import re
import subprocess
from pathlib import Path

from alphazero_go.game.gorules import BLACK, PASS, Color, Point

FOLDER = Path(__file__).parents[2] / "engines/katago"  # not in the repository
CONFIG = Path(__file__).parent / "katago.cfg"
COLUMNS = "ABCDEFGHJKLMNOPQRST"  # Go programs skip the I


def to_text(move: Point, size: int) -> str:
    if move == PASS:
        return "pass"
    row, column = divmod(move, size)
    return f"{COLUMNS[column]}{size - row}"


def to_move(text: str, size: int) -> Point:
    if text.lower() == "pass":
        return PASS
    return (size - int(text[1:])) * size + COLUMNS.index(text[0].upper())


class KataGo:
    """One running KataGo. It keeps its own board, so it must be told every move."""

    def __init__(self, network: Path | str):
        self.process = subprocess.Popen(
            [FOLDER / "program/katago.exe", "gtp", "-config", CONFIG, "-model", network],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.size = 0

    def ask(self, command: str) -> str:
        """Send a command and wait for its answer, which ends with an empty line."""
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        lines = []
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"KataGo stopped at: {command}")
            if line.strip():
                lines.append(line.strip())
            elif lines:
                break
        if not lines[0].startswith("="):
            raise RuntimeError(f"KataGo refused {command}: {lines}")
        return "\n".join(lines)[1:].strip()

    def new_game(self, size: int, komi: float, seconds: float) -> None:
        self.size = size
        for command in (f"boardsize {size}", "clear_board", "clear_cache", f"komi {komi}",
                        f"kata-set-param maxTime {seconds}"):
            self.ask(command)

    def tell(self, color: Color, move: Point) -> None:
        """The opponent's move."""
        self.ask(f"play {color_name(color)} {to_text(move, self.size)}")

    def choose(self, color: Color) -> tuple[Point, int]:
        """Think, and play the move on its own board too. Returns it with the simulations."""
        answer = self.ask(f"kata-genmove_analyze {color_name(color)} 100000 rootInfo true")
        visits = re.findall(r"rootInfo .*?\bvisits (\d+)", answer)
        return to_move(re.search(r"^play (\S+)", answer, re.MULTILINE)[1], self.size), int(visits[-1]) if visits else 0

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=10)


def color_name(color: Color) -> str:
    return "b" if color == BLACK else "w"
