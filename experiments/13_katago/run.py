"""Our 5x5 network on 7x7 against three levels of KataGo, with the same time per move.

Run with: uv run python experiments/13_katago/run.py   (with nothing else running)
"""
import json
from pathlib import Path

from alphazero_go.evaluation.against_katago import LEVELS, describe, play_katago_match

FOLDER = Path(__file__).parent
OURS = FOLDER.parent / "10_more_layers/runs/4_layers_0.pt"  # the first of the 5x5 ratings


def main() -> None:
    results = {}
    for level in LEVELS:
        results[level] = play_katago_match(OURS, level)
        print(f"against KataGo {level}: {describe(results[level])}", flush=True)
    (FOLDER / "games.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
