"""Our 5x5 network on 7x7 against three levels of KataGo, with the same time per move.

Run with: uv run python experiments/13_katago/run.py   (with nothing else running)
"""
import json
import random
import time
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import torch

from alphazero_go.evaluation.elo import Entrant, new_thinker
from alphazero_go.game.gorules import BLACK, GameState
from alphazero_go.players.katago import FOLDER as KATAGO
from alphazero_go.players.katago import KataGo
from alphazero_go.training.self_play import choose_move

FOLDER = Path(__file__).parent
OURS = FOLDER.parent / "10_more_layers/runs/4_layers_0.pt"  # the first of the 5x5 ratings
LEVELS = {  # KataGo's smallest kind of network, at three moments of its training
    "early": "kata1-b6c96-s938496-d1208807.txt.gz",
    "middle": "kata1-b6c96-s8982784-d2082583.txt.gz",
    "late": "kata1-b6c96-s95425792-d14091095.txt.gz",
}
SIZE, KOMI, SECONDS, GAMES = 7, 9.5, 0.25, 40

start_katago = lru_cache(maxsize=1)(KataGo)  # each process keeps one open, for all its games


def play_game(game: int, level: str) -> dict:
    """Our network is Black in even-numbered games."""
    torch.set_num_threads(1)  # there is already one game on every core
    rng = random.Random(f"13-{level}-{game}")
    think = new_thinker(Entrant("fast", str(OURS)), SIZE, SECONDS, rng)
    katago = start_katago(KATAGO / "networks" / LEVELS[level])
    katago.new_game(SIZE, KOMI, SECONDS)
    state = GameState.new_game(SIZE, KOMI)
    our_turn = game % 2
    moves, ours, theirs = [], [], []
    seconds = [0.0, 0.0]
    while not state.is_over():
        start = time.perf_counter()
        if len(moves) % 2 == our_turn:
            root, simulations = think(state)
            move = choose_move(root, len(moves), rng)
            ours.append(simulations)
            seconds[0] += time.perf_counter() - start
            katago.tell(state.to_play, move)
        else:
            move, simulations = katago.choose(state.to_play)
            theirs.append(simulations)
            seconds[1] += time.perf_counter() - start
        moves.append(move)
        state = state.play(move)
    return {"we_are_black": our_turn == 0, "we_won": (state.winner() == BLACK) == (our_turn == 0),
            "moves": moves, "simulations": [sum(ours) / len(ours), sum(theirs) / len(theirs)],
            "seconds_per_move": [seconds[0] / len(ours), seconds[1] / len(theirs)]}


def main() -> None:
    results = {}
    for level in LEVELS:
        start = time.perf_counter()
        with Pool(8) as pool:
            games = pool.map(partial(play_game, level=level), range(GAMES), chunksize=1)
        results[level] = games
        black, white = games[0::2], games[1::2]

        def average(key: str, side: int) -> float:
            return sum(game[key][side] for game in games) / len(games)
        print(f"against KataGo {level}: {sum(game['we_won'] for game in games)} of {len(games)} "
              f"(as Black {sum(game['we_won'] for game in black)}/{len(black)}, "
              f"as White {sum(game['we_won'] for game in white)}/{len(white)}); "
              f"simulations per move {average('simulations', 0):.0f} vs {average('simulations', 1):.0f}; "
              f"seconds per move {average('seconds_per_move', 0):.3f} vs {average('seconds_per_move', 1):.3f}; "
              f"{sum(len(game['moves']) for game in games) / len(games):.0f} moves per game; "
              f"{time.perf_counter() - start:.0f} s", flush=True)
        (FOLDER / "games.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
