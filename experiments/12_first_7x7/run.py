"""Can a network trained only on 5x5 play 7x7? Against three opponents, komi 9.5, with a time per move.

Run with: uv run python experiments/12_first_7x7/run.py   (with nothing else running)
"""
import json
import random
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import torch

from alphazero_go.evaluation.elo import Entrant, new_thinker
from alphazero_go.game.gorules import BLACK, GameState
from alphazero_go.network.network import PolicyValueNet, save_network
from alphazero_go.training.self_play import choose_move

FOLDER = Path(__file__).parent
TRAINED = FOLDER.parent / "10_more_layers/runs/4_layers_0.pt"  # the first of the 5x5 ratings
UNTRAINED = FOLDER / "untrained.pt"
SIZE, KOMI = 7, 9.5
SECONDS = 0.25  # per move


class Opponent(NamedTuple):
    entrant: Entrant
    seconds: float  # per move
    games: int


OPPONENTS = {
    "plain MCTS, same time": Opponent(Entrant("plain"), SECONDS, 40),
    "untrained network, same time": Opponent(Entrant("fast", str(UNTRAINED)), SECONDS, 40),
    "plain MCTS, 10 times the time": Opponent(Entrant("plain"), 10 * SECONDS, 24),
}


def play_game(game: int, opponent: Opponent) -> dict:
    """The trained network is Black in even-numbered games."""
    torch.set_num_threads(1)  # there is already one game on every core
    rng = random.Random(f"12-{opponent}-{game}")
    network_turn = game % 2
    thinkers = [new_thinker(opponent.entrant, SIZE, opponent.seconds, rng)] * 2
    thinkers[network_turn] = new_thinker(Entrant("fast", str(TRAINED)), SIZE, SECONDS, rng)
    state = GameState.new_game(SIZE, KOMI)
    moves, counts = [], ([], [])  # simulations of the network, and of its opponent
    while not state.is_over():
        turn = len(moves) % 2
        root, simulations = thinkers[turn](state)
        counts[turn != network_turn].append(simulations)
        move = choose_move(root, len(moves), rng)
        moves.append(move)
        state = state.play(move)
    network_won = (state.winner() == BLACK) == (network_turn == 0)
    return {"network_is_black": network_turn == 0, "network_won": network_won, "moves": moves,
            "simulations": [sum(side) / len(side) for side in counts]}


def main() -> None:
    torch.manual_seed(0)
    save_network(PolicyValueNet(filters=32, layers=4), UNTRAINED)
    results = {}
    with Pool(8) as pool:
        for name, opponent in OPPONENTS.items():
            start = time.perf_counter()
            games = pool.map(partial(play_game, opponent=opponent), range(opponent.games), chunksize=1)
            results[name] = games
            black, white = games[0::2], games[1::2]
            own, other = (sum(game["simulations"][side] for game in games) / len(games) for side in (0, 1))
            print(f"against {name}: {sum(game['network_won'] for game in games)} of {len(games)} "
                  f"(as Black {sum(game['network_won'] for game in black)}/{len(black)}, "
                  f"as White {sum(game['network_won'] for game in white)}/{len(white)}); "
                  f"simulations per move {own:.0f} vs {other:.0f}; "
                  f"{sum(len(game['moves']) for game in games) / len(games):.0f} moves per game; "
                  f"{time.perf_counter() - start:.0f} s", flush=True)
    (FOLDER / "games.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
