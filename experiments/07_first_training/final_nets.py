"""The two final networks: against each other, and against a much stronger plain MCTS.

Run after run.py, with: uv run python experiments/07_first_training/final_nets.py
"""
import random
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch

from alphazero_go.evaluation.match import NetworkSettings, Settings, play_match
from alphazero_go.game.gorules import BLACK, GameState
from alphazero_go.network.network import load_network
from alphazero_go.search.network_search import make_network_evaluator, search
from alphazero_go.training.self_play import choose_move

RUNS = Path(__file__).parent / "runs"
SIMULATIONS = 100  # for both networks, however they were trained
DIRECT_GAMES = 200
STRONG_MCTS = Settings(1600)
STRONG_GAMES = 40


def final_network(simulations: int) -> Path:
    return max((RUNS / f"{simulations}_simulations").glob("*.pt"))


def play_direct(game_number: int, first: Path, second: Path) -> tuple[bool, tuple]:
    """One game, with the first moves drawn in proportion to their visits. Without that,
    two networks would repeat the same game. The first network is Black in even games."""
    torch.set_num_threads(1)  # one game on every core
    rng = random.Random(f"direct-{game_number}")
    evaluators = [make_network_evaluator(load_network(path)) for path in (first, second)]
    first_is_black = game_number % 2 == 0
    if not first_is_black:
        evaluators.reverse()
    state, moves = GameState.new_game(5, 24.5), []
    while not state.is_over():
        root = search(state, SIMULATIONS, evaluators[len(moves) % 2])
        moves.append(choose_move(root, len(moves), rng))
        state = state.play(moves[-1])
    return (state.winner() == BLACK) == first_is_black, tuple(moves)


def main() -> None:
    with Pool(8) as pool:
        games = pool.map(partial(play_direct, first=final_network(50), second=final_network(100)),
                         range(DIRECT_GAMES), chunksize=1)
    won = [first_won for first_won, _ in games]
    print(f"trained with 50 vs trained with 100: {sum(won)}/{DIRECT_GAMES}, "
          f"as Black {sum(won[0::2])}/{len(won[0::2])}, as White {sum(won[1::2])}/{len(won[1::2])}; "
          f"{len({moves for _, moves in games})} different games", flush=True)
    for simulations in (50, 100):
        network = NetworkSettings(str(final_network(simulations)), SIMULATIONS)
        print(play_match(network, STRONG_MCTS, games=STRONG_GAMES, komi=24.5), flush=True)


if __name__ == "__main__":
    main()
