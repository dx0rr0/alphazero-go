"""Plain MCTS plays against itself, and we save what the network should learn from each position.

Run with: uv run python experiments/06_network_size/generate.py
"""
import random
import time
from multiprocessing import Pool
from pathlib import Path

import torch

from alphazero_go.game.gorules import GameState
from alphazero_go.network.network import encode
from alphazero_go.players.players import make_random_player
from alphazero_go.search.mcts import search

GAMES = 800
SIMULATIONS = 100
KOMI = 0.5  # nearly even between these players, so the results are worth predicting
VARIED_MOVES = 6  # the first moves are drawn in proportion to their visits, so games differ
PROCESSES = 8
DATA = Path(__file__).parent / "games.pt"


def play_one(game_number: int) -> tuple[list[GameState], list[list[float]], int]:
    """One game: its positions, the share of visits of every move in each one, and the winner."""
    rng = random.Random(f"network-size-{game_number}")
    rollout_player = make_random_player(rng)
    state = GameState.new_game(5, KOMI)
    states, shares = [], []
    while not state.is_over():
        children = search(state, SIMULATIONS, rollout_player, rng).children
        visits = [0] * 26
        for move, child in children.items():
            visits[move] = child.visits  # PASS is -1, the last one
        states.append(state)
        shares.append([count / sum(visits) for count in visits])
        moves = list(children)
        if len(states) <= VARIED_MOVES:
            move = rng.choices(moves, [children[move].visits for move in moves])[0]
        else:
            move = max(moves, key=lambda move: children[move].visits)
        state = state.play(move)
    return states, shares, state.winner()


def main() -> None:
    start = time.perf_counter()
    with Pool(PROCESSES) as pool:
        games = pool.map(play_one, range(GAMES), chunksize=1)
    stones, to_play, passed = encode([state for states, _, _ in games for state in states])
    torch.save({
        "stones": stones, "to_play": to_play, "passed": passed,
        "shares": torch.tensor([share for _, shares, _ in games for share in shares]),
        "winner": torch.tensor([float(winner) for states, _, winner in games for _ in states]),
        "game": torch.tensor([number for number, (states, _, _) in enumerate(games) for _ in states]),
    }, DATA)
    black_wins = sum(winner == 1 for _, _, winner in games)
    print(f"{len(games)} games, {len(stones)} positions, Black won {black_wins}, "
          f"{time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
