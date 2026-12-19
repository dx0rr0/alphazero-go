"""Did the network ever see groups with two eyes while it trained? And did it learn from them?

Replays exactly the self-play games experiment 8 trained on (same weights, same random numbers),
finds the positions where White has stones that can never be captured, and asks the final network
who wins there. At komi 24.5 Black needs the whole board, so White wins unless it fills its own eyes.

Run after experiment 8, with: uv run python experiments/09_two_eyes/run.py
"""
import json
import pickle
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch

from alphazero_go.game.gorules import BLACK, WHITE, Board, GameState
from alphazero_go.game.life import safe_stones
from alphazero_go.network.network import encode, load_network
from alphazero_go.training.loop import TrainingSettings, play_one

RUN = Path(__file__).parents[1] / "08_eight_versions" / "runs" / "eight_versions"

# White has two eyes, D2 and E1, with few Black stones on the board. Black to move.
EARLY_LIFE = """
    5  . . X . .
    4  . X . X .
    3  . . X O O
    2  . X O . O
    1  . . O O ."""


def replay_training() -> tuple[list[list], list[int]]:
    """Every game of the training, and the iteration it belongs to."""
    saved = json.loads((RUN / "log.json").read_text())
    settings = TrainingSettings(**saved["settings"])
    games, iterations = [], []
    with Pool(settings.processes) as pool:
        for entry in saved["log"]:
            number = entry["iteration"]
            network = load_network(RUN / f"{number - 1:04}.pt")
            weights = {name: values.numpy() for name, values in network.state_dict().items()}
            first = (number - 1) * settings.games
            played = pool.map(partial(play_one, weights=weights, settings=settings),
                              range(first, first + settings.games), chunksize=1)
            same = sum(len(game) for game in played) == entry["cards"]
            if not same:
                print(f"iteration {number}: NOT the same games as in the training")
            games += played
            iterations += [number] * settings.games
    return games, iterations


def values(network, states: list[GameState]) -> torch.Tensor:
    with torch.inference_mode():
        return network(*encode(states))[1]


def main() -> None:
    saved_games = Path(__file__).parent / "games.pkl"  # local: the replay takes about 5 minutes
    if not saved_games.exists():
        saved_games.write_bytes(pickle.dumps(replay_training()))
    games, iterations = pickle.loads(saved_games.read_bytes())
    last = max(iterations)
    network = load_network(RUN / f"{last:04}.pt")
    safe_games, safe_cards, lost_anyway = 0, 0, []
    recent = []  # (stones on the board, is White safe?, card) of the last 10 iterations
    for game, iteration in zip(games, iterations):
        is_safe = [bool(safe_stones(card.state.board, WHITE)) for card in game]
        safe_games += any(is_safe)
        safe_cards += sum(is_safe)
        if any(is_safe) and game[0].winner == BLACK:
            lost_anyway.append(iteration)
        if iteration > last - 10:
            recent += [(sum(point != 0 for point in card.state.board.points), safe, card)
                       for card, safe in zip(game, is_safe)]
    print(f"{len(games)} games, {sum(map(len, games))} positions; White has safe stones in "
          f"{safe_games} games and {safe_cards} positions")
    print(f"White filled its own eyes and lost {len(lost_anyway)} of those games, in iterations {lost_anyway}")

    print("\nFinal network's value on the positions of the last 10 iterations (-1 = White wins):")
    for low, high in [(0, 9), (10, 12), (13, 15), (16, 18), (19, 25)]:
        group = [(safe, card) for stones, safe, card in recent if low <= stones <= high]
        print(f"  {low:2}-{high:2} stones on the board, {len(group)} positions")
        for name, cards in [("White safe", [card for safe, card in group if safe]),
                            ("White not safe, Black won", [card for safe, card in group if not safe and card.winner == BLACK])]:
            if cards:
                answers = values(network, [card.state for card in cards])
                print(f"     {name}: {len(cards):5} positions, average value {answers.mean():+.2f}, "
                      f"says Black is ahead in {100 * (answers > 0).float().mean():.0f}%")

    early = GameState(Board.from_diagram(EARLY_LIFE), BLACK, komi=24.5)
    assert safe_stones(early.board, WHITE)
    print(f"\nEarly life, two eyes at D2 and E1: value {values(network, [early]).item():+.2f}")


if __name__ == "__main__":
    main()
