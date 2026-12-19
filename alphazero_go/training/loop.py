"""The loop: play against itself, study the cards, repeat with the improved network."""
import json
import random
import time
from collections import deque
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import torch

from alphazero_go.network.network import PolicyValueNet, save_network
from alphazero_go.search.fast_search import make_fast_evaluator
from alphazero_go.training.self_play import Card, play_against_itself
from alphazero_go.training.study import eight_versions, join, measure, study, to_batch


class TrainingSettings(NamedTuple):
    minutes: float  # of playing and studying; it finishes the iteration it is in
    simulations: int = 50  # per move in self-play
    games: int = 40  # per iteration
    validation_games: int = 4  # of those, how many are kept apart to check for memorizing
    keep_iterations: int = 10  # older cards are forgotten: they come from a weaker network
    steps: int = 100  # handfuls of cards studied per iteration
    handful: int = 256
    learning_rate: float = 3e-3
    eight_versions: bool = False  # also study every card turned and mirrored
    filters: int = 32
    layers: int = 2
    size: int = 5
    komi: float = 24.5
    seed: int = 0
    processes: int = 8


def play_one(game_number: int, weights: dict, settings: TrainingSettings) -> list[Card]:
    """One self-play game, in its own process."""
    torch.set_num_threads(1)  # there is already one game on every core
    network = PolicyValueNet(settings.filters, settings.layers)
    network.load_state_dict({name: torch.from_numpy(values) for name, values in weights.items()})
    rng = random.Random(f"{settings.seed}-{game_number}")
    return play_against_itself(make_fast_evaluator(network, settings.size), settings.simulations,
                               settings.size, settings.komi, rng)


def train(settings: TrainingSettings, folder: Path) -> list[dict]:
    """Start from random weights. Saves in the folder the network after every iteration
    (0000.pt is the untrained one) and log.json, with one entry per iteration."""
    folder.mkdir(parents=True, exist_ok=True)
    for old_file in folder.glob("*.pt"):
        old_file.unlink()
    torch.manual_seed(settings.seed)
    network = PolicyValueNet(settings.filters, settings.layers)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    generator = torch.Generator().manual_seed(settings.seed)
    save_network(network, folder / "0000.pt")

    recent_training = deque(maxlen=settings.keep_iterations)
    recent_validation = deque(maxlen=settings.keep_iterations)
    log = []
    seconds_playing = seconds_studying = 0.0
    with Pool(settings.processes) as pool:
        pool.map(abs, range(settings.processes))  # wait for the processes before the clock starts
        while seconds_playing + seconds_studying < 60 * settings.minutes:
            # 1. Play (slow). Every game uses the same weights.
            start = time.perf_counter()
            weights = {name: values.numpy() for name, values in network.state_dict().items()}
            first_game = len(log) * settings.games
            games = pool.map(partial(play_one, weights=weights, settings=settings),
                             range(first_game, first_game + settings.games), chunksize=1)
            seconds_playing += time.perf_counter() - start

            # 2. Study (fast). Whole games are kept apart, because positions of one game look alike.
            start = time.perf_counter()
            apart = settings.validation_games
            recent_validation.append(to_batch([card for game in games[:apart] for card in game]))
            recent_training.append(to_batch([card for game in games[apart:] for card in game]))
            training = join(list(recent_training))
            to_study = eight_versions(training) if settings.eight_versions else training
            study(network, optimizer, to_study, settings.steps, settings.handful, generator)
            seconds_studying += time.perf_counter() - start

            training_loss = measure(network, training)
            validation_loss = measure(network, join(list(recent_validation)))
            log.append({
                "iteration": len(log) + 1,
                "minutes": (seconds_playing + seconds_studying) / 60,
                "minutes_playing": seconds_playing / 60,
                "games": first_game + settings.games,
                "cards": sum(len(game) for game in games),
                "white_wins": sum(game[0].winner == -1 for game in games) / len(games),
                "training_policy": training_loss[0], "training_value": training_loss[1],
                "validation_policy": validation_loss[0], "validation_value": validation_loss[1],
            })
            save_network(network, folder / f"{len(log):04}.pt")
            (folder / "log.json").write_text(json.dumps({"settings": settings._asdict(), "log": log}, indent=1))
    return log
