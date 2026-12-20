"""Training on 7x7: is it better to start from our 5x5 network or from zero?

Run with: uv run python experiments/14_training_7x7/run.py train    (with nothing else running)
          uv run python experiments/14_training_7x7/run.py play     (after train)
To continue the training from zero up to 10 minutes: ... run.py train --only "from zero" --minutes 10 --resume
"""
import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from alphazero_go.evaluation.against_katago import KOMI, SECONDS, SIZE, describe, play_katago_match
from alphazero_go.evaluation.elo import Entrant, play_timed_game
from alphazero_go.training.loop import TrainingSettings, train

FOLDER = Path(__file__).parent
RUNS = FOLDER / "runs"
START = {"from 5x5": FOLDER.parent / "10_more_layers/runs/4_layers_0.pt", "from zero": None}
KATAGO_LEVELS = ("early", "middle")
DIRECT_GAMES = 80


def folder_of(name: str) -> Path:
    return RUNS / name.replace(" ", "_")


def last_network(name: str) -> Path:
    log = json.loads((folder_of(name) / "log.json").read_text())["log"]
    return folder_of(name) / f"{len(log):04}.pt"


def train_both(names: list[str], minutes: float, resume: bool) -> None:
    settings = TrainingSettings(minutes=minutes, simulations=100, eight_versions=True, layers=4,
                                size=SIZE, komi=KOMI)
    for name in names:
        log = train(settings, folder_of(name), START[name], resume)
        last = log[-1]
        print(f"{name}: {len(log)} iterations, {last['games']} games, {last['minutes']:.1f} min "
              f"({last['minutes_playing']:.1f} playing)", flush=True)
        for entry in [*log[:3], *log[5::6], last]:
            print(f"  {entry['iteration']:3}: {entry['cards'] / settings.games:.0f} moves per game, "
                  f"White wins {entry['white_wins']:.0%}, policy {entry['training_policy']:.3f} / "
                  f"{entry['validation_policy']:.3f}, value {entry['training_value']:.3f} / "
                  f"{entry['validation_value']:.3f}", flush=True)


def play(names: list[str]) -> None:
    path = FOLDER / "games.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for level in KATAGO_LEVELS:
        for name in names:
            network = last_network(name)
            games = play_katago_match(network, level)
            results[f"{name} ({network.stem}) against KataGo {level}"] = games
            print(f"{name} ({network.stem}) against KataGo {level}: {describe(games)}", flush=True)
    first, second = START
    entrants = {name: Entrant("fast", str(last_network(name))) for name in START}
    jobs = [((first, second) if game % 2 == 0 else (second, first)) + (f"14-{game}",)
            for game in range(DIRECT_GAMES)]
    with Pool(8) as pool:
        games = pool.map(partial(play_timed_game, entrants=entrants, seconds=SECONDS, size=SIZE, komi=KOMI),
                         jobs, chunksize=1)
    as_black = sum(game.black_won for game in games[0::2])
    as_white = sum(not game.black_won for game in games[1::2])
    networks = f"{first} ({last_network(first).stem}) against {second} ({last_network(second).stem})"
    results[networks] = [game._asdict() for game in games]
    print(f"{networks}: {as_black + as_white}/{DIRECT_GAMES} "
          f"(as Black {as_black}/{DIRECT_GAMES // 2}, as White {as_white}/{DIRECT_GAMES // 2})", flush=True)
    path.write_text(json.dumps(results) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "play"))
    parser.add_argument("--only", choices=START)
    parser.add_argument("--minutes", type=float, default=5, help="in total, also when it continues")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    names = [args.only] if args.only else list(START)
    if args.action == "train":
        train_both(names, args.minutes, args.resume)
    else:
        play(names)


if __name__ == "__main__":
    main()
