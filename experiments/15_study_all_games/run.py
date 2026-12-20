"""5 more minutes for the 7x7 network that started from zero: does it help to study all the games we have?

Run with: uv run python experiments/15_study_all_games/run.py train    (after experiment 14, with nothing else running)
          uv run python experiments/15_study_all_games/run.py play     (after train)
"""
import argparse
import json
import shutil
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from alphazero_go.evaluation.against_katago import KOMI, SECONDS, SIZE, describe, play_katago_match
from alphazero_go.evaluation.elo import Entrant, play_timed_game
from alphazero_go.training.loop import TrainingSettings, train

FOLDER = Path(__file__).parent
BEFORE = FOLDER.parent / "14_training_7x7/runs"
OWN = TrainingSettings(minutes=10, simulations=100, eight_versions=True, layers=4, size=SIZE, komi=KOMI)
# With all the games there are 2 to 4 times more cards, so it studies twice as many per round
ALL = OWN._replace(keep_iterations=1000, steps=200)
RUNS = {"own recent games": FOLDER / "runs/own_recent_games", "all games": FOLDER / "runs/all_games",
        "from 5x5": BEFORE / "from_5x5"}
KATAGO_MATCHES = [("own recent games", "middle", 80), ("all games", "middle", 80),
                  ("own recent games", "late", 40), ("all games", "late", 40), ("from 5x5", "late", 40)]
DIRECT_MATCHES = [("all games", "own recent games"), ("all games", "from 5x5")]
DIRECT_GAMES = 80


def last_network(name: str) -> Path:
    log = json.loads((RUNS[name] / "log.json").read_text())["log"]
    return RUNS[name] / f"{len(log):04}.pt"


def train_both() -> None:
    for name, settings, others in (("own recent games", OWN, None), ("all games", ALL, BEFORE / "from_5x5")):
        shutil.copytree(BEFORE / "from_zero", RUNS[name], dirs_exist_ok=True)  # both continue from here
        already = len(json.loads((RUNS[name] / "log.json").read_text())["log"])
        log = train(settings, RUNS[name], resume=True, also_study=others)
        last = log[-1]
        print(f"{name}: {len(log) - already} more iterations, {last['games']} games, "
              f"{last['minutes']:.1f} min ({last['minutes_playing']:.1f} playing)", flush=True)
        for entry in [*log[already - 1::6], last]:
            print(f"  {entry['iteration']:3}: {entry['cards'] / settings.games:.0f} moves per game, "
                  f"White wins {entry['white_wins']:.0%}, policy {entry['training_policy']:.3f} / "
                  f"{entry['validation_policy']:.3f}, value {entry['training_value']:.3f} / "
                  f"{entry['validation_value']:.3f}", flush=True)


def play_direct_match(first: str, second: str) -> tuple[int, int, list[dict]]:
    """Wins of the first as Black and as White, and the games."""
    entrants = {name: Entrant("fast", str(last_network(name))) for name in (first, second)}
    jobs = [((first, second) if game % 2 == 0 else (second, first)) + (f"15-{game}",)
            for game in range(DIRECT_GAMES)]
    with Pool(8) as pool:
        games = pool.map(partial(play_timed_game, entrants=entrants, seconds=SECONDS, size=SIZE, komi=KOMI),
                         jobs, chunksize=1)
    return (sum(game.black_won for game in games[0::2]), sum(not game.black_won for game in games[1::2]),
            [game._asdict() for game in games])


def play() -> None:
    results = {}
    for name, level, number in KATAGO_MATCHES:
        games = play_katago_match(last_network(name), level, number)
        results[f"{name} against KataGo {level}"] = games
        print(f"{name} against KataGo {level}: {describe(games)}", flush=True)
        (FOLDER / "games.json").write_text(json.dumps(results) + "\n")
    for first, second in DIRECT_MATCHES:
        as_black, as_white, games = play_direct_match(first, second)
        results[f"{first} against {second}"] = games
        print(f"{first} against {second}: {as_black + as_white}/{DIRECT_GAMES} "
              f"(as Black {as_black}/{DIRECT_GAMES // 2}, as White {as_white}/{DIRECT_GAMES // 2})", flush=True)
        (FOLDER / "games.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "play"))
    {"train": train_both, "play": play}[parser.parse_args().action]()
