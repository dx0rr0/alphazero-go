"""Rate every player of ratings/players.json with Elo. All of them think the same time per move.

Each round, everyone plays the players closest to them in the ranking: games between equals say
the most. Games are added to ratings/results.json, so a new player only needs a few more rounds.

Run with: uv run python scripts/rate.py --rounds 3     (0 rounds only shows the table)
"""
import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from alphazero_go.evaluation.elo import PLAIN_MCTS, Entrant, Rating, fit_elo, play_timed_game

FOLDER = Path(__file__).parents[1] / "ratings"
SECONDS = 0.25  # per move
NEIGHBOURS = 2  # everyone plays the next ones in the ranking


def load_results(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def count_wins(results: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    wins = {}
    for game in results:
        pair = tuple(sorted((game["black"], game["white"])))
        won, played = wins.get(pair, (0, 0))
        first_won = game["black_won"] == (pair[0] == game["black"])
        wins[pair] = (won + first_won, played + 1)
    return wins


def print_table(ratings: dict[str, Rating], results: list[dict]) -> None:
    print(f"{'player':30} {'Elo':>6} {'+-':>4} {'games':>6} {'simulations per move':>21}")
    for name, rating in sorted(ratings.items(), key=lambda item: -item[1].elo):
        counts = [game["simulations"][game["white"] == name] for game in results
                  if name in (game["black"], game["white"])]
        print(f"{name:30} {rating.elo:6.0f} {rating.error:4.0f} {len(counts):6} {sum(counts) / len(counts):21.0f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--games", type=int, default=16, help="per pair and round, half with each colour")
    parser.add_argument("--only", default="", help="only pairs where a name contains this, like a new player")
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--results", type=Path, default=FOLDER / "results.json")
    args = parser.parse_args()

    entrants = {name: Entrant(**entrant)
                for name, entrant in json.loads((FOLDER / "players.json").read_text()).items()}
    results = load_results(args.results)
    if any(game["seconds"] != args.seconds for game in results):
        parser.error("these results were played with another time per move")
    play = partial(play_timed_game, entrants=entrants, seconds=args.seconds)
    with Pool(8) as pool:
        for round_number in range(args.rounds):
            start = time.perf_counter()
            # New players start where they are written in players.json: next to the one before them.
            ratings = fit_elo(count_wins(results), PLAIN_MCTS) if results else {}
            elo, last = {}, 0.0
            for name in entrants:
                last = elo[name] = ratings[name].elo if name in ratings else last + 0.001
            ranking = sorted(entrants, key=elo.get)
            pairs = [(ranking[i], ranking[i + gap]) for gap in range(1, NEIGHBOURS + 1)
                     for i in range(len(ranking) - gap)
                     if any(args.only in name for name in (ranking[i], ranking[i + gap]))]
            jobs = [(*pair[::1 if game % 2 else -1], f"{len(results)}-{pair}-{game}")
                    for game in range(args.games) for pair in pairs]
            games = pool.map(play, jobs, chunksize=1)
            results += [{**game._asdict(), "seconds": args.seconds} for game in games]
            args.results.write_text("[\n" + ",\n".join(json.dumps(game) for game in results) + "\n]\n")
            print(f"round {round_number + 1}: {len(games)} games in {time.perf_counter() - start:.0f} s", flush=True)
    print_table(fit_elo(count_wins(results), PLAIN_MCTS), results)


if __name__ == "__main__":
    main()
