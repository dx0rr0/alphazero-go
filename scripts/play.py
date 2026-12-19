"""Play against a trained network. Type moves like C3, or pass.

Run with: uv run python scripts/play.py network.pt --color black
"""
import argparse

from alphazero_go.game.gorules import BLACK, PASS, WHITE, GameState, IllegalMove
from alphazero_go.network.network import load_network
from alphazero_go.search.fast_search import make_fast_evaluator, search


def name(state: GameState, move: int) -> str:
    return "pass" if move == PASS else state.board.to_name(move)


def network_move(state: GameState, evaluate, simulations: int, thoughts: bool) -> int:
    root = search(state, simulations, evaluate)
    visits = {move: child.visits for move, child in root.children.items()}
    best = sorted(visits, key=visits.get, reverse=True)
    if thoughts:
        favourites = ", ".join(f"{name(state, move)} {visits[move]}" for move in best[:4])
        print(f"   it thinks: value {root.value:+.2f} (+1 = Black wins), visits {favourites}")
    return best[0]


def ask_move(state: GameState) -> GameState:
    """Ask until the move is legal."""
    while True:
        text = input("your move: ").strip()
        try:
            next_state = state.play(PASS if text.lower() == "pass" else state.board.to_point(text))
        except (IllegalMove, ValueError, IndexError) as error:
            print(f"   not possible: {error}")
            continue
        print(f"you play {text}")
        return next_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("network")
    parser.add_argument("--color", choices=["black", "white"], default="black", help="yours")
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--komi", type=float, default=24.5)
    parser.add_argument("--thoughts", action="store_true", help="show what the network thinks")
    args = parser.parse_args()

    evaluate = make_fast_evaluator(load_network(args.network), args.size)
    yours = BLACK if args.color == "black" else WHITE
    state = GameState.new_game(args.size, args.komi)
    print("X = Black, O = White")
    try:
        while not state.is_over():
            if state.to_play == yours:
                state = ask_move(state)
            else:
                move = network_move(state, evaluate, args.simulations, args.thoughts)
                print(f"the network plays {name(state, move)}")
                state = state.play(move)
            print(state.board)
    except EOFError:
        return print("\n(game left unfinished)")
    black, white = state.board.area_score()
    print(f"Black {black}, White {white} + {args.komi} komi: "
          f"{'you win' if state.winner() == yours else 'the network wins'}")


if __name__ == "__main__":
    main()
