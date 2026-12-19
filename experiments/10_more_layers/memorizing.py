"""Why didn't 4 layers memorize? The same training as run.py, but without the 8 versions.

Run after run.py, with: uv run python experiments/10_more_layers/memorizing.py
"""
from run import LAYERS, SEEDS, load_cards, train_student


def main() -> None:
    studied, apart = load_cards()
    print("without the 8 versions; errors: studied / kept apart")
    for seed in SEEDS:
        for layers in LAYERS:
            train_student(layers, seed, 2000, studied, apart, with_versions=False)


if __name__ == "__main__":
    main()
