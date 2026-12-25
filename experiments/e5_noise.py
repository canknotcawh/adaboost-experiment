"""E5: flip 0%, 5%, 10%, 20% of training labels."""
from sklearn.model_selection import train_test_split

from src.adaboost import AdaBoost
from src.data import LOADERS, flip_labels
from src.evaluate import save_table

RATES = (0.0, 0.05, 0.10, 0.20)


def main():
    # TODO: split first, apply flip_labels() to y_train only,
    # fit AdaBoost and a single stump, score on the clean test set,
    # repeat over several seeds, then save_table(rows, "e5_noise").
    raise SystemExit("E5 is not implemented yet")


if __name__ == "__main__":
    main()
