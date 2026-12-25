"""E3: train error, test error and bound for T from 1 to 500."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from src.adaboost import AdaBoost
from src.data import LOADERS
from src.evaluate import RESULTS_DIR


def main():
    # TODO: for each dataset, split 70/30 (stratified, random_state=42),
    # fit AdaBoost(500), use staged_predict() for both sets,
    # plot them with training_bound() and save to RESULTS_DIR.
    raise SystemExit("E3 is not implemented yet")


if __name__ == "__main__":
    main()
