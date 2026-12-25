"""E3: train error, test error and bound for T from 1 to 500."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.adaboost import AdaBoost
from src.data import LOADERS
from src.evaluate import RESULTS_DIR

N_ESTIMATORS = 500
DATASETS = ("breast_cancer", "spambase", "ionosphere", "hastie")


def main():
    rows = []
    for name in DATASETS:
        X, y = LOADERS[name]()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )
        model = AdaBoost(n_estimators=N_ESTIMATORS).fit(X_train, y_train)
        train_errors = np.array([(p != y_train).mean() for p in model.staged_predict(X_train)])
        test_errors = np.array([(p != y_test).mean() for p in model.staged_predict(X_test)])
        bound = model.training_bound()
        rounds = np.arange(1, len(train_errors) + 1)
        for t, train_error, test_error, b in zip(rounds, train_errors, test_errors, bound):
            rows.append({
                "dataset": name,
                "round": int(t),
                "train_error": train_error,
                "test_error": test_error,
                "bound": b,
            })

        figure, axis = plt.subplots(figsize=(7, 4.5))
        axis.plot(rounds, train_errors, label="train error")
        axis.plot(rounds, bound, linestyle="--", label="training bound")
        axis.plot(rounds, test_errors, label="test error")
        axis.set_xlabel("number of rounds T")
        axis.set_ylabel("error")
        axis.set_title(f"E3: {name}")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / f"e3_rounds_{name}.png", dpi=120)
        plt.close(figure)
        print(f"{name}: rounds={len(rounds)} final train={train_errors[-1]:.4f} "
              f"test={test_errors[-1]:.4f} bound={bound[-1]:.2e}")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "e3_rounds.csv", index=False)


if __name__ == "__main__":
    main()
