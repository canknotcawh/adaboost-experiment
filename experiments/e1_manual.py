"""E1: three rounds on 10 points, to compare with a hand calculation."""
import numpy as np

from src.adaboost import AdaBoost

X = np.arange(10, dtype=float).reshape(-1, 1)
y = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])


def main():
    model = AdaBoost(n_estimators=3).fit(X, y)
    for t, (stump, error, alpha) in enumerate(zip(model.stumps, model.errors, model.alphas), 1):
        print(f"round {t}: threshold={stump.threshold} polarity={stump.polarity} "
              f"error={error:.4f} alpha={alpha:.4f}")
        if t < len(model.weight_history):
            print("  next weights:", np.round(model.weight_history[t], 4))
    print("training accuracy:", (model.predict(X) == y).mean())


if __name__ == "__main__":
    main()
