"""E6: choose T on a validation set, then measure test error."""
import numpy as np
from sklearn.model_selection import train_test_split

from src.adaboost import AdaBoost
from src.data import LOADERS
from src.evaluate import save_table

N_ESTIMATORS = 500
SEEDS = (42, 43, 44, 45, 46)
DATASETS = ("breast_cancer", "spambase", "ionosphere")
FIXED_ROUNDS = (100, 500)


def main():
    rows = []
    for name in DATASETS:
        X, y = LOADERS[name]()
        for seed in SEEDS:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, stratify=y, random_state=seed
            )
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train, y_train, test_size=0.3, stratify=y_train, random_state=seed
            )
            model = AdaBoost(n_estimators=N_ESTIMATORS).fit(X_fit, y_fit)
            val_errors = np.array([(p != y_val).mean() for p in model.staged_predict(X_val)])
            test_errors = np.array([(p != y_test).mean() for p in model.staged_predict(X_test)])
            best = int(np.argmin(val_errors))
            row = {
                "dataset": name,
                "seed": seed,
                "best_T": best + 1,
                "val_error_at_T": val_errors[best],
                "test_error_at_T": test_errors[best],
            }
            for rounds in FIXED_ROUNDS:
                row[f"test_error_{rounds}"] = test_errors[min(rounds, len(test_errors)) - 1]
            rows.append(row)

    save_table(rows, "e6_validation")
    print("\nmean over seeds:")
    for name in DATASETS:
        subset = [r for r in rows if r["dataset"] == name]
        values = {key: np.mean([r[key] for r in subset])
                  for key in ("best_T", "test_error_at_T", "test_error_100", "test_error_500")}
        print(f"{name}: mean T={values['best_T']:.1f} test@T={values['test_error_at_T']:.4f} "
              f"test@100={values['test_error_100']:.4f} test@500={values['test_error_500']:.4f}")


if __name__ == "__main__":
    main()
