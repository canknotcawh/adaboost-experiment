"""E4: weak learner depth 1, 2, 3 with our code and with scikit-learn."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.adaboost import AdaBoost
from src.data import LOADERS
from src.evaluate import RESULTS_DIR, save_table
from src.tree import DecisionTree

N_ESTIMATORS = 300
DEPTHS = (1, 2, 3)
DATASETS = ("breast_cancer", "spambase", "ionosphere")


def make_ours(depth):
    return AdaBoost(n_estimators=N_ESTIMATORS, weak_learner=lambda: DecisionTree(max_depth=depth))


def make_sklearn(depth):
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=depth),
        n_estimators=N_ESTIMATORS,
        random_state=42,
    )


def main():
    rows = []
    for name in DATASETS:
        X, y = LOADERS[name]()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )
        figure, axis = plt.subplots(figsize=(7, 4.5))
        for implementation, make_model in (("ours", make_ours), ("sklearn", make_sklearn)):
            style = "-" if implementation == "ours" else "--"
            for depth in DEPTHS:
                model = make_model(depth).fit(X_train, y_train)
                train_errors = [(p != y_train).mean() for p in model.staged_predict(X_train)]
                test_errors = [(p != y_test).mean() for p in model.staged_predict(X_test)]
                rounds = range(1, len(test_errors) + 1)
                axis.plot(rounds, test_errors, style, label=f"{implementation} depth {depth}")
                rows.append({
                    "dataset": name,
                    "implementation": implementation,
                    "depth": depth,
                    "train_error_300": train_errors[-1],
                    "test_error_300": test_errors[-1],
                    "best_test_error": min(test_errors),
                })
        axis.set_xlabel("number of rounds T")
        axis.set_ylabel("test error")
        axis.set_title(f"E4: {name}")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / f"e4_depth_{name}.png", dpi=120)
        plt.close(figure)
        print(f"done {name}")

    save_table(rows, "e4_depth")


if __name__ == "__main__":
    main()
