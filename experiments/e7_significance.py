"""E7: repeated cross-validation with a Wilcoxon test on paired fold accuracies."""
import numpy as np
from scipy.stats import wilcoxon
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from src.adaboost import AdaBoost
from src.data import LOADERS
from src.evaluate import save_table

N_ESTIMATORS = 100
FOLDS = 5
SEEDS = (42, 43, 44, 45, 46)
DATASETS = ("breast_cancer", "spambase", "ionosphere")
MODELS = {
    "stump": lambda: DecisionTreeClassifier(max_depth=1, random_state=42),
    "adaboost_ours": lambda: AdaBoost(n_estimators=N_ESTIMATORS),
    "adaboost_sklearn": lambda: AdaBoostClassifier(n_estimators=N_ESTIMATORS, random_state=42),
}
COMPARISONS = (("adaboost_ours", "adaboost_sklearn"), ("adaboost_ours", "stump"))


def main():
    rows = []
    for name in DATASETS:
        X, y = LOADERS[name]()
        scores = {model_name: [] for model_name in MODELS}
        for seed in SEEDS:
            folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
            for train, test in folds.split(X, y):
                for model_name, make_model in MODELS.items():
                    prediction = make_model().fit(X[train], y[train]).predict(X[test])
                    scores[model_name].append((prediction == y[test]).mean())

        for first, second in COMPARISONS:
            a = np.array(scores[first])
            b = np.array(scores[second])
            difference = a - b
            statistic, p_value = wilcoxon(difference)
            rows.append({
                "dataset": name,
                "comparison": f"{first} vs {second}",
                "mean_accuracy_first": a.mean(),
                "mean_accuracy_second": b.mean(),
                "mean_diff": difference.mean(),
                "wins": int((difference > 0).sum()),
                "losses": int((difference < 0).sum()),
                "ties": int((difference == 0).sum()),
                "wilcoxon_stat": statistic,
                "p_value": p_value,
            })
            print(f"{name}: {first} - {second}: diff={difference.mean():+.4f} "
                  f"wins={int((difference > 0).sum())}/{len(difference)} p={p_value:.4g}")

    save_table(rows, "e7_significance")


if __name__ == "__main__":
    main()
