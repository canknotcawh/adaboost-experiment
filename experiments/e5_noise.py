"""E5: flip 0%, 5%, 10%, 20% of training labels."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.adaboost import AdaBoost
from src.data import LOADERS, flip_labels
from src.evaluate import save_table

RATES = (0.0, 0.05, 0.10, 0.20)
SEEDS = (42, 43, 44, 45, 46)
DATASETS = ("breast_cancer", "spambase", "ionosphere")
MODELS = {
    "stump": lambda: DecisionTreeClassifier(max_depth=1, random_state=42),
    "adaboost_ours": lambda: AdaBoost(n_estimators=100),
}


def main():
    rows = []
    for name in DATASETS:
        X, y = LOADERS[name]()
        for rate in RATES:
            scores = {model_name: [] for model_name in MODELS}
            for seed in SEEDS:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.3, stratify=y, random_state=seed
                )
                y_train_noisy = flip_labels(y_train, rate, seed=seed)
                for model_name, make_model in MODELS.items():
                    prediction = make_model().fit(X_train, y_train_noisy).predict(X_test)
                    scores[model_name].append((prediction == y_test).mean())
            for model_name, values in scores.items():
                values = np.array(values)
                rows.append({
                    "dataset": name,
                    "model": model_name,
                    "noise_rate": rate,
                    "accuracy": values.mean(),
                    "accuracy_std": values.std(),
                })
    save_table(rows, "e5_noise")


if __name__ == "__main__":
    main()
