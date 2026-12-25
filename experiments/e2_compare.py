"""E2: single stump vs our AdaBoost vs scikit-learn AdaBoost."""
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from src.adaboost import AdaBoost
from src.data import LOADERS
from src.evaluate import cross_validate, save_table

MODELS = {
    "stump": lambda: DecisionTreeClassifier(max_depth=1, random_state=42),
    "adaboost_ours": lambda: AdaBoost(n_estimators=100),
    "adaboost_sklearn": lambda: AdaBoostClassifier(n_estimators=100, random_state=42),
}


def main():
    rows = []
    for dataset in ("breast_cancer", "spambase", "ionosphere"):
        try:
            X, y = LOADERS[dataset]()
        except FileNotFoundError as error:
            print(f"skip {dataset}: {error}")
            continue
        for name, make_model in MODELS.items():
            rows.append({"dataset": dataset, "model": name, **cross_validate(make_model, X, y)})
    save_table(rows, "e2_compare")


if __name__ == "__main__":
    main()
