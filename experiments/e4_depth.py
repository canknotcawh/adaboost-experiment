"""E4: weak learner depth 1, 2, 3 using scikit-learn trees."""
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from src.data import LOADERS
from src.evaluate import RESULTS_DIR


def main():
    # TODO: AdaBoostClassifier(DecisionTreeClassifier(max_depth=d), n_estimators=300),
    # collect test error per round with staged_predict(), one plot per dataset.
    raise SystemExit("E4 is not implemented yet")


if __name__ == "__main__":
    main()
