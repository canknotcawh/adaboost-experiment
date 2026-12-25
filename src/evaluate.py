"""Shared evaluation helpers."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def cross_validate(make_model, X, y, n_splits=5, seed=42):
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for train, test in folds.split(X, y):
        start = time.perf_counter()
        model = make_model().fit(X[train], y[train])
        seconds = time.perf_counter() - start
        prediction = model.predict(X[test])
        rows.append((accuracy_score(y[test], prediction), f1_score(y[test], prediction), seconds))
    accuracy, f1, seconds = np.array(rows).T
    return {
        "accuracy": accuracy.mean(),
        "accuracy_std": accuracy.std(),
        "f1": f1.mean(),
        "fit_seconds": seconds.mean(),
    }


def save_table(rows, name):
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    print(table.to_string(index=False, float_format="%.4f"))
