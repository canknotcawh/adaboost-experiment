"""Dataset loaders. Every loader returns (X, y) with y in {-1, +1}."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_hastie_10_2

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_breast():
    X, y = load_breast_cancer(return_X_y=True)
    return X, np.where(y == 1, 1, -1)


def _read_uci(name, positive):
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run: python data/download.py")
    frame = pd.read_csv(path, header=None)
    X = frame.iloc[:, :-1].to_numpy(dtype=float)
    y = np.where(frame.iloc[:, -1] == positive, 1, -1)
    return X, y


def load_spambase():
    return _read_uci("spambase.data", 1)


def load_ionosphere():
    return _read_uci("ionosphere.data", "g")


def load_hastie(n_samples=12000, seed=42):
    X, y = make_hastie_10_2(n_samples=n_samples, random_state=seed)
    return X, y.astype(int)


LOADERS = {
    "breast_cancer": load_breast,
    "spambase": load_spambase,
    "ionosphere": load_ionosphere,
    "hastie": load_hastie,
}


def flip_labels(y, rate, seed=42):
    """Flip a fraction of labels. Apply to the training set only."""
    rng = np.random.default_rng(seed)
    noisy = y.copy()
    index = rng.choice(len(y), size=int(round(rate * len(y))), replace=False)
    noisy[index] *= -1
    return noisy
