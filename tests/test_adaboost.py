import numpy as np

from src.adaboost import AdaBoost
from src.data import flip_labels, load_breast
from src.stump import DecisionStump


def brute_force_error(X, y, weights):
    best = 1.0
    for feature in range(X.shape[1]):
        for threshold in np.r_[-np.inf, np.unique(X[:, feature])]:
            prediction = np.where(X[:, feature] > threshold, 1, -1)
            error = weights[prediction != y].sum()
            best = min(best, error, 1 - error)
    return best


def test_stump_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        X = rng.integers(0, 6, size=(30, 3)).astype(float)
        y = rng.choice([-1, 1], size=30)
        weights = rng.random(30)
        weights /= weights.sum()
        stump = DecisionStump().fit(X, y, weights)
        error = weights[stump.predict(X) != y].sum()
        assert np.isclose(error, stump.error)
        assert np.isclose(error, brute_force_error(X, y, weights))


def test_weights_and_bound():
    X, y = load_breast()
    model = AdaBoost(n_estimators=20).fit(X, y)
    for weights in model.weight_history:
        assert np.isclose(weights.sum(), 1)
    train_errors = [(p != y).mean() for p in model.staged_predict(X)]
    assert np.all(train_errors <= model.training_bound() + 1e-12)


def test_flip_labels():
    y = np.ones(100, dtype=int)
    assert (flip_labels(y, 0.1) == -1).sum() == 10
    assert (y == 1).all()
