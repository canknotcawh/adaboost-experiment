"""Discrete AdaBoost for labels in {-1, +1}."""
import numpy as np

from src.stump import DecisionStump

EPS = 1e-10


class AdaBoost:
    def __init__(self, n_estimators=50, weak_learner=None):
        self.n_estimators = n_estimators
        self.weak_learner = weak_learner or DecisionStump

    def fit(self, X, y):
        weights = np.full(len(y), 1 / len(y))
        self.stumps, self.alphas, self.errors = [], [], []
        self.weight_history = [weights]

        for _ in range(self.n_estimators):
            stump = self.weak_learner().fit(X, y, weights)
            prediction = stump.predict(X)
            error = weights[prediction != y].sum()
            # Both built-in learners include a constant classifier, so error <= 0.5.
            if error >= 0.5:
                break

            clipped = max(error, EPS)
            alpha = 0.5 * np.log((1 - clipped) / clipped)
            self.stumps.append(stump)
            self.alphas.append(alpha)
            self.errors.append(error)
            if error <= EPS:
                break

            weights = weights * np.exp(-alpha * y * prediction)
            weights /= weights.sum()
            self.weight_history.append(weights)
        return self

    def staged_scores(self, X):
        score = np.zeros(len(X))
        for alpha, stump in zip(self.alphas, self.stumps):
            score = score + alpha * stump.predict(X)
            yield score

    def decision_function(self, X):
        score = np.zeros(len(X))
        for score in self.staged_scores(X):
            pass
        return score

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def staged_predict(self, X):
        for score in self.staged_scores(X):
            yield np.where(score >= 0, 1, -1)

    def training_bound(self):
        """Upper bound on training error after each round."""
        errors = np.array(self.errors)
        return np.cumprod(2 * np.sqrt(errors * (1 - errors)))
