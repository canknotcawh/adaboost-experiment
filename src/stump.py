"""Decision stump trained on weighted samples."""
import numpy as np


class DecisionStump:
    def fit(self, X, y, weights):
        total_positive = weights[y == 1].sum()
        total_negative = weights[y == -1].sum()

        # Start with a constant classifier (threshold = -inf).
        self.feature, self.threshold = 0, -np.inf
        self.polarity = 1 if total_positive >= total_negative else -1
        self.error = min(total_positive, total_negative)

        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            signed = weights[order] * y[order]

            # Error of "predict +1 if x > threshold" for each split position.
            errors = total_negative + np.cumsum(signed)[:-1]
            valid = values[:-1] < values[1:]
            if not valid.any():
                continue

            for polarity, candidate in ((1, errors), (-1, weights.sum() - errors)):
                masked = np.where(valid, candidate, np.inf)
                i = int(np.argmin(masked))
                if masked[i] < self.error - 1e-12:
                    self.feature = feature
                    self.threshold = (values[i] + values[i + 1]) / 2
                    self.polarity = polarity
                    self.error = masked[i]
        return self

    def predict(self, X):
        above = X[:, self.feature] > self.threshold
        return np.where(above, self.polarity, -self.polarity)
