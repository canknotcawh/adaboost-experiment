"""Depth-limited decision tree trained on weighted samples.

Error criterion: weighted 0-1 error of the two children (same criterion as
DecisionStump). With max_depth=1 the tree has the same power as a stump.
"""
import numpy as np


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "label")

    def __init__(self, label):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.label = label


class DecisionTree:
    def __init__(self, max_depth=1):
        self.max_depth = max_depth

    def fit(self, X, y, weights):
        self.root_ = self._grow(X, y, weights, self.max_depth)
        return self

    @staticmethod
    def _majority(y, weights):
        return 1 if weights[y == 1].sum() >= weights[y == -1].sum() else -1

    def _grow(self, X, y, weights, depth):
        node = _Node(self._majority(y, weights))
        best_error = weights[y != node.label].sum()
        if depth == 0 or best_error <= 1e-12:
            return node

        best = None
        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            valid = values[:-1] < values[1:]
            if not valid.any():
                continue
            ordered_weights = weights[order]
            ordered_labels = y[order]
            positive = np.where(ordered_labels == 1, ordered_weights, 0.0)
            negative = np.where(ordered_labels == -1, ordered_weights, 0.0)
            pos_left = np.cumsum(positive)[:-1]
            neg_left = np.cumsum(negative)[:-1]
            errors = (
                np.minimum(pos_left, neg_left)
                + np.minimum(positive.sum() - pos_left, negative.sum() - neg_left)
            )
            errors = np.where(valid, errors, np.inf)
            i = int(np.argmin(errors))
            if errors[i] < best_error - 1e-12:
                best_error = errors[i]
                threshold = (values[i] + values[i + 1]) / 2
                best = (feature, threshold, order[: i + 1], order[i + 1 :])

        if best is None:
            return node
        feature, threshold, left_index, right_index = best
        node.feature = feature
        node.threshold = threshold
        node.left = self._grow(X[left_index], y[left_index], weights[left_index], depth - 1)
        node.right = self._grow(X[right_index], y[right_index], weights[right_index], depth - 1)
        return node

    def predict(self, X):
        result = np.empty(len(X), dtype=int)
        stack = [(self.root_, np.arange(len(X)))]
        while stack:
            node, index = stack.pop()
            if node.feature is None:
                result[index] = node.label
                continue
            left = X[index, node.feature] <= node.threshold
            if left.any():
                stack.append((node.left, index[left]))
            if (~left).any():
                stack.append((node.right, index[~left]))
        return result
