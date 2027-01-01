"""Gradient boosting that predicts the change from the current value."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor


class AnchoredBoosting(RegressorMixin, BaseEstimator):
    """Learn the change from `anchor`. Without an anchor, learn a non-negative amount such as rain."""

    def __init__(self, anchor=None):
        self.anchor = anchor

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if self.anchor is None:
            self.model_ = HistGradientBoostingRegressor(
                loss="poisson", max_iter=100, learning_rate=0.05, min_samples_leaf=60, random_state=42)
        else:
            self.model_ = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.05, min_samples_leaf=40, random_state=42)
            y = y - X[self.anchor].to_numpy(dtype=float)
        known = np.isfinite(y)
        self.model_.fit(X.loc[known], y[known])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        change = self.model_.predict(X)
        return change if self.anchor is None else change + X[self.anchor].to_numpy(dtype=float)
