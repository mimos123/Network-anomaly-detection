"""Fit notebook-derived row detectors and calibrate thresholds on later traffic."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor


class Detectors:
    """Higher scores indicate more unusual traffic for every detector."""

    def __init__(self, seed: int = 42, epochs: int = 50):
        self.seed = seed
        self.epochs = epochs

    def fit(self, train: np.ndarray, calibration: np.ndarray) -> "Detectors":
        if len(train) < 20 or len(calibration) == 0:
            raise ValueError("At least 20 training rows and one calibration row are required.")
        self.knn_ = NearestNeighbors(n_neighbors=20, n_jobs=1).fit(train)
        self.forest_ = IsolationForest(contamination=0.05, random_state=self.seed, n_jobs=1).fit(train)
        self.ae_ = MLPRegressor(
            hidden_layer_sizes=(16, 8, 16),
            activation="relu",
            solver="adam",
            alpha=0,
            batch_size=min(256, len(train)),
            max_iter=self.epochs,
            tol=0,
            n_iter_no_change=5,
            shuffle=True,
            random_state=self.seed,
        ).fit(train, train)

        calibration_scores = self._base_scores(calibration)
        self.hybrid_scales_ = calibration_scores[["autoencoder", "isolation_forest"]].max()
        self.hybrid_scales_ = self.hybrid_scales_.mask(self.hybrid_scales_ == 0, 1)
        self.thresholds_ = self._add_hybrid(calibration_scores).quantile(0.95)
        return self

    def _base_scores(self, values: np.ndarray) -> pd.DataFrame:
        knn = np.concatenate([
            self.knn_.kneighbors(values[start:start + 4096], return_distance=True)[0].mean(axis=1)
            for start in range(0, len(values), 4096)
        ])
        return pd.DataFrame({
            "knn": knn,
            "autoencoder": self.reconstruction_errors(values).mean(axis=1),
            "isolation_forest": -self.forest_.score_samples(values),
        })

    def _add_hybrid(self, scores: pd.DataFrame) -> pd.DataFrame:
        components = self.hybrid_scales_.index
        return scores.assign(hybrid=scores[components].div(self.hybrid_scales_).sum(axis=1))

    def reconstruction_errors(self, values: np.ndarray) -> np.ndarray:
        return np.square(values - self.ae_.predict(values))

    def score(self, values: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return raw scores and flags in input order using frozen thresholds."""
        if len(values) == 0:
            raise ValueError("At least one row is required for scoring.")
        scores = self._add_hybrid(self._base_scores(values))
        return scores, scores.gt(self.thresholds_)


def flag_overlap(flags: pd.DataFrame) -> list[dict]:
    """Describe agreement and positive overlap without any assumed ground truth."""
    pairs = []
    for first, second in combinations(flags.columns, 2):
        left, right = flags[first], flags[second]
        intersection = int((left & right).sum())
        union = int((left | right).sum())
        pairs.append({
            "first": first,
            "second": second,
            "both_flagged": intersection,
            "either_flagged": union,
            "agreement": float(left.eq(right).mean()),
            "jaccard": intersection / union if union else None,
        })
    return pairs
