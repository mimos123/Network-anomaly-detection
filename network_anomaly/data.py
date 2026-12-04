"""Load hourly CESNET data and build the original seven model inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VOLUME = ("n_flows", "n_packets", "n_bytes")
PROFILE_COLUMNS = (*VOLUME, "avg_duration")
FEATURES = (*(f"log_{column}" for column in VOLUME), "avg_duration", "hour", "is_weekend", "cluster")


def load_hourly(root: Path) -> tuple[pd.DataFrame, int]:
    """Return joined hourly rows and the number of rows rejected during cleaning."""
    paths = sorted((root / "ip_addresses_sample" / "agg_1_hour").glob("*.csv"))
    if not paths:
        raise ValueError(f"No hourly CSV files under {root / 'ip_addresses_sample' / 'agg_1_hour'}")

    times = pd.read_csv(root / "times" / "times_1_hour.csv", usecols=["id_time", "time"])
    times["timestamp"] = pd.to_datetime(times.pop("time"), utc=True, errors="raise")
    hourly = []
    for path in paths:
        try:
            frame = pd.read_csv(path, usecols=["id_time", *PROFILE_COLUMNS])
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        hourly.append(frame.assign(ip_id=path.stem))
    frame = pd.concat(hourly, ignore_index=True)
    frame = frame.merge(times, on="id_time", how="left", validate="many_to_one")
    if frame["timestamp"].isna().any():
        raise ValueError("Every traffic record must have a valid hourly timestamp mapping.")
    if frame.duplicated(["ip_id", "timestamp"]).any():
        raise ValueError("Expected a single traffic record per IP and hour.")

    numeric = frame.loc[:, list(PROFILE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    valid = (np.isfinite(numeric) & numeric.ge(0)).all(axis=1)
    frame = frame.loc[valid, ["ip_id", "timestamp"]].join(numeric.loc[valid])
    return frame.sort_values(["timestamp", "ip_id"], ignore_index=True), int((~valid).sum())


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split on distinct observed UTC hours so all rows in one hour stay together."""
    hours = pd.Index(frame["timestamp"].unique()).sort_values()
    if len(hours) < 5:
        raise ValueError("At least five distinct hourly timestamps are needed.")
    calibration_start = hours[len(hours) * 3 // 5]
    test_start = hours[len(hours) * 4 // 5]
    timestamps = frame["timestamp"]
    return (
        frame.loc[timestamps < calibration_start],
        frame.loc[(timestamps >= calibration_start) & (timestamps < test_start)],
        frame.loc[timestamps >= test_start],
    )


class TrafficFeatures:
    """Fit IP profiles and row scaling on training data and reuse them for inference."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "TrafficFeatures":
        profiles = train.groupby("ip_id", sort=True)[list(PROFILE_COLUMNS)].mean()
        if len(profiles.drop_duplicates()) < 5:
            raise ValueError("K-Means needs at least five distinct training IP profiles.")
        clusterer = make_pipeline(
            StandardScaler(), KMeans(n_clusters=5, random_state=self.seed, n_init=10)
        )
        assignments = clusterer.fit_predict(profiles)
        self.clusters_ = pd.Series(assignments, index=profiles.index, name="cluster")
        self.scaler_ = StandardScaler().fit(self._engineer(train))
        return self

    def _engineer(self, rows: pd.DataFrame) -> pd.DataFrame:
        cluster = rows["ip_id"].map(self.clusters_)
        if cluster.isna().any():
            raise ValueError("Scoring requires a training IP profile for every row.")
        features = np.log1p(rows.loc[:, list(VOLUME)]).add_prefix("log_")
        features["avg_duration"] = rows["avg_duration"]
        features["hour"] = rows["timestamp"].dt.hour
        features["is_weekend"] = rows["timestamp"].dt.dayofweek.ge(5)
        features["cluster"] = cluster
        return features.loc[:, list(FEATURES)]

    def known_rows(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Select rows eligible for scoring with the frozen training IP profiles."""
        return rows.loc[rows["ip_id"].isin(self.clusters_.index)]

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self._engineer(rows))
