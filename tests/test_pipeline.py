import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from network_anomaly.data import FEATURES, TrafficFeatures, chronological_split, load_hourly
from network_anomaly.evaluate import evaluate
from network_anomaly.models import Detectors, flag_overlap


def write_hourly_fixture(root: Path) -> None:
    """Write a small CESNET-shaped fixture for tests without a data download."""
    hourly = root / "ip_addresses_sample" / "agg_1_hour"
    hourly.mkdir(parents=True)
    times = root / "times"
    times.mkdir()
    start = pd.Timestamp("2024-01-05 20:00", tz="UTC")
    pd.DataFrame({
        "id_time": range(20),
        "time": pd.date_range(start, periods=20, freq="h"),
    }).to_csv(times / "times_1_hour.csv", index=False)

    for ip in range(6):
        hour_ids = np.arange(20) if ip < 5 else np.arange(16, 20)
        traffic = pd.DataFrame({
            "id_time": hour_ids,
            "n_flows": 2 + ip + hour_ids,
            "n_packets": 10 + (2 * ip) + hour_ids,
            "n_bytes": 100 + (20 * ip) + hour_ids,
            "avg_duration": 0.5 + ip / 10 + hour_ids / 100,
        })
        if ip == 0:
            traffic.loc[0, "n_flows"] = -1
        traffic.to_csv(hourly / f"{ip}.csv", index=False)


class PreprocessingTests(unittest.TestCase):
    def test_load_split_and_transform_without_refitting(self):
        with tempfile.TemporaryDirectory() as folder, threadpool_limits(limits=1):
            root = Path(folder)
            write_hourly_fixture(root)
            rows, rejected = load_hourly(root)
            train, calibration, test = chronological_split(rows)

            self.assertEqual((len(rows), rejected), (103, 1))
            self.assertEqual(str(rows["timestamp"].dt.tz), "UTC")
            self.assertLess(train["timestamp"].max(), calibration["timestamp"].min())
            self.assertLess(calibration["timestamp"].max(), test["timestamp"].min())
            features = TrafficFeatures(seed=42).fit(train)
            self.assertEqual(tuple(features.scaler_.feature_names_in_), FEATURES)
            np.testing.assert_allclose(features.transform(train).mean(axis=0), 0, atol=1e-12)
            self.assertEqual(len(test) - len(features.known_rows(test)), 4)
            with self.assertRaisesRegex(ValueError, "training IP profile"):
                features.transform(test)

            original_mean = features.scaler_.mean_.copy()
            known = features.known_rows(test)
            changed = known.assign(n_bytes=100 * known["n_bytes"])
            self.assertFalse(np.allclose(features.transform(known), features.transform(changed)))
            np.testing.assert_array_equal(features.scaler_.mean_, original_mean)
            self.assertTrue(features._engineer(known)["is_weekend"].all())

    def test_duplicate_hour_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_hourly_fixture(root)
            path = root / "ip_addresses_sample" / "agg_1_hour" / "1.csv"
            traffic = pd.read_csv(path)
            pd.concat([traffic, traffic.iloc[:1]]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "single traffic record"):
                load_hourly(root)


class InferenceTests(unittest.TestCase):
    def test_deterministic_scores_and_frozen_thresholds(self):
        rng = np.random.default_rng(8)
        train = rng.normal(size=(64, 7))
        calibration = rng.normal(size=(16, 7))
        ordinary = np.zeros(7)
        distant = np.full(7, 30)
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model = Detectors(seed=11, epochs=2).fit(train, calibration)
            repeated = Detectors(seed=11, epochs=2).fit(train, calibration)
            before = model.thresholds_.copy()
            scores, flags = model.score(np.stack([ordinary, distant]))
            reversed_scores, _ = repeated.score(np.stack([distant, ordinary]))
            pd.testing.assert_frame_equal(scores, reversed_scores.iloc[::-1].reset_index(drop=True))
            pd.testing.assert_series_equal(model.thresholds_, before)
            self.assertEqual(scores.shape, (2, 4))
            self.assertTrue(np.isfinite(scores).to_numpy().all())
            self.assertGreater(scores.loc[1, "knn"], scores.loc[0, "knn"])
            pd.testing.assert_frame_equal(flags, scores.gt(before))
            np.testing.assert_allclose(
                scores["autoencoder"],
                model.reconstruction_errors(np.stack([ordinary, distant])).mean(axis=1),
            )

    def test_overlap_measures_positive_flags(self):
        results = flag_overlap(pd.DataFrame({
            "left": [False, False, False, True],
            "right": [False, False, True, False],
            "never": [False, False, False, False],
            "also_never": [False, False, False, False],
        }))
        self.assertEqual(results[0]["agreement"], 0.5)
        self.assertEqual(results[0]["jaccard"], 0.0)
        self.assertIsNone(results[-1]["jaccard"])

    def test_evaluation_writes_aggregate_artifacts(self):
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            root = Path(folder)
            write_hourly_fixture(root)
            output = root / "report"
            expected = evaluate(root, output, seed=42, epochs=2)
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics, expected)
            self.assertEqual(metrics["splits"]["test"]["scored_rows"], 20)
            for name in ["alert_overlap.png", "daily_alert_rates.png"]:
                self.assertEqual((output / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(pd.read_csv(output / "daily_alert_counts.csv")["scored_rows"].sum(), 20)


if __name__ == "__main__":
    unittest.main()
