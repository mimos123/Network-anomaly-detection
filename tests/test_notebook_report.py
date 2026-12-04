import unittest
from pathlib import Path

from network_anomaly.notebook_report import notebook_metrics


class NotebookReportTests(unittest.TestCase):
    def test_saved_tables_yield_verified_counts(self):
        root = Path(__file__).resolve().parents[1]
        report = notebook_metrics(root / "projet_Cyber_Semesteriel.ipynb")
        self.assertEqual(report["comparison_rows"], 1_408_879)
        self.assertEqual(len(report["pairwise_overlap"]), 10)
        self.assertEqual(set(report["flag_counts"].values()), {70_444})
        first = report["pairwise_overlap"][0]
        self.assertEqual((first["first"], first["second"]), ("knn", "autoencoder"))
        self.assertEqual(first["both_flagged"], 9728)
        self.assertAlmostEqual(first["jaccard"], 9728 / 131160)
