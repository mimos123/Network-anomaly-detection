"""Compute positive-flag overlap from the original notebook's saved cross-tabs."""

import argparse
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

from .evaluate import MODEL_NAMES, save_overlap

NOTEBOOK_FLAGS = {
    "is_anomaly_knn": "knn",
    "is_anomaly_ae": "autoencoder",
    "is_anomaly_if": "isolation_forest",
    "is_anomaly_hybrid": "hybrid",
    "is_anomaly_lstm": "lstm",
}


def notebook_metrics(path: Path) -> dict:
    raw = path.read_bytes()
    cells = json.loads(raw)["cells"]
    cell = next(cell for cell in cells if "comparison_metrics = pd.DataFrame" in "".join(cell["source"]))
    tables = {}
    for output in cell["outputs"]:
        plain_text = "".join(output.get("data", {}).get("text/plain", []))
        match = re.fullmatch(
            r"\s*(is_anomaly_\w+) +False +True *\n"
            r"(is_anomaly_\w+) *\n"
            r"False +(\d+) +(\d+) *\n"
            r"True +(\d+) +(\d+)\s*",
            plain_text,
        )
        if match:
            second, first, neither, only_second, only_first, both = match.groups()
            tables[NOTEBOOK_FLAGS[first], NOTEBOOK_FLAGS[second]] = [
                (int(neither), int(only_second)), (int(only_first), int(both)),
            ]

    if len(tables) != len(NOTEBOOK_FLAGS) * (len(NOTEBOOK_FLAGS) - 1):
        raise ValueError("The notebook is missing one or more saved comparison tables.")

    pairs = []
    flag_counts = {}
    totals = set()
    for first, second in combinations(NOTEBOOK_FLAGS.values(), 2):
        (neither, only_second), (only_first, both) = tables[first, second]
        if tables[second, first] != [(neither, only_first), (only_second, both)]:
            raise ValueError(f"Inconsistent saved cross-tabs for {first} and {second}.")
        total = neither + only_second + only_first + both
        totals.add(total)
        for model, count in ((first, both + only_first), (second, both + only_second)):
            if flag_counts.setdefault(model, count) != count:
                raise ValueError(f"Inconsistent saved number of alerts for {model}.")
        union = total - neither
        pairs.append({
            "first": first, "second": second, "both_flagged": both, "either_flagged": union,
            "agreement": (neither + both) / total, "jaccard": both / union if union else None,
        })
    if len(totals) != 1:
        raise ValueError("All saved cross-tabs should describe the same number of rows.")
    return {
        "source": path.name,
        "notebook_sha256": hashlib.sha256(raw).hexdigest(),
        "comparison_rows": totals.pop(),
        "flag_counts": flag_counts,
        "pairwise_overlap": pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=Path("projet_Cyber_Semesteriel.ipynb"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/notebook"))
    args = parser.parse_args()
    report = notebook_metrics(args.notebook)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "notebook_metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                                       encoding="utf-8", newline="\n")
    save_overlap(report["pairwise_overlap"], {**MODEL_NAMES, "lstm": "LSTM autoencoder"},
                 args.output / "notebook_alert_overlap.png", "Archived notebook alert overlap")


if __name__ == "__main__":
    main()
