"""Run a chronological CESNET experiment and write aggregate results."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from threadpoolctl import threadpool_limits

from .data import FEATURES, TrafficFeatures, chronological_split, load_hourly
from .models import Detectors, flag_overlap

MODEL_NAMES = {
    "knn": "KNN",
    "autoencoder": "Dense autoencoder",
    "isolation_forest": "Isolation Forest",
    "hybrid": "AE + IF hybrid",
}


def save_overlap(pairs: list[dict], names: dict[str, str], path: Path, title: str) -> None:
    labels = list(names)
    values = np.full((len(labels), len(labels)), np.nan)
    for pair in pairs:
        if pair["jaccard"] is not None:
            first, second = labels.index(pair["first"]), labels.index(pair["second"])
            values[first, second] = values[second, first] = pair["jaccard"]

    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    heatmap = ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
    ticks = range(len(labels))
    ax.set_xticks(ticks, list(names.values()), rotation=25, ha="right")
    ax.set_yticks(ticks, list(names.values()))
    ax.set_title(title)
    for row, col in zip(*np.where(np.isfinite(values))):
        value = values[row, col]
        ax.text(col, row, f"{value:.1%}", ha="center", va="center",
                color="white" if value >= 0.65 else "black")
    fig.colorbar(heatmap, ax=ax, label="Intersection / union", format=PercentFormatter(1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_daily_rates(daily, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for name, label in MODEL_NAMES.items():
        style = "--" if name == "hybrid" else "-"
        ax.plot(daily.index, 100 * daily[name], label=label, linestyle=style)
    ax.axhline(5, color="gray", linestyle=":", label="5% calibration target")
    ax.set(title="Daily alert rates on held-out CESNET traffic", xlabel="UTC day",
           ylabel="Flagged rows (%)", ylim=(0, None))
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def describe_split(rows, scored_rows: int) -> dict:
    return {
        "first_utc": rows["timestamp"].min().isoformat(),
        "last_utc": rows["timestamp"].max().isoformat(),
        "hours": int(rows["timestamp"].nunique()),
        "ip_ids": int(rows["ip_id"].nunique()),
        "rows": len(rows),
        "scored_rows": scored_rows,
        "coverage": scored_rows / len(rows),
    }


def evaluate(data: Path, output: Path, seed: int, epochs: int) -> dict:
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a fresh output directory.")

    print("Loading hourly CESNET records...", flush=True)
    rows, rejected = load_hourly(data)
    train, calibration, test = chronological_split(rows)
    with threadpool_limits(limits=1):
        features = TrafficFeatures(seed).fit(train)
        eligible_calibration = features.known_rows(calibration)
        eligible_test = features.known_rows(test)
        if eligible_calibration.empty or eligible_test.empty:
            raise ValueError("Calibration and test data need at least one known IP each.")

        print(f"Fitting on {len(train):,} rows and calibrating on "
              f"{len(eligible_calibration):,} rows...", flush=True)
        models = Detectors(seed, epochs).fit(features.transform(train),
                                            features.transform(eligible_calibration))
        print(f"Scoring {len(eligible_test):,} held-out rows...", flush=True)
        test_values = features.transform(eligible_test)
        _, flags = models.score(test_values)
        mean_error = models.reconstruction_errors(test_values).mean(axis=0)

    pairs = flag_overlap(flags)
    daily = flags.groupby(eligible_test["timestamp"].dt.floor("D").to_numpy())
    report = {
        "seed": seed,
        "max_ae_epochs": epochs,
        "ae_epochs_run": models.ae_.n_iter_,
        "input_rows": len(rows) + rejected,
        "invalid_rows_dropped": rejected,
        "python": platform.python_version(),
        "dependencies": {
            package: version(package)
            for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")
        },
        "splits": {
            "train": describe_split(train, len(train)),
            "calibration": describe_split(calibration, len(eligible_calibration)),
            "test": describe_split(test, len(eligible_test)),
        },
        "training_ip_clusters": {
            str(cluster): int(count)
            for cluster, count in features.clusters_.value_counts().sort_index().items()
        },
        "hybrid_calibration_maxima": models.hybrid_scales_.to_dict(),
        "detectors": {
            name: {
                "threshold": float(models.thresholds_[name]),
                "test_flags": int(flags[name].sum()),
                "test_rate": float(flags[name].mean()),
            }
            for name in flags
        },
        "pairwise_test_overlap": pairs,
        "test_mean_squared_error_by_autoencoder_input": dict(zip(FEATURES, mean_error.tolist())),
    }

    output.mkdir(parents=True)
    save_overlap(pairs, MODEL_NAMES, output / "alert_overlap.png", "Held-out alert overlap")
    save_daily_rates(daily.mean(), output / "daily_alert_rates.png")
    daily.sum().assign(scored_rows=daily.size()).to_csv(
        output / "daily_alert_counts.csv", index_label="day_utc", lineterminator="\n"
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/temporal"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50, help="Maximum dense autoencoder epochs.")
    args = parser.parse_args()
    if not (0 <= args.seed < 2**32) or args.epochs < 1:
        parser.error("Use a seed in [0, 2**32) and at least one epoch.")
    try:
        evaluate(args.data, args.output, args.seed, args.epochs)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(f"Results written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
