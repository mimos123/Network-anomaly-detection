# Network Traffic Anomaly Detection

An unsupervised traffic analysis project using hourly observations from the CESNET3 research and education network. It scores unusual combinations of volume, flow duration, and time of day so an analyst can prioritize IP-hours for investigation.

The [original semester notebook](projet_Cyber_Semesteriel.ipynb) contains the full exploratory experiment and its saved outputs. The Python command-line workflow runs a chronological holdout evaluation with training, threshold calibration, and testing on successive periods. See the [notebook audit](docs/notebook-audit.md) and [experiment results](docs/results.md).

## Dataset and features

The project uses the 1,000-IP sample from **CESNET-TimeSeries24 v1**, with 1,408,879 observed IP-hours. It reads the hourly CSVs and joins `id_time` with the UTC timestamps in `times/times_1_hour.csv`. Each CSV filename supplies a pseudonymous IP identifier. The archives used here contain traffic observations without per-row incident labels. The dataset is licensed CC BY 4.0. [Zenodo dataset and archives](https://zenodo.org/records/13382427) · [Dataset paper](https://doi.org/10.1038/s41597-025-04603-x)

| Inputs | Role |
| --- | --- |
| `n_flows`, `n_packets`, `n_bytes`, `avg_duration` | Raw traffic counts and mean flow duration. Per-IP training means feed K-Means. |
| `log_n_flows`, `log_n_packets`, `log_n_bytes` | `log1p` of hourly traffic counts. |
| `hour`, `is_weekend` | UTC hour and Saturday/Sunday indicator. |
| `cluster` | One of five K-Means IP profile assignments. |

The row detectors use the three log counts, raw `avg_duration`, `hour`, `is_weekend`, and `cluster`. The CSVs also include destination IP, port, and ASN summaries, traffic ratios, and mean TTL. The notebook's candidate field `n_unique_dst` was absent from the hourly schema, so its column filter omitted it. `day_of_week` was engineered in the notebook and used to derive the weekend indicator.

## Models and methodology

| Component | Role |
| --- | --- |
| K-Means | Five groups of IPs based on standardized per-IP mean traffic. |
| PCA | Two-component exploratory visualization in the notebook. All seven inputs feed the row detectors. |
| KNN distance | Mean Euclidean distance to 20 reference neighbors. |
| Dense autoencoder | Reconstructs the seven standardized inputs with hidden layers of 16, 8, and 16 ReLU units. The reconstruction MSE is the score. The CLI uses scikit-learn's Adam-trained `MLPRegressor`. The notebook uses Keras. |
| Isolation Forest | Uses negated sample scores so larger scores indicate more unusual traffic. |
| Hybrid | Sums dense reconstruction error and Isolation Forest scores after component-wise maximum normalization. |
| LSTM autoencoder | Uses five-row sequences in the original notebook. It is excluded from the CLI holdout because the original sequence construction permits gaps and IP boundary crossings. |

The CLI validates the timestamp join and the uniqueness of each IP-hour, then drops rows with invalid required measurements. It splits distinct observed UTC hours in chronological order into 60% training, 20% calibration, and 20% test. Training fits the profile clustering, row scaler, and detectors. Calibration establishes the hybrid normalization and 95th-percentile flag thresholds. Test scoring applies the frozen preprocessing and thresholds. Later rows from IPs with no training profile are excluded from scoring and counted in coverage.

## Results

The saved notebook reports approximately 5% flagged rows for each detector, consistent with its thresholding policy. PCA's first two components explained 60.69% of variance. The archived comparison shows 7.4% positive overlap between KNN and the dense autoencoder, compared with 90.8% between Isolation Forest and the hybrid that includes its score. Positive overlap is the fraction of flags shared out of all flags raised by either detector.

The new workflow scored **232,732** held-out IP-hours with **97.75%** coverage. Alert rates were **5.89%** for KNN, **4.05%** for the dense autoencoder, and **4.36%** for both Isolation Forest and the hybrid. The two latter detectors shared **99.53%** of their combined flags. [Results, splits, and figures](docs/results.md)

## Reproduce the chronological evaluation

Use Python 3.12 from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` in place of `source .venv/bin/activate`.

Download [`ip_addresses_sample.tar.gz`](https://zenodo.org/records/13382427/files/ip_addresses_sample.tar.gz?download=1) and [`times.tar.gz`](https://zenodo.org/records/13382427/files/times.tar.gz?download=1) into the repository root. Check the archive hashes against Zenodo before extracting.

| Archive | Published MD5 |
| --- | --- |
| `ip_addresses_sample.tar.gz` | `08451dab2d1eddb29a79467b03289232` |
| `times.tar.gz` | `a03813763e07646ca38f17ffd53e549e` |

```sh
mkdir data
tar -xzf ip_addresses_sample.tar.gz -C data ip_addresses_sample/agg_1_hour
tar -xzf times.tar.gz -C data times/times_1_hour.csv
python -m network_anomaly.evaluate --data data --output artifacts/temporal --seed 42
```

The run writes `metrics.json`, daily alert counts, a daily alert-rate figure, and a detector overlap figure. Choose a fresh output path for each run. Seed 42 is the default. The experiment uses one numerical thread, and small numerical differences can still occur across platforms. Tests use a small generated fixture and run on pushes and pull requests via [GitHub Actions](.github/workflows/tests.yml).

To inspect the original experiment in Colab, place both archives in Google Drive's `MyDrive`, then open the preserved notebook. Its saved outputs can be inspected without re-running the cells. To derive the archived overlap table and figure directly from those outputs, run `python -m network_anomaly.notebook_report`. See the [notebook audit](docs/notebook-audit.md) for environment details and the limitations of an exact replay.

## Limitations and follow-up

- The reported metrics describe alert volume, coverage, and agreement. Estimating precision, recall, or false-positive rates requires independently labeled or reviewed IP-hours.
- The sample comes from one network and one collection period. The chronological split assesses later observations for IPs with training profiles.
- The five cluster IDs are treated as numeric inputs to preserve the notebook's feature design. Their order carries no network meaning.
- A future LSTM rerun should use contiguous windows per IP, separate windows at split boundaries, and track unscored rows explicitly.
- An optional future REST endpoint, `POST /score`, could accept an IP ID, UTC timestamp, and the four raw traffic measurements. It would use a versioned model and its frozen preprocessing, return scores and flags, and report unknown IPs explicitly. Deployment would follow reproducibility and validation of the original experiment.
