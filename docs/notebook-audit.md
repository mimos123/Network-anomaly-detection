# Original notebook audit

This audit covers all 39 cells, including markdown and saved outputs, at upstream commit `a11b357c2619902e6552d6be30dcf821d3fef4c7`. Cell numbers below are one-based and include the Colab link cell. [Upstream notebook](https://github.com/mimos123/Network-anomaly-detection/blob/a11b357c2619902e6552d6be30dcf821d3fef4c7/projet_Cyber_Semesteriel.ipynb)

| Cells | Work and evidence |
| --- | --- |
| 1–14 | Mounts Google Drive, extracts the 1,000-IP sample and hourly time map, and concatenates the per-IP files. The saved data check reports 1,408,879 rows, no missing or infinite values, and no exact duplicate rows. The time join adds the UTC timestamp. An interactive Plotly heatmap shows byte totals for the first 100 IP IDs in the pivot. |
| 15–18 | Cleans selected columns, derives calendar features and log counts, groups IPs by mean behavior, and projects two PCA components for visualization. K-Means inspects an elbow for k=2–7 and assigns five clusters with seed 42 and 10 initializations. The cluster sizes by ID (0–4) are 867, 1, 1, 129, and 2. |
| 19–25 | Saves KNN, dense autoencoder, Isolation Forest, and hybrid flags. KNN uses the seven standardized PCA inputs before projection. The Keras dense autoencoder uses Adam and MSE, batch size 256, and early stopping on training loss. It records 32 epochs. Isolation Forest uses 5% contamination and seed 42. The hybrid is the sum of the two scores divided by their respective whole-dataset maxima. Its heading refers to Deep SVDD, while the executable code contains no hypersphere objective or latent-distance term. |
| 26–30 | Builds 1,408,875 sliding windows of five rows with seven inputs, trains a Keras LSTM autoencoder for all 10 logged epochs, and produces scores and flags. Its architecture uses LSTM layers of 128 and 64 units, a repeat vector, LSTM layers of 64 and 128 units, and a time-distributed linear output. Window reconstruction MSE is assigned to the last row. |
| 31–39 | Merges LSTM flags on IP and timestamp, fills missing flags as false, and saves pairwise cross-tabs and agreement. Shows mean reconstruction error per dense autoencoder input and per-feature absolute deviations for five high-scoring rows. The final helper is under an LSTM heading, but the saved call is for the dense autoencoder. |

## Reproduction requirements

Both original archives must be available under `/content/drive/MyDrive/` for the Colab paths. The notebook uses Python, pandas, NumPy, scikit-learn, Matplotlib, Plotly, seaborn, and TensorFlow/Keras. Its metadata specifies a Colab Python 3 kernel and a TPU configuration, and saved warnings show a Python 3.12 environment. The notebook does not record a complete dependency lock, dense or LSTM seeds, a saved set of weights, or a connected TPU strategy. The LSTM training log alone totals over an hour. The local CLI pins its own dependencies and reuses the same archive versions.

## Reproducibility and interpretation gaps

- **Same-period fit and scoring.** IP profiles, row scalers, KNN references, Isolation Forest, and score thresholds use the full dataset. Dense and LSTM reconstruction scores are computed on the entire input. The Keras validation slices still share preprocessing fitted using all rows. KNN includes each query row among its training neighbors.
- **Order-dependent cleaning.** The notebook fills across the concatenated frame and can borrow measurements from another IP or a future row when values are missing. The saved dataset check found no values that required this fallback. The current CLI drops rows with invalid required measurements and keeps the timestamp join strict.
- **LSTM sequence integrity.** Five-row windows are taken across the full concatenated array. Using the same archive files, 993,540 of 1,408,875 windows meet both conditions of a single IP and five consecutive UTC hours. The other 415,335 windows (29.5%) span a gap or IP boundary. Adjacent windows can also share observations across the notebook's internal validation cut.
- **Comparison and explainability.** Overall agreement is heavily influenced by both detectors leaving rows unflagged. The hybrid reuses two component scores. The explanation helper relies on global row alignment after a merge and displays residuals, which describe reconstruction error. No reviewed incident labels are available to turn these results into detector effectiveness estimates.
- **Exact replay.** Saved outputs establish that the upstream notebook ran through the final explanation, including the LSTM, but the absent seeds, dependency lock, and weights prevent promising identical rerun values. The chronological CLI uses a scikit-learn reimplementation of the dense architecture and evaluates an independent period.

The published source lists the archive layout and MD5 checksums. Both local archives were checked against those published values before the CSV audit. [CESNET-TimeSeries24 v1](https://zenodo.org/records/13382427)
