# Experiment results

The original notebook scored the same traffic used to fit its preprocessing and detectors. The chronological CLI fits on an earlier period, calibrates thresholds on the next period, and scores a final holdout. The sample provides no incident ground truth, so both evaluations describe detector behavior and alert volume.

## Archived notebook results

| Detector | Scored IP-hours or windows | Flags | Flag rate |
| --- | ---: | ---: | ---: |
| KNN distance | 1,408,879 | 70,444 | 5.0000% |
| Dense autoencoder | 1,408,879 | 70,444 | 5.0000% |
| Isolation Forest | 1,408,879 | 70,444 | 5.0000% |
| Dense AE + Isolation Forest | 1,408,879 | 70,444 | 5.0000% |
| LSTM autoencoder | 1,408,875 | 70,444 | 5.0000% |

Isolation Forest's exact count comes from the marginals in the saved cross-tabs. The pairwise comparisons use 1,408,879 aligned rows after the notebook filled the first four unscored LSTM rows as false. The first two PCA components explain **41.22%** and **19.47%** of variance, for **60.69%** in total. A local full-data replay of K-Means and PCA reproduced the five cluster counts and both explained-variance ratios to the precision shown. The detector records come from the saved outputs of cells 18, 20, 22, 25, 30 and 34 of the [original notebook](../projet_Cyber_Semesteriel.ipynb).

| Pair | Both flagged | Either flagged | Overall agreement | Positive overlap |
| --- | ---: | ---: | ---: | ---: |
| KNN / Dense AE | 9,728 | 131,160 | 91.38% | 7.42% |
| KNN / Isolation Forest | 18,110 | 122,778 | 92.57% | 14.75% |
| KNN / Hybrid | 16,586 | 124,302 | 92.35% | 13.34% |
| KNN / LSTM | 17,755 | 123,133 | 92.52% | 14.42% |
| Dense AE / Isolation Forest | 54,114 | 86,774 | 97.68% | 62.36% |
| Dense AE / Hybrid | 57,415 | 83,473 | 98.15% | 68.78% |
| Dense AE / LSTM | 6,622 | 134,266 | 90.94% | 4.93% |
| Isolation Forest / Hybrid | 67,031 | 73,857 | 99.52% | 90.76% |
| Isolation Forest / LSTM | 9,957 | 130,931 | 91.41% | 7.60% |
| Hybrid / LSTM | 9,482 | 131,406 | 91.35% | 7.22% |

Positive overlap is the Jaccard index of the two flagged sets. Overall agreement also includes IP-hours where neither model raised an alert. The hybrid includes the Isolation Forest score, so their agreement is partly expected.

![Positive overlap derived from the notebook's saved cross-tabs](figures/notebook_alert_overlap.png)

The [archived metrics JSON](notebook_metrics.json) includes the notebook hash and exact values. To regenerate it and the figure, run `python -m network_anomaly.notebook_report`.

## Chronological holdout

The public archives matched the publisher's hashes. The hourly CSV and timestamp join contained 1,408,879 unique IP-hours, with zero missing timestamp mappings and zero discarded rows.

| Period | UTC dates inclusive | Rows | Eligible rows |
| --- | --- | ---: | ---: |
| Training | 2023-10-09 00:00 to 2024-03-24 22:00 | 878,702 | 878,702 |
| Calibration | 2024-03-24 23:00 to 2024-05-19 21:00 | 292,088 | 288,122 |
| Test | 2024-05-19 22:00 to 2024-07-14 21:00 | 238,089 | 232,732 |

There were 32 IP IDs without a training profile across both later periods. The test eligibility rate was 97.75%. The workflow reports the test alert rate among scored rows, which can differ from its 5% calibration target. The first and last UTC days in the test interval are partial days.


The default run used seed 42 and Python 3.12.10 with the pinned dependencies. The dense autoencoder completed 33 of a maximum of 50 epochs. Two runs with the same inputs and seed produced identical metrics and daily counts.

| Detector | Calibration threshold | Test flags | Test flag rate |
| --- | ---: | ---: | ---: |
| KNN distance | 0.333519 | 13,714 | 5.89% |
| Dense autoencoder | 0.00000291728 | 9,418 | 4.05% |
| Isolation Forest | 0.603311 | 10,148 | 4.36% |
| Dense AE + Isolation Forest | 0.807351 | 10,150 | 4.36% |

KNN and the dense autoencoder shared 4,043 of 19,089 combined flags (21.18%). Isolation Forest and the hybrid shared 10,125 of 10,173 combined flags (99.53%). The hybrid differed from Isolation Forest on 48 scored IP-hours in this run. Confirming which alerts warrant investigation would require independent review.

![Daily alert rates for the four detectors on the chronological holdout](figures/daily_alert_rates.png)

![Overlap of the four detectors' positive flags on the chronological holdout](figures/alert_overlap.png)

[Full run metrics](temporal_metrics.json) · [Daily alert counts and denominators](daily_alert_counts.csv)
