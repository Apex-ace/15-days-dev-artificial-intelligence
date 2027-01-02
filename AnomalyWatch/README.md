# AnomalyWatch — Machine Failure & Anomaly Detection

A complete, reproducible machine-learning project using the supplied UCI AI4I 2020 predictive maintenance dataset. It answers two different questions:

1. **Failure classification:** Does the current reading resemble a recorded machine failure?
2. **Novelty detection:** Is the reading unusual compared with known healthy training readings?

These outputs are intentionally independent. A review alert is the union of the two flags. Neither output is a guaranteed diagnosis or a future-failure prediction.

## Quick start

Use Python 3.12 (the included artifact was trained with scikit-learn 1.8.0).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py train
python -m unittest discover -s tests -v
python main.py predict --input examples/input_template.csv --output examples/predictions.csv
python -m streamlit run app.py
```

Linux/macOS: activate with `source .venv/bin/activate`. Run commands from the AnomalyWatch folder. The zip already contains a trained model and generated outputs, so inference can run without retraining after installing matching dependencies. Only load trusted local joblib files.

## Data contract

Every inference path requires these exact CSV columns (extra metadata/labels are ignored by the model):

| Column | Unit / allowed value |
|---|---|
| Type | L, M or H |
| Air temperature [K] | Kelvin, positive |
| Process temperature [K] | Kelvin, positive |
| Rotational speed [rpm] | RPM, nonnegative |
| Torque [Nm] | Nm, nonnegative |
| Tool wear [min] | Minutes, nonnegative |

All six inputs must be present; missing, negative or nonfinite readings are rejected rather than silently inventing sensor data. Inputs beyond learned raw sensor ranges are flagged separately. A warning does not by itself imply failure.

Feature engineering adds temperature difference (process minus air, K), mechanical power (RPM × 2π/60 × torque, W) and wear × torque (Nm·min). Type is one-hot encoded and numeric features scaled using training data only. UDI, Product ID, Machine failure and all five failure-mode labels are **never inputs**.

## Model methodology

- Chronological split, preserving the original sequence: training 1–6000, validation 6001–8000, untouched test 8001–10000.
- Class imbalance addressed using class-weighted logistic regression, random forest and histogram gradient boosting.
- Select the model with the highest validation average precision. Select its classification threshold by maximizing validation F-beta (default beta=2, favoring recall).
- Isolation Forest is trained on normal training records only. Its novelty cutoff is the 96th percentile of known-normal validation scores (default 4% target alert rate on that reference population). Test or future alert rates need not equal 4%.
- Evaluate both frozen detectors and their combined review policy on the test partition only. Anomaly evaluation against failure labels is a proxy, not ground-truth novelty accuracy.
- Classifier scores are uncalibrated, not literal probabilities. Failure and novelty scores have distinct scales and thresholds. The training artifact records configuration, validation candidates, reference ranges and metrics.
- Change training parameters with `python main.py train --seed 42 --anomaly-rate 0.04 --beta 2`. The dashboard always loads the saved thresholds rather than silently retraining or using different settings.

## Results from supplied data

Random forest was selected by validation average precision (0.85470). On the final 2,000 records (39 labeled failures):

| Metric | Failure classifier | Novelty detector vs failure proxy | Combined review |
|---|---:|---:|---:|
| Precision | 96.43% | 11.01% | 22.40% |
| Recall | 69.23% | 30.77% | 71.79% |
| F1 | 0.8060 | 0.1622 | 0.3415 |
| True positives | 27 | 12 | 28 |
| False positives | 1 | 97 | 97 |
| False negatives | 12 | 27 | 11 |
| True negatives | 1960 | 1864 | 1864 |

Classifier accuracy: 99.35%; ROC AUC: 0.9526; average precision: 0.7624. Accuracy alone is misleading for imbalanced data. The classifier misses 12 failures, and the novelty detector is not a replacement for the classifier. The last partition has no HDF or RNF events, and only 1 of 10 TWF rows receives a failure flag. Failure mode counts can overlap.

## Project structure and dependencies

```
AnomalyWatch/
  main.py                      # training and batch CLI
  app.py                       # Streamlit UI using saved model
  src/
    config.py                  # columns, units, paths, split and tuning config
    data_loader.py             # validates all data
    preprocessing.py           # features, training-only transforms and split
    anomaly_detector.py        # model training, model/threshold selection
    prediction.py              # shared single and batch inference
    evaluation.py              # metrics and per-mode coverage
    artifacts.py               # artifact save/load and fingerprint
    reporting.py               # charts and self-contained HTML
    visualization.py           # dashboard elements
  data/raw/ai4i2020.csv        # unchanged source data
  models/anomalywatch.joblib   # fitted model and metadata
  outputs/                     # test/validation predictions, metrics, report, charts, tests
  notebooks/AnomalyWatch.ipynb # same files and parameters, step-by-step exploration
  examples/                    # sample batch input and generated predictions
  tests/                       # schema, split, thresholds, persistence and inference parity
```

`config → data_loader → preprocessing → anomaly_detector → artifacts → prediction → evaluation → reporting` is the single pipeline; the notebook, command line and dashboard import these modules. Output fields include the engineered sensor features, independent failure and novelty scores and flags, their thresholds, a combined status, and out-of-training-range warnings. The dashboard loads the same artifact used by CLI prediction.

## Validation and limitations

Run the included standard-library unittest suite after training. Tests cover data validation, feature formulas, partition isolation, input leakage, threshold consistency, batch/manual parity, serialization and generated outputs. The supplied artifact is version-pinned; retrain if scikit-learn changes. The dashboard source is syntax-checked, but the Streamlit server was not launched in the build environment because Streamlit is unavailable there.

The dataset is synthetic, the row order is not a real timestamp, and the model describes current readings rather than forecasting future maintenance dates. It needs validation against actual plant telemetry, calibrated risk scores, monitored sensor drift and engineering review before any industrial deployment.

## Dataset attribution

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (2020), https://doi.org/10.24432/C5HS5C, CC BY 4.0. Original CSV preserved.
