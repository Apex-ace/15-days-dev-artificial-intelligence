# PricePredict — house price regression

A complete housing price prediction project using the 545 supplied property records and all twelve recorded predictors. The source CSV and supplied split manifest are unchanged.

## Run (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py train
python main.py
python main.py predict --values 5000 3 2 2 1 yes no yes no yes no semi-furnished
python main.py predict --input examples/input.csv --output examples/predictions.csv
python main.py evaluate
python -m unittest discover -s tests -v
```

Linux/macOS: activate with `source .venv/bin/activate`. The included model is already fitted; retraining is optional. Run commands from project root, and load only trusted joblib artifacts.

## Input contract (CLI order)

| Fields | Values |
|---|---|
| area | Positive source area units |
| bedrooms, bathrooms, stories | Positive integer counts |
| parking | Nonnegative integer count |
| mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea | yes/no |
| furnishingstatus | furnished, semi-furnished, unfurnished |

All inputs are validated in the same function. Features may be specified in any CSV column order. Optional derived ratios and amenity count are considered during model comparison; only the selected model's fitted preprocessing is used for prediction.

## Training method

- Reuses the original manifest after validating each row and ensuring no identical full feature group crosses partitions: 325 train, 112 calibration (previous validation), 108 test. For new data, specify `--data` and optionally `--manifest`, or use `--new-split` to generate grouped partitions.
- Grouped five-fold CV on training rows compares 10 regressors/pipelines, including median and five-feature baselines, one-hot linear and Ridge, log-price Ridge, engineered-feature log-price Ridge, and tree ensembles. All normalization, encoding, and fitting occur within folds. Select the lowest CV MAE among full-field candidates.
- Refit selected regressor using only the training partition. Group-max absolute residuals on the separate calibration set establish a split-conformal-style nominal 90% symmetric interval. Identical feature groups remain together.
- Training price tertiles establish low/middle/high price cutoffs (3,710,000 and 5,320,000 source units); band output is directly derived from the predicted price, never a conflicting independent classifier.
- Output predicted price, band, both cutoffs, interval bounds, and training-range warnings.

## Results

Log-price Ridge selected; CV MAE 791,486 source units versus 968,579 for five-feature linear baseline. On the supplied test partition (108 records):
- MAE: 762,626.19
- RMSE: 1,051,735.79
- R²: 0.6909
- MAPE: 16.83%
- Price band accuracy: 72.22%
- Observed interval coverage: 83.33% (90/108) versus nominal 90%
- Calibration radius: 1,407,583.52 source units

The supplied prior test partition had already been used in older reports, so this is a reproducible comparison, not a new blind external test. The calibration interval is conditional on the underlying exchangeability assumption and is not guaranteed for an individual property. Its observed test coverage fell below target.

## Code

`src/config.py` defines the contract. `src/load_data.py` validates inputs, `src/preprocessing.py` groups and transforms, `src/train.py` compares and fits, `src/evaluation.py` calibrates intervals and evaluates, `src/artifacts.py` persists and validates model provenance, `src/predict.py` shares manual and CSV inference. `main.py` and `notebooks/PricePredict.ipynb` reuse these modules.

## Limitations

The dataset does not specify currency, area units, valuation date or geographic scope. No property identifiers, ages or exact locations are available. This is educational regression, not a valuation of a real property, market forecast or investment recommendation. The original dataset and attribution are included in data/DATASET.md.
