# CropSuggest — crop recommendation

Python 3.12 project using the supplied 2,200-record, 22-class Crop Recommendation dataset. Original CSV and license are preserved.

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py train
python main.py
python main.py predict --values 90 42 43 20.88 82.00 6.50 202.94
python main.py predict --input examples/input.csv --output examples/predictions.csv
python -m unittest discover -s tests -v
```

Linux/macOS: `source .venv/bin/activate`. The fitted joblib artifact is already included; retraining is optional. Run commands from the project folder. Only load trusted model artifacts.

## Shared parameters

| Field | Meaning |
|---|---|
| N, P, K | Source nutrient ratios (scale unspecified) |
| temperature | Celsius |
| humidity | Relative humidity percentage |
| ph | Soil pH |
| rainfall | Millimetres (period unspecified) |

All seven fields are required and validated. Inputs are ordered using the same schema in training and inference. The classifier receives raw numeric measurements; scaling is applied inside SVC and logistic regression pipelines only. All learned preprocessing is fit inside training folds. The output ranks three crop labels by score, with warnings for low scores or observations outside training ranges. Scores are model estimates, not calibrated probabilities or suitability guarantees.

## Model training

- Stratified split: 1,760 training records, 440 untouched test records.
- Five-fold stratified cross-validation on training rows only compares a decision tree, random forest, extra trees, RBF SVC and logistic regression.
- Selection by mean CV macro-F1, then refit on the full training partition.
- Random forest selected (CV macro-F1 99.43%).
- Held-out accuracy 99.55% (438/440), macro-F1 99.55%, top-three accuracy 100%.
- Threshold for advisory low-score flag is 0.65 (configurable, not calibrated); range warnings use training-only minima/maxima.

`src/config.py` defines input fields and settings. `src/load_data.py` validates input, `src/preprocessing.py` splits and constructs pipelines, `src/train.py` compares and fits models, `src/artifacts.py` persists model data and checks provenance, `src/predict.py` shares single/batch ranking, `src/evaluation.py` computes metrics. CLI and notebook use the same model and code.

## Limitations

The original source is augmented and balanced, with no farm, region, season, or yield identifiers. A random row split does not prove performance on new farms or seasons. The system predicts existing dataset labels, not planting suitability, expected yield, or profit; consult a local agricultural expert. See data/DATASET.md for attribution, source, and license. No report or dashboard is included.
