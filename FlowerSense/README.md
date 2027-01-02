# FlowerSense — Iris species classification

A reproducible machine-learning project for classifying three known Iris species using the supplied dataset, four flower measurements and optional shape features.

## Run

Python 3.12:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py train
python main.py
python main.py predict --values 5.1 3.5 1.4 0.2
python main.py predict --input examples/input.csv --output examples/predictions.csv
python -m unittest discover -s tests -v
```

Linux/macOS: activate with `source .venv/bin/activate`. The included trusted local joblib file is already trained, so retraining is optional until data or version changes. Run commands from the project root.

## Inputs and model

All four measurements must be numeric, finite and positive, in centimetres: sepal_length, sepal_width, petal_length and petal_width. The same feature schema is shared across training, notebook, single prediction and CSV batch prediction. Optional derived features are length×width area proxies and length/width shape ratios. These are mathematical proxies, not actual measured petal/sepal areas. They are included in the output for inspection, and only model candidates specifying shape features use them in fitting.

The original 150-row CSV is untouched. One exact duplicate is removed before splitting, leaving 149 unique measurements. The split is stratified: 119 train, 30 untouched test. Five-fold CV on training data compares eight models/pipelines: raw and scaled KNN, random forest, SVC, logistic regression, linear discriminant analysis, and SVC/logistic regression with derived features. All scaling and learned steps are confined to training folds.

Selected model: **Linear Discriminant Analysis** with raw dimensions and train-fitted standardization (mean CV macro-F1 97.38%). Held-out accuracy is 100% (30/30); macro-F1 is 100%. This small test partition does not prove perfect classification on new specimens.

The model produces ranked scores for all three known species, plus low-score and raw training-range warnings. Scores are model estimates, not calibrated certainty, and the 0.65 warning cutoff is a configurable heuristic. Range checks are advisory, not verified novelty detection.

## Files

- src/config.py — input schema, paths, settings.
- src/load_data.py — data loading, validation and duplicate handling.
- src/preprocessing.py — split, folds, optional shape features and transformations.
- src/train.py — model comparison, final training, evaluation and saving.
- src/artifacts.py — schema, dataset fingerprint and version checks.
- src/predict.py — one prediction path for batch and individual measurements.
- src/evaluation.py — multiclass metrics.
- main.py — command-line interface.
- notebooks/FlowerSense.ipynb — shared code workflow and plots.
- models/flower_model.joblib — trained model and evaluation metadata.
- tests/ — automated validation.

This model only distinguishes the three known Iris species and cannot reliably recognize other flowers. Source attribution: R. A. Fisher, UCI Iris dataset via scikit-learn, as documented in data/DATASET.md.
