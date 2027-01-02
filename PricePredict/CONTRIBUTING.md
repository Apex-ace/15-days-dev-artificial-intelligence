# Contributing

Use shared input schema and preserve the original CSV and split manifest. Fit transformations and choose hyperparameters inside grouped training CV, calibrate only on calibration rows, evaluate only on test. Run python main.py train and python -m unittest discover -s tests -v. Do not infer currency or area units from this dataset.
