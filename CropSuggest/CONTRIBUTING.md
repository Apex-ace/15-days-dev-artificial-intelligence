# Contributing

Use the shared feature contract in src/config.py. Keep raw data and license unchanged. Fit preprocessing and select models on training folds, never test rows. After changes run python main.py train and python -m unittest discover -s tests -v. Keep CLI and notebook on the same prediction path.
