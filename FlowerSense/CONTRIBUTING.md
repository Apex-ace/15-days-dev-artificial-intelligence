# Contributing

Use the shared schema in src/config.py. Preserve raw data and attribution. Remove duplicate measurements before splitting, never use the holdout for model selection, and fit preprocessing inside training folds. After changes run python main.py train and python -m unittest discover -s tests -v.
