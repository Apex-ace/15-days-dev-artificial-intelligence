# Contributing

Use Python 3.12 and install requirements.txt. Run from the project root.

1. Change shared inputs and settings in src/config.py, not independently in UI or notebook.
2. Fit all learned transformations on training records only. Never use test data to select models or thresholds.
3. Run `python main.py train` and `python -m unittest discover -s tests -v`.
4. Check batch predictions with `python main.py predict --input examples/input_template.csv --output examples/predictions.csv`.
5. Run `python -m streamlit run app.py` and check the manual and batch screens after changing the UI.
6. Preserve raw data and its license; document model and schema changes.
