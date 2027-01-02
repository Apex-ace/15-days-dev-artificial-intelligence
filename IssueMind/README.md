# IssueMind — duplicate issue retrieval

Offline duplicate detection using the supplied synthetic 500 issue reports and 600 labeled pairs. Original source tables and deterministic generator are preserved.

## Run (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py train
python main.py evaluate
python main.py search --repository demo/invoice-editor --title "Invoice draft regression" --description "Cannot reach Save behind the floating menu" --include-below
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Linux/macOS: activate with `source .venv/bin/activate`. The fitted model is included and does not require retraining with matching dependencies. Only load trusted local joblib files. `--exclude ISSUE_ID` prevents a known issue matching itself. `--include-below` lists ranked review candidates even if they fall below the learned duplicate cutoff. By default only above-cutoff candidates are returned.

## Model

- Use text fields title and description only. No repository ID, issue ID, category, date, status or duplicate group is passed as a feature. Repository is used for splitting and candidate filtering.
- Train word and character TF-IDF encoders on six training repositories only.
- Construct 15 symmetric pair features: title, body and combined cosine similarities; title/body cross similarities; token overlap; length ratio and exact-text indicators.
- Expand provided query records against all other issues in each repository using the existing duplicate-group labels. This includes realistic hard negatives in the full search candidate scope; no fabricated reports or labels.
- Train class-weighted logistic regression, random forest and histogram gradient boosting. Select by validation average precision on full-pool pairs and choose the threshold maximizing validation F1. Freeze the selected model and cutoff before evaluating the remaining repositories.

The original 600 labeled pairs are separately assessed, and retrieval metrics use the entire same-repository pool. Repository boundaries keep all related groups together. The synthetic symptom templates are shared across repositories. Scores are uncalibrated model scores, not a guarantee of duplicate status. Every flagged result needs human review.

## Results

Selected Random Forest. Training 6 repositories / 300 issues, validation 2 / 100, test 2 / 100. The 980-pair test pool comprises 20 queries with 49 candidates each, including 60 positives.

- Full-pool test precision: 82.76%; recall: 40.00%; F1: 0.5393; average precision: 0.5579.
- At cutoff: 24 true positives, 5 false positives, 36 false negatives, 915 true negatives.
- Original held-out labeled pairs: 96.00% precision, 40.00% recall, 69.17% accuracy.
- Unfiltered ranking Recall@5: 60.00%; Hit@5: 100% (20/20 queries); mean reciprocal rank: 1.0.
- These evaluation repositories were inspected during development while correcting candidate-pool scope. No thresholds or classifier selection use their labels, but this is not a blind external test.

A high hit rate is not full duplicate recall. The model misses many duplicates, and there is no validated real-world cross-repository matching. Use it as candidate discovery, not automatic merge logic.

## Code

`src/config.py` holds common settings; `data_loader.py` validates tables and partitions; `preprocessing.py` normalizes text; `embeddings.py` learns encoders and pair features; `train.py` fits and selects the model; `similarity.py` shares scoring and ranked search; `evaluation.py` computes classification/retrieval metrics; `artifacts.py` manages model persistence; `main.py`, `app.py`, and `notebooks/IssueMind.ipynb` use the same saved model. `generate_data.py` regenerates the supplied synthetic dataset (overwrites the source tables).

The CLI, notebook code, and automated tests were executed. The existing Streamlit interface was simplified and syntax-checked; Streamlit was not installed in the execution environment, so it was not launched.
