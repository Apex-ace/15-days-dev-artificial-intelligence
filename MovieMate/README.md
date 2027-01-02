# MovieMate — content-based movie recommendation

Offline movie recommender using the supplied 540 fictional movie catalogue. The original CSV is unchanged. No user histories or ratings by individual user exist, so collaborative filtering is not appropriate.

## Run (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
python main.py
python main.py search --title "Paper Clock"
python main.py recommend --ids 1 --top-k 5
python main.py recommend --ids 1 2 --genre Fantasy --language English --min-rating 5 --quality-weight 0.1
python main.py plot --text "clockmaker meets a stranger who ages backwards"
python main.py evaluate
python -m unittest discover -s tests -v
```

Linux/macOS: activate with `source .venv/bin/activate`. The included model is already fitted. Retrain if the source catalogue or scikit-learn changes. Only load trusted joblib files.

## How the model works

1. Validate all 12 source fields; normalize genre, cast, director, language, country and text. Parse mixed duration units and numeric ratings/votes, preserving missing values.
2. Fit word (1–2 grams) and character (3–5 grams) TF-IDF vectorizers on plot text. Compare cosine similarities.
3. Tune the word/character mixture using the validation genre-masked benchmark. The final model indexes all 540 catalogue records using the selected mixture.
4. For movie ID requests, calculate plot similarity (65%), genre Jaccard overlap (23%), crew similarity (8%, mean of director match and cast overlap), and context similarity (4%, mean of language/country matches and exponential similarity in year/runtime). These metadata weights are configurable heuristics, not learned from user feedback.
5. Optional quality weight 0–0.3 blends content with a vote-count-shrunk rating. Missing ratings use the catalogue mean; missing votes contribute zero evidence. Quality does not override the requirement for content overlap.
6. Multiple seed IDs are averaged; all seed titles are excluded. Apply optional genre, language, year, minimum rating and maximum duration filters before ranking. Return distinct titles and a breakdown of each score. Free-text plot requests use plot similarity only (plus optional quality and filters).

All numeric scores are relative model scores, not probabilities or personalized satisfaction. Title and ID are for lookup and exclusion.

## Evaluation

Seeded split (378 train catalog entries, 81 validation queries, 81 test queries). Vocabulary is fitted only on training text. Genre fields are hidden from the retrieval score; graded genre Jaccard overlap is used as a relevance proxy. Validation selects word-only TF-IDF (word weight 1.0) from five blends. Then assess the same encoder on 81 held-out queries against the training catalogue before refitting production on all 540 rows.

| Metric at 5 | Selected plot encoder | Random ranking |
|---|---:|---:|
| Mean genre-overlap precision | 90.62% | 26.42% |
| Genre hit rate | 100% | 69.14% |
| Graded NDCG | 0.5508 | 0.1101 |
| Mean genre Jaccard | 0.5523 | 0.1128 |

The selected plot encoder equals the word-only baseline and is not evidence of improvement over it. The benchmark does **not** measure actual user relevance or validate the manually chosen hybrid weights. The source is synthetic and its stories share templates.

## Project files

- config.py — paths, weights and evaluation options.
- preprocessing.py — common normalized fields and numeric parsing.
- data_loader.py — input validation.
- model.py — fitted plot encoders and catalogue.
- evaluation.py — genre-masked retrieval metrics and selection.
- train.py — benchmark and full index training.
- artifacts.py — save/load and source fingerprint checks.
- recommender.py — shared seed/profile and text ranking, score components and filters.
- main.py — menu and command-line interface.
- notebooks/MovieMate.ipynb — same workflow.
- models/moviemate.joblib — index and benchmark metadata.
- tests/ — validation, consistency and persistence tests.

Source catalogue attribution: original synthetic MovieMate catalogue offered under CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/). Titles, credits, plots and audience figures are fictional.
