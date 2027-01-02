# CampusBot

Offline FAQ chatbot for the fictional Larkfern College of Engineering. All 151 stored answers are fictional and unchanged. No network, LLM or API key is required.

## Run (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
python main.py
python main.py --question "Library opening hours please" --json
python -m unittest discover -s tests -v
```

On Linux/macOS: activate with `source .venv/bin/activate`. The included model is already fitted; retraining is optional until the knowledge base or scikit-learn version changes. Only load trusted joblib files.

## Model

The dataset has one canonical question per answer, so a supervised 151-class intent classifier is not appropriate. Word and character TF-IDF vectorizers learn from canonical questions and keywords. Cosine similarity ranks the stored FAQs. Validation queries choose the word/character mixture, minimum similarity and minimum top-two margin. Exact questions return their stored answer. Unknown or ambiguous queries trigger a fallback or clarification rather than inventing a response. Similarity scores are not calibrated probabilities.

- `config.py`: shared paths, model settings.
- `data_loader.py`: schema, duplicate and evaluation query validation.
- `preprocessing.py`: text normalization and domain abbreviations.
- `model.py`: learned retrieval, typo handling, ranking and abstention.
- `evaluation.py`: threshold selection and metrics.
- `train.py`: fitting, held-out evaluation, artifact creation.
- `artifacts.py`: version and knowledge-base fingerprint validation.
- `chatbot.py` / `main.py`: response selection and terminal interface.
- `notebooks/CampusBot.ipynb`: same model workflow.
- `data/evaluation_queries.json`: manually authored validation and evaluation paraphrases / unknown queries. `data/development_queries.json` is a previous diagnostic benchmark, not the final evaluation or a training source.

## Evaluation

Final benchmark: 87 manually authored evaluation queries (72 in-domain, 15 unknown/ambiguous). Thresholds are selected on validation queries only; evaluation results were inspected during development, so they are not a blind external test. 65 correct in-domain answers, 12 correctly declined unknown queries, 3 wrong answers, 7 declined in-domain queries. In-domain accuracy 90.28%, answer precision 95.59%, overall accuracy 88.51%. The model is not guaranteed to recognize every paraphrase or avoid all wrong matches. This is a small synthetic evaluation, not real student usage. Add independently labeled student queries and more paraphrases before deployment.

The notebook and CLI use the same persisted model. Update the JSON knowledge base then run training again; stale models are rejected.
