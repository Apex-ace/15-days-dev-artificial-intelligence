"""Train a supervised failure classifier and an independent novelty detector."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from .config import Config, TARGET, FEATURES, SCHEMA_VERSION
from .preprocessing import features, transformer

@dataclass
class ModelBundle:
    classifier: object
    anomaly: object
    classifier_name: str
    failure_threshold: float
    anomaly_threshold: float
    config: Config
    validation_candidates: list
    reference_ranges: dict
    schema_version: int = SCHEMA_VERSION

def select_threshold(y, probabilities, beta):
    p, r, t = precision_recall_curve(y, probabilities)
    b = beta ** 2
    scores = np.divide((1+b)*p[:-1]*r[:-1], b*p[:-1]+r[:-1],
                       out=np.zeros_like(t), where=(b*p[:-1]+r[:-1]) != 0)
    best = np.flatnonzero(np.isclose(scores, scores.max(), rtol=1e-12, atol=1e-12))[-1]
    return float(t[best]), float(scores[best])

def fit(train, validation, config=Config()):
    X, V = features(train), features(validation)
    y, vy = train[TARGET], validation[TARGET]
    candidates = {
        "Logistic regression": LogisticRegression(class_weight="balanced", max_iter=1500, random_state=config.seed),
        "Random forest": RandomForestClassifier(n_estimators=240, min_samples_leaf=2, class_weight="balanced_subsample", random_state=config.seed, n_jobs=2),
        "Histogram gradient boosting": HistGradientBoostingClassifier(max_iter=180, learning_rate=.07, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1, class_weight="balanced", random_state=config.seed, early_stopping=False),
    }
    rows, models = [], {}
    for name, estimator in candidates.items():
        pipe = make_pipeline(transformer(), estimator).fit(X, y)
        prob = pipe.predict_proba(V)[:, 1]
        threshold, fbeta = select_threshold(vy, prob, config.beta)
        rows.append({"model": name, "average_precision": float(average_precision_score(vy, prob)),
                     "threshold": threshold, "f_beta": fbeta})
        models[name] = pipe
    best = max(rows, key=lambda row: (row["average_precision"], row["f_beta"]))
    normal_train = X.loc[y == 0]
    anomaly = make_pipeline(transformer(), IsolationForest(n_estimators=200, contamination="auto",
                             random_state=config.seed, n_jobs=2)).fit(normal_train)
    val_scores = -anomaly.score_samples(V.loc[vy == 0])
    cutoff = float(np.quantile(val_scores, 1 - config.anomaly_normal_alert_rate))
    ranges = {f: {"min": float(train[f].min()), "max": float(train[f].max()),
                  "median": float(train[f].median())} for f in FEATURES}
    return ModelBundle(models[best["model"]], anomaly, best["model"], best["threshold"],
                       cutoff, config, rows, ranges)
