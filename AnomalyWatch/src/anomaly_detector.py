"""Learn a reference distribution using sensor inputs alone."""

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from .preprocessing import sensors


def fit(train, rate=0.04, n_estimators=100, random_state=42):
    if not 0 < rate <= 0.5:
        raise ValueError("Contamination must be above zero and at most 0.5.")
    if not isinstance(n_estimators, int) or n_estimators < 1:
        raise ValueError("n_estimators must be a positive integer.")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(n_estimators=n_estimators, random_state=random_state, contamination=rate),
    )
    return model.fit(sensors(train))
