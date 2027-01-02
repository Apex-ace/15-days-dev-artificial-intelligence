"""Reproducible linear regression baseline."""
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .splitting import holdout


def split_data(features, target, test_size=0.2, random_state=42):
    """Reserve one fifth of the rows before fitting anything."""
    return holdout(features, target, test_size, random_state, classification=False)


def make_model(alpha=0.0):
    """Return an unfitted estimator."""
    if alpha < 0:
        raise ValueError("alpha cannot be negative.")
    estimator = Ridge(alpha=alpha) if alpha else LinearRegression()
    return make_pipeline(StandardScaler(), estimator)


def evaluate(model, features, target):
    """Measure mean absolute error on unseen rows."""
    return mean_absolute_error(target, model.predict(features))


def evaluate_details(model, features, target):
    predictions = model.predict(features)
    return {"mae": mean_absolute_error(target, predictions),
            "rmse": mean_squared_error(target, predictions) ** 0.5,
            "r2": r2_score(target, predictions)}
