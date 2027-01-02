"""Reproducible k-nearest neighbors baseline."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from .splitting import holdout


def split_data(features, target, test_size=0.2, random_state=42):
    """Reserve one fifth of the rows before fitting anything."""
    return holdout(features, target, test_size, random_state, classification=True)


def make_model(n_neighbors=5):
    """Return an unfitted estimator."""
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=n_neighbors))


def evaluate(model, features, target):
    """Measure accuracy on unseen rows."""
    return accuracy_score(target, model.predict(features))
