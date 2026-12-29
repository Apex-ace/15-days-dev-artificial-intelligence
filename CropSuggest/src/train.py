"""Reproducible decision tree baseline."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def split_data(features, target):
    """Reserve one fifth of the rows before fitting anything."""
    return train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )


def make_model():
    """Return an unfitted estimator."""
    return DecisionTreeClassifier(random_state=42)


def evaluate(model, features, target):
    """Measure accuracy on unseen rows."""
    return accuracy_score(target, model.predict(features))
