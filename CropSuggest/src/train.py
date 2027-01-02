"""Reproducible decision tree baseline."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def split_data(features, target, test_size=0.2, random_state=42):
    """Reserve one fifth of the rows before fitting anything."""
    return train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )


def make_model(max_depth=None, min_samples_leaf=2, random_state=42):
    """Return an unfitted estimator."""
    return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state)


def evaluate(model, features, target):
    """Measure accuracy on unseen rows."""
    return accuracy_score(target, model.predict(features))
