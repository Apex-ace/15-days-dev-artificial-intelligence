"""Stratified holdout and model-specific transformations."""
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
import numpy as np
from .config import FEATURES, DERIVED
from .load_data import validate_inputs
from .config import Config

def split_data(features, target, config=Config()):
    return train_test_split(features,target,test_size=config.test_size,random_state=config.seed,stratify=target)

def validation_cv(y, config):
    if y.value_counts().min() < config.folds:
        raise ValueError("Not enough training samples per species for stratified folds.")
    return StratifiedKFold(n_splits=config.folds,shuffle=True,random_state=config.seed)

def engineer(frame):
    """Shape proxies from the measured dimensions; these are not measured areas."""
    x=validate_inputs(frame)
    x[DERIVED[0]]=x.sepal_length*x.sepal_width
    x[DERIVED[1]]=x.petal_length*x.petal_width
    x[DERIVED[2]]=x.sepal_length/x.sepal_width
    x[DERIVED[3]]=x.petal_length/x.petal_width
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Derived features overflowed; check centimetre measurements.")
    return x[FEATURES+DERIVED]

def pipeline(estimator, scale=False, derived=False):
    return Pipeline([("features",FunctionTransformer(engineer,validate=False) if derived else "passthrough"),
                     ("scale",StandardScaler() if scale else "passthrough"),("classifier",estimator)])
