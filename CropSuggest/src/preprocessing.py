"""Stratified holdout and model-specific transformations."""
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .config import Config

def split_data(features, target, config=Config()):
    return train_test_split(features,target,test_size=config.test_size,random_state=config.seed,stratify=target)

def validation_cv(y, config):
    if y.value_counts().min() < config.folds:
        raise ValueError("Not enough training samples per crop for stratified folds.")
    return StratifiedKFold(n_splits=config.folds,shuffle=True,random_state=config.seed)

def pipeline(estimator, scale=False):
    return Pipeline([("scale",StandardScaler() if scale else "passthrough"),("classifier",estimator)])
