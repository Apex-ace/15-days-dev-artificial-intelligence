"""Leakage-aware split; feature-identical observations never cross partitions."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedGroupKFold

def groups_for(features):
    return pd.util.hash_pandas_object(features, index=False).to_numpy()

def holdout(features, target, test_size=0.2, random_state=42, classification=True):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one")
    groups = groups_for(features)
    labels = set(target)
    desired = target.value_counts(normalize=True) if classification else None
    best = None
    # Choose using group coverage and label distribution, never model performance.
    splitter = GroupShuffleSplit(n_splits=64, test_size=test_size, random_state=random_state)
    for a,b in splitter.split(features,target,groups):
        y_a,y_b=target.iloc[a],target.iloc[b]
        if classification and (set(y_a)!=labels or set(y_b)!=labels):
            continue
        imbalance = (y_b.value_counts(normalize=True).reindex(desired.index,fill_value=0)-desired).abs().sum() if classification else 0
        cost = abs(len(b)/len(features)-test_size)+float(imbalance)
        if best is None or cost < best[0]:
            best=(cost,a,b)
    if best is None:
        raise ValueError("Cannot form a group-disjoint split covering every class")
    _,a,b=best
    assert not set(groups[a]).intersection(groups[b])
    return features.iloc[a],features.iloc[b],target.iloc[a],target.iloc[b]

def folds(features,target,classification=True,seed=42,n_splits=5):
    groups=groups_for(features)
    if classification:
        counts=pd.DataFrame({"label":target.to_numpy(),"group":groups}).groupby("label").group.nunique()
        n_splits=min(n_splits,int(counts.min()))
        if n_splits<2: raise ValueError("Insufficient unique training groups per class")
        splitter=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    else:
        n_splits=min(n_splits,len(set(groups)))
        if n_splits<2: raise ValueError("Insufficient unique training groups")
        splitter=GroupKFold(n_splits=n_splits)
    result=list(splitter.split(features,target,groups))
    if classification and any(set(target.iloc[a])!=set(target) or set(target.iloc[b])!=set(target) for a,b in result):
        raise ValueError("A cross-validation fold omits a class; revise group count")
    return result
