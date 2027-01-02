"""Single inference route for supervised pair scoring and retrieval."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .config import Config, DISPLAY_COLUMNS
from .embeddings import pair_features
from .preprocessing import normalize_query

@dataclass
class DuplicateModel:
    encoder:object
    estimator:object
    name:str
    threshold:float
    config:Config

def score_pairs(model,left,right):
    return model.estimator.predict_proba(pair_features(model.encoder,left,right))[:,1]

def score_labeled(model,frame,pairs):
    return score_pairs(model,frame.loc[pairs.issue_a],frame.loc[pairs.issue_b])

def search(model,frame,title,description="",repository=None,exclude=None,top_k=None,include_below=False):
    title,description=normalize_query(title,description)
    if repository is None:
        raise ValueError("Select a repository; cross-repository duplicate matching was not trained.")
    if repository not in frame.repository.unique():
        raise ValueError("Repository is not present in the issue index.")
    pool=frame[frame.repository==repository].drop(index=exclude,errors="ignore") if exclude is not None else frame[frame.repository==repository]
    k=model.config.top_k if top_k is None else top_k
    if not 1<=k<=100:
        raise ValueError("top_k must be from 1 to 100.")
    if pool.empty:
        return pool[DISPLAY_COLUMNS].assign(score=pd.Series(dtype=float),duplicate_flag=pd.Series(dtype=bool))
    query=pd.DataFrame({"title":[title]*len(pool),"description":[description]*len(pool)})
    scores=score_pairs(model,query,pool)
    result=pool[DISPLAY_COLUMNS].assign(score=scores,duplicate_flag=scores>=model.threshold)
    if not include_below:
        result=result[result.duplicate_flag]
    return result.sort_values("score",ascending=False,kind="stable").head(k)
