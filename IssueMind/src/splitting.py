"""Group-disjoint calibration/test queries, shared unlabeled candidate pool."""
from sklearn.model_selection import GroupShuffleSplit

def query_split(frame,pairs,calibration_size=0.5,seed=42):
    query=frame.loc[pairs.issue_a.unique()].copy()
    groups=[f"group:{g}" if g else f"single:{i}" for i,g in zip(query.index,query.duplicate_group)]
    splitter=GroupShuffleSplit(n_splits=1,train_size=calibration_size,random_state=seed)
    a,b=next(splitter.split(query,groups=groups))
    calibration=query.index[a]; test=query.index[b]
    pool=frame.drop(query.index)
    return pool,query.loc[calibration],query.loc[test],pairs[pairs.issue_a.isin(calibration)],pairs[pairs.issue_a.isin(test)]
