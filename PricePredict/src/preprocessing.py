"""Grouped partitions and model-specific preprocessing pipelines."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit,GroupKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.pipeline import Pipeline
from .config import FEATURES,NUMERIC,CATEGORICAL,BINARY,FURNISHING,TARGET
from .load_data import validate_inputs

DERIVED=["area_per_bedroom","bathrooms_per_bedroom","amenity_count"]
def feature_groups(frame):
    # Group every identical full set of predictors, regardless of target.
    return pd.util.hash_pandas_object(frame[FEATURES],index=False).to_numpy()

def engineer(frame):
    x=validate_inputs(frame)
    x[DERIVED[0]]=x.area/x.bedrooms
    x[DERIVED[1]]=x.bathrooms/x.bedrooms
    x[DERIVED[2]]=x[BINARY].eq("yes").sum(axis=1).astype(float)
    if not np.isfinite(x[NUMERIC+DERIVED].to_numpy()).all():
        raise ValueError("Derived inputs overflowed.")
    return x

def split(frame,config,manifest=None):
    groups=feature_groups(frame)
    if manifest is not None:
        m=pd.read_csv(manifest)
        required={"row_id","price","split"}
        if required-set(m) or len(m)!=len(frame) or set(m.row_id)!=set(range(len(frame))) or not m.row_id.is_unique:
            raise ValueError("Split manifest does not identify each source row exactly once.")
        m=m.sort_values("row_id")
        if not np.array_equal(m.price.to_numpy(float),frame[TARGET].to_numpy(float)):
            raise ValueError("Manifest prices do not match source rows.")
        if set(m.split)!={"train","validation","test"}:
            raise ValueError("Invalid manifest split names.")
        names=m.split.to_numpy()
        if pd.DataFrame({"group":groups,"split":names}).groupby("group").split.nunique().max()!=1:
            raise ValueError("Manifest leaks identical feature groups across partitions.")
        result={k:frame.loc[names==v].copy() for k,v in [("train","train"),("calibration","validation"),("test","test")]}
    else:
        train_pos,rest_pos=next(GroupShuffleSplit(n_splits=1,train_size=.6,random_state=config.seed).split(frame,groups=groups))
        cal,test=next(GroupShuffleSplit(n_splits=1,train_size=.5,random_state=config.seed+1).split(frame.iloc[rest_pos],groups=groups[rest_pos]))
        result={"train":frame.iloc[train_pos].copy(),"calibration":frame.iloc[rest_pos[cal]].copy(),"test":frame.iloc[rest_pos[test]].copy()}
    if any(len(f)<2 for f in result.values()):
        raise ValueError("Insufficient records per partition.")
    return result

def pipeline(estimator,scale=False,derived=False,numeric_only=False):
    nums=NUMERIC+DERIVED if derived else NUMERIC
    branches=[("numeric",StandardScaler() if scale else "passthrough",nums)]
    if not numeric_only:
        branches.append(("categorical",OneHotEncoder(categories=[["no","yes"]]*len(BINARY)+[list(FURNISHING)],handle_unknown="error",sparse_output=False),CATEGORICAL))
    transformer=ColumnTransformer(branches,remainder="drop")
    return Pipeline([("features",FunctionTransformer(engineer,validate=False) if derived else "passthrough"),
                     ("preprocessing",transformer),("regressor",estimator)])

def grouped_cv(config,groups):
    if len(np.unique(groups))<config.folds:
        raise ValueError("Not enough distinct feature groups for CV.")
    return GroupKFold(n_splits=config.folds,shuffle=True,random_state=config.seed)
