"""Validate numeric counts, amenity categories, and target values."""
import numpy as np
import pandas as pd
from .config import DATA,FEATURES,NUMERIC,BINARY,FURNISHING,TARGET

def validate_inputs(frame):
    if not isinstance(frame,pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Provide a nonempty table with unique column names.")
    missing=set(FEATURES)-set(frame)
    if missing:
        raise ValueError("Missing features: "+", ".join(sorted(missing)))
    x=frame[FEATURES].copy()
    x[NUMERIC]=x[NUMERIC].apply(pd.to_numeric,errors="raise").astype(float)
    if not np.isfinite(x[NUMERIC].to_numpy()).all():
        raise ValueError("Numeric fields must be finite and present.")
    if (x[["area","bedrooms","bathrooms","stories"]]<=0).any().any() or (x.parking<0).any():
        raise ValueError("Area, bedrooms, bathrooms and stories must be positive; parking cannot be negative.")
    counts=x[["bedrooms","bathrooms","stories","parking"]]
    if not (counts%1==0).all().all():
        raise ValueError("Room, storey and parking counts must be whole numbers.")
    for col in BINARY:
        x[col]=x[col].astype("string").str.strip().str.lower()
        if not x[col].isin(["yes","no"]).all():
            raise ValueError(f"{col} must be yes or no.")
    x["furnishingstatus"]=x["furnishingstatus"].astype("string").str.strip().str.lower()
    if not x.furnishingstatus.isin(FURNISHING).all():
        raise ValueError("Invalid furnishingstatus; use furnished, semi-furnished or unfurnished.")
    return x

def load_data(path=DATA):
    df=pd.read_csv(path)
    if TARGET not in df:
        raise ValueError("Missing price target.")
    x=validate_inputs(df)
    y=pd.to_numeric(df[TARGET],errors="raise")
    if not np.isfinite(y).all() or (y<=0).any():
        raise ValueError("Prices must be finite and positive.")
    df=x.assign(price=y.astype(float))
    return df

def select_data(frame):
    return validate_inputs(frame),frame[TARGET]
