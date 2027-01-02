"""Local, trusted model artifacts with explicit schema and version integrity."""
from pathlib import Path
import hashlib,json,os,tempfile
import joblib
import sklearn
import pandas as pd
import numpy as np

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_artifact(model,report,folder,source,features):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as d:
        d=Path(d); model_path=d/"model.joblib"
        joblib.dump(model,model_path)
        meta={"features":list(features),"sklearn_version":sklearn.__version__,
              "data_sha256":digest(source),"model_sha256":digest(model_path),"report":report}
        metadata=d/"metadata.json";metadata.write_text(json.dumps(meta,indent=2,allow_nan=False))
        os.replace(model_path,folder/"model.joblib");os.replace(metadata,folder/"metadata.json")
    return meta

def load_artifact(folder):
    """Only load a model you trained or trust; a checksum is not authentication."""
    folder=Path(folder);meta=json.loads((folder/"metadata.json").read_text())
    path=folder/"model.joblib"
    if digest(path)!=meta["model_sha256"]: raise ValueError("Model integrity check failed")
    if meta["sklearn_version"]!=sklearn.__version__: raise ValueError("scikit-learn version mismatch; retrain or recreate the training environment")
    model=joblib.load(path)
    if list(getattr(model,"feature_names_in_",[]))!=meta["features"]:
        raise ValueError("Model input schema mismatch")
    return model,meta

def sample_frame(values,features,categorical=()):
    if not isinstance(values,dict) or set(values)!=set(features):
        raise ValueError(f"Provide exactly these fields: {features}")
    row={}
    for field in features:
        if field in categorical:
            if not isinstance(values[field],str) or not values[field].strip(): raise ValueError(f"{field} requires a category")
            row[field]=values[field].strip().lower()
        else:
            if isinstance(values[field],bool): raise ValueError(f"{field} must be numeric")
            number=float(values[field])
            if not np.isfinite(number): raise ValueError(f"{field} must be finite")
            row[field]=number
    return pd.DataFrame([row],columns=features)
