"""Trusted local model persistence and dataset version check."""
import hashlib
from pathlib import Path
import joblib
import sklearn
from .config import DATA,MODEL,FEATURES,SCHEMA_VERSION

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_model(model,metadata,path=MODEL,data=DATA):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"metadata":metadata,"schema":SCHEMA_VERSION,"features":FEATURES,
                 "sklearn_version":sklearn.__version__,"data":fingerprint(data)},path,compress=3)

def load_model(path=MODEL,data=DATA):
    # joblib is pickle-based. Only load trusted artifacts.
    p=joblib.load(path)
    if p["schema"]!=SCHEMA_VERSION or p["features"]!=FEATURES or p["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Model version mismatch. Run python main.py train.")
    if data is not None and p["data"]!=fingerprint(data):
        raise ValueError("Dataset changed. Run python main.py train.")
    return p["model"],p["metadata"]
