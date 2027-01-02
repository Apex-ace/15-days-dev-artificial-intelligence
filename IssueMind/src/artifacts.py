"""Trusted local model persistence and source identity checks."""
import hashlib
from pathlib import Path
import joblib
import sklearn
from .config import DATA, MODEL, SCHEMA_VERSION
from .embeddings import FEATURE_NAMES

def fingerprints(folder):
    return {name:hashlib.sha256((Path(folder)/name).read_bytes()).hexdigest() for name in ("issues.csv","duplicate_pairs.csv")}

def save_model(model,metadata,path=MODEL,data=DATA):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"metadata":metadata,"schema":SCHEMA_VERSION,"features":FEATURE_NAMES,
                 "sklearn_version":sklearn.__version__,"data":fingerprints(data)},path,compress=3)

def load_model(path=MODEL,data=DATA):
    # Pickle-based joblib artifacts must be trusted.
    p=joblib.load(path)
    if p["schema"]!=SCHEMA_VERSION or p["features"]!=FEATURE_NAMES or p["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Model schema/version mismatch. Run python main.py train.")
    if data is not None and p["data"]!=fingerprints(data):
        raise ValueError("Source benchmark changed. Run python main.py train.")
    return p["model"],p["metadata"]
