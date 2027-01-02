"""Trusted local artifact with schema and source-data identity checks."""
import hashlib
from pathlib import Path
import joblib
import sklearn
from .config import DATA, MODEL, FEATURES, SCHEMA_VERSION

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_model(bundle, metadata, path=MODEL, data=DATA):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"bundle":bundle,"metadata":metadata,"schema":SCHEMA_VERSION,"features":FEATURES,
                 "sklearn_version":sklearn.__version__,"data_sha256":fingerprint(data)},path,compress=3)

def load_model(path=MODEL, data=DATA):
    # joblib files use pickle; only load trusted local artifacts.
    p=joblib.load(path)
    if p["schema"]!=SCHEMA_VERSION or p["features"]!=FEATURES or p["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Model schema/version mismatch. Run python main.py train.")
    if data is not None and fingerprint(data)!=p["data_sha256"]:
        raise ValueError("Dataset changed. Retrain the model.")
    return p["bundle"],p["metadata"]
