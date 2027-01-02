"""Persist trusted fitted catalogue index and ensure CSV has not changed."""
from pathlib import Path
import hashlib
import joblib
import sklearn
from config import DATA_FILE,MODEL_FILE,SCHEMA_VERSION,COLUMNS

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_model(model,metadata,path=MODEL_FILE,data=DATA_FILE):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"metadata":metadata,"schema":SCHEMA_VERSION,"columns":COLUMNS,
                 "sklearn_version":sklearn.__version__,"data":fingerprint(data)},path,compress=3)

def load_model(path=MODEL_FILE,data=DATA_FILE):
    # Do not load untrusted joblib/pickle artifacts.
    p=joblib.load(path)
    if p["schema"]!=SCHEMA_VERSION or p["columns"]!=COLUMNS or p["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Model version mismatch. Run python train.py.")
    if data is not None and p["data"]!=fingerprint(data):
        raise ValueError("Catalogue changed. Run python train.py.")
    return p["model"],p["metadata"]
