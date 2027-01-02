"""Persist the selected frozen CNN/learned head with exact class mapping."""
import joblib
import sklearn
from pathlib import Path
from .config import MODEL,CLASS_IDS,NAMES,SCHEMA_VERSION

def save(model,metadata,path=MODEL):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"metadata":metadata,"schema":SCHEMA_VERSION,
                 "class_ids":CLASS_IDS,"class_names":NAMES,"sklearn_version":sklearn.__version__},path,compress=3)

def restore(path=MODEL):
    # Pickle-based: only load trusted files.
    p=joblib.load(path)
    if p["schema"]!=SCHEMA_VERSION or p["class_ids"]!=CLASS_IDS or p["class_names"]!=NAMES or p["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Model class order/version mismatch. Retrain.")
    return p["model"],p["metadata"]
