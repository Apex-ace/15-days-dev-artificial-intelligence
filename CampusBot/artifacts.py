"""Safe-by-convention trusted local joblib artifact and knowledge-base fingerprint."""
import hashlib
import joblib
import sklearn
from pathlib import Path
from config import MODEL_FILE, DATA_FILE, SCHEMA_VERSION

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_model(model, metadata, path=MODEL_FILE, data_path=DATA_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"metadata":metadata,"data_sha256":fingerprint(data_path),
                 "schema_version":SCHEMA_VERSION,"sklearn_version":sklearn.__version__},path,compress=3)

def load_model(path=MODEL_FILE, data_path=DATA_FILE):
    # Never load pickle/joblib files from untrusted sources.
    payload = joblib.load(path)
    if payload["schema_version"]!=SCHEMA_VERSION or payload["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Model version mismatch. Run python train.py.")
    if payload["data_sha256"]!=fingerprint(data_path):
        raise ValueError("Knowledge base changed. Run python train.py.")
    return payload["model"],payload["metadata"]
