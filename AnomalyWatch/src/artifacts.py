"""Persist and load trusted local models with a version and input-contract check."""
import hashlib
import joblib
import sklearn
from pathlib import Path
from .config import ARTIFACT_PATH, SCHEMA_VERSION, INPUTS

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(bundle, metadata, path=ARTIFACT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"bundle": bundle, "metadata": metadata, "schema_version": SCHEMA_VERSION,
                 "inputs": INPUTS, "sklearn_version": sklearn.__version__}, path, compress=3)
    return path

def load_model(path=ARTIFACT_PATH):
    # joblib is pickle-based; never load untrusted artifacts.
    payload = joblib.load(path)
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("inputs") != INPUTS:
        raise ValueError("Artifact schema mismatch; retrain the model.")
    if payload.get("sklearn_version") != sklearn.__version__:
        raise ValueError("scikit-learn version mismatch; retrain the model with python main.py train.")
    return payload["bundle"], payload["metadata"]
