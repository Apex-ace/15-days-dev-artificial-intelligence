"""Validate class order, image shape and disjoint track groups."""
from pathlib import Path
import hashlib
import numpy as np
from .config import DATA,FILE,MODEL,LABELS,NAMES,CLASS_IDS,IMAGE_SIZE

def encode(label):
    try:
        return CLASS_IDS.index(str(int(label)))
    except (TypeError,ValueError) as exc:
        raise ValueError(f"Unsupported GTSRB class: {label}") from exc

def validate(x,y,split,group,image_id):
    if x.dtype!=np.uint8 or x.shape!=(len(y),IMAGE_SIZE,IMAGE_SIZE,3):
        raise ValueError("Invalid cached RGB frames.")
    if any(a.ndim!=1 or len(a)!=len(y) for a in (y,split,group,image_id)):
        raise ValueError("Cache arrays must align.")
    if not np.issubdtype(y.dtype,np.integer) or not np.issubdtype(split.dtype,np.integer):
        raise ValueError("Labels and splits must be integer arrays.")
    if set(np.unique(split))!={0,1,2} or any(set(y[split==i])!=set(range(len(NAMES))) for i in range(3)):
        raise ValueError("Missing class or invalid split.")
    if len(np.unique(image_id))!=len(y):
        raise ValueError("Duplicate image IDs.")
    sets=[set(group[split==i]) for i in range(3)]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Physical-sign group leakage.")

def load(path=FILE):
    if not Path(path).exists():
        raise FileNotFoundError("Benchmark cache missing. Run python prepare_data.py.")
    with np.load(path,allow_pickle=False) as z:
        required=("x","y","split","group","image_id")
        if not set(required)<=set(z.files):
            raise ValueError("Old cache lacks group/ID metadata; run prepare_data.py.")
        arrays=tuple(z[k] for k in required)
    validate(*arrays)
    return arrays

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
