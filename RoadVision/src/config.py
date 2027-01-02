"""Shared image, mapping, artifact and review settings."""
from pathlib import Path
from dataclasses import dataclass
import json
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
FILE=DATA/"frames.npz"
CLASS_FILE=DATA/"class_names.json"
LABELS=json.loads(CLASS_FILE.read_text())
CLASS_IDS=tuple(LABELS)
NAMES=tuple(LABELS.values())
IMAGE_SIZE=32
MODEL=ROOT/"models/roadvision.joblib"
WEIGHTS=ROOT/"models/cnn_weights.npz"
LEGACY=ROOT/"models/sign.keras"
SCHEMA_VERSION=1

@dataclass(frozen=True)
class Config:
    seed:int=42
    batch:int=96
    review_score:float=.8
    review_margin:float=.15
    min_contrast:float=.025
    def __post_init__(self):
        if self.batch<1 or not 0<self.review_score<1 or not 0<=self.review_margin<1 or not 0<=self.min_contrast<1:
            raise ValueError("Invalid settings.")
