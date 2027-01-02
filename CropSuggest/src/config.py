"""Shared feature schema, model paths, and training options."""
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/dataset.csv"
MODEL = ROOT / "models/crop_model.joblib"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
PROMPTS = ["Nitrogen ratio", "Phosphorus ratio", "Potassium ratio", "Temperature (C)",
           "Relative humidity (%)", "Soil pH", "Rainfall (mm; dataset period)"]
SCHEMA_VERSION = 1

@dataclass(frozen=True)
class Config:
    seed: int = 42
    test_size: float = .20
    folds: int = 5
    low_score: float = .65

    def __post_init__(self):
        if not .1 <= self.test_size <= .4:
            raise ValueError("Test fraction must be between .1 and .4.")
        if self.folds < 2 or not 0 < self.low_score < 1:
            raise ValueError("Invalid folds or low-score threshold.")
