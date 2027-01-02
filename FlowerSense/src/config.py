"""Shared feature schema, model paths, and training options."""
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/dataset.csv"
MODEL = ROOT / "models/flower_model.joblib"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"
PROMPTS = ["Sepal length (cm)", "Sepal width (cm)", "Petal length (cm)", "Petal width (cm)"]
DERIVED = ["sepal_area_proxy", "petal_area_proxy", "sepal_length_width_ratio", "petal_length_width_ratio"]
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
