"""Shared housing feature schema and model configuration."""
from dataclasses import dataclass
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/raw/dataset.csv"
MANIFEST=ROOT/"data/processed/split_manifest.csv"
MODEL=ROOT/"models/price_model.joblib"
NUMERIC=["area","bedrooms","bathrooms","stories","parking"]
BINARY=["mainroad","guestroom","basement","hotwaterheating","airconditioning","prefarea"]
CATEGORICAL=BINARY+["furnishingstatus"]
FEATURES=NUMERIC+CATEGORICAL
TARGET="price"
FURNISHING=("furnished","semi-furnished","unfurnished")
SCHEMA_VERSION=1

@dataclass(frozen=True)
class Config:
    seed:int=42
    folds:int=5
    coverage:float=.90
    def __post_init__(self):
        if self.folds<2 or not .5<=self.coverage<1:
            raise ValueError("Invalid fold count or interval coverage.")
