"""Shared experiment settings."""
from dataclasses import dataclass
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/raw"
MODEL=ROOT/"models/issuemind.joblib"
SCHEMA_VERSION=1
DISPLAY_COLUMNS=["repository","title","description","category","status","created_at"]
@dataclass(frozen=True)
class Config:
    seed:int=42
    train_repositories:int=6
    validation_repositories:int=2
    top_k:int=5
    beta:float=1.0
    def __post_init__(self):
        if self.train_repositories<1 or self.validation_repositories<1 or self.top_k<1 or self.beta<=0:
            raise ValueError("Invalid experiment settings.")
