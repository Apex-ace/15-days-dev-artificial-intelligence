"""Shared paths and model configuration."""
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data/knowledge_base.json"
EVAL_FILE = ROOT / "data/evaluation_queries.json"
MODEL_FILE = ROOT / "models/campusbot.joblib"
SCHEMA_VERSION = 1

@dataclass(frozen=True)
class Config:
    keyword_weight: float = 0.45
    # A wrong answer costs more than declining a known question.
    wrong_cost: float = 2.0
    min_score_grid: tuple = (.12, .16, .20, .24, .28, .32, .36, .40, .44, .48)
    margin_grid: tuple = (.025, .04, .06, .08, .10, .12)
    word_weight_grid: tuple = (.35, .60, .80, 1.0)

    def __post_init__(self):
        if not 0 <= self.keyword_weight <= 1 or self.wrong_cost <= 0:
            raise ValueError("Invalid retrieval settings.")
