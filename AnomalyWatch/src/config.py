"""Single source of truth for the input contract and experiment settings."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/ai4i2020.csv"
OUTPUT_DIR = ROOT / "outputs"
ARTIFACT_PATH = ROOT / "models/anomalywatch.joblib"
FEATURES = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
INPUTS = ["Type", *FEATURES]
TARGET = "Machine failure"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FLAGS = [TARGET, *MODES]
TYPES = ("L", "M", "H")
DERIVED = ["Temperature difference [K]", "Mechanical power [W]", "Wear torque [Nm min]"]
MODEL_INPUTS = [*INPUTS, *DERIVED]
SCHEMA_VERSION = 2

@dataclass(frozen=True)
class Config:
    seed: int = 42
    train_fraction: float = .60
    validation_fraction: float = .20
    anomaly_normal_alert_rate: float = .04
    beta: float = 2.0

    def __post_init__(self):
        if not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1
                and self.train_fraction + self.validation_fraction < 1):
            raise ValueError("Training and validation fractions must leave a test partition.")
        if not 0 < self.anomaly_normal_alert_rate < .5:
            raise ValueError("Normal alert rate must be between 0 and 0.5.")
        if not 0 < self.beta <= 10:
            raise ValueError("F-beta must be positive and at most 10.")
