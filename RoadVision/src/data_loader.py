"""Map benchmark IDs to consecutive softmax positions."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = json.loads((DATA / "class_names.json").read_text())
NAMES = list(LABELS.values())
FILE = DATA / "frames.npz"
MODEL = ROOT / "models/sign.keras"


def encode(label):
    return list(LABELS).index(str(int(label)))


def load(path=FILE):
    if not Path(path).is_file():
        raise FileNotFoundError("Image cache missing. Run python prepare_data.py first.")
    with np.load(path, allow_pickle=False) as archive:
        x, y, split = [archive[key] for key in ("x", "y", "split")]
    if (
        x.shape != (len(y), 32, 32, 3)
        or x.dtype != np.uint8
        or y.ndim != 1 or split.ndim != 1
        or not np.issubdtype(y.dtype, np.integer)
        or set(split) != {0, 1, 2}
        or set(y) != set(range(len(NAMES)))
        or len(split) != len(y)
        or any(set(y[split == i]) != set(range(len(NAMES))) for i in range(3))
    ):
        raise ValueError("Invalid image cache. Re-run python prepare_data.py")
    return x, y, split
