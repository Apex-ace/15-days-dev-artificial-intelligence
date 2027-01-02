"""Validate issue identifiers and directed pairs."""

import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data/raw"


def load(folder=DATA):
    folder = Path(folder)
    issues = pd.read_csv(folder / "issues.csv").fillna("")
    pairs = pd.read_csv(folder / "duplicate_pairs.csv")
    required = set(
        "issue_id repository title description category status created_at duplicate_group".split()
    )
    if issues.empty or required - set(issues) or not issues.issue_id.is_unique:
        raise ValueError("Check issue columns and unique IDs")
    if issues.issue_id.eq("").any() or (issues.title.str.strip().eq("") & issues.description.str.strip().eq("")).any():
        raise ValueError("Issues need an ID and visible text.")
    if (
        pairs.empty
        or set(pairs) != {"issue_a", "issue_b", "is_duplicate"}
        or pairs.duplicated(["issue_a", "issue_b"]).any()
        or not pairs.is_duplicate.isin([0, 1]).all()
        or set(pairs.issue_a) & set(pairs.issue_b)
        or (set(pairs.issue_a) | set(pairs.issue_b)) - set(issues.issue_id)
    ):
        raise ValueError("Check query and candidate IDs and binary labels")
    return issues.set_index("issue_id"), pairs
