"""Hold back the last fifth of the original sequence."""

from .data_loader import FEATURES


def sensors(df):
    return df[FEATURES]


def split(df, test_size=0.2):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    cut = int(round((1 - test_size) * len(df), 10))
    if cut < 2 or cut >= len(df):
        raise ValueError("More records required.")
    return df.iloc[:cut], df.iloc[cut:]
