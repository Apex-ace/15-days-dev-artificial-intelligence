"""Hold back the last fifth of the original sequence."""

from .data_loader import FEATURES


def split_three(df, calibration_size=0.2, test_size=0.2):
    if not 0 < calibration_size < 1 or not 0 < test_size < 1 or calibration_size+test_size >= 1:
        raise ValueError("Invalid calibration/test sizes")
    a=int(len(df)*(1-calibration_size-test_size)); b=int(len(df)*(1-test_size))
    if a<2 or b<=a or b>=len(df): raise ValueError("Insufficient records for three splits")
    return df.iloc[:a],df.iloc[a:b],df.iloc[b:]


def sensors(df):
    return df[FEATURES]


def split(df, test_size=0.2):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    cut = int(round((1 - test_size) * len(df), 10))
    if cut < 2 or cut >= len(df):
        raise ValueError("More records required.")
    return df.iloc[:cut], df.iloc[cut:]
