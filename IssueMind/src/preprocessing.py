"""Normalize only the visible issue title and description."""
import re
import unicodedata
import pandas as pd

def clean(*fields):
    content=" ".join(str(x) for x in fields if x is not None and pd.notna(x))
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",content).casefold()))

def texts(frame):
    return [clean(a,b) for a,b in zip(frame.title,frame.description)]

def normalize_query(title,description=""):
    if not isinstance(title,str) or not isinstance(description,str):
        raise ValueError("Title and description must be text.")
    if not clean(title,description):
        raise ValueError("Enter an issue title or description containing words.")
    return clean(title),clean(description)
