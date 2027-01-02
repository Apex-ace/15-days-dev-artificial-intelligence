"""Normalize text, pipe-separated tokens and mixed numeric fields."""
import re
import unicodedata
import numpy as np
import pandas as pd

def preprocess_text(text):
    if not isinstance(text,str):
        raise ValueError("Expected text.")
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",text).casefold()))

def tokens(value):
    return frozenset(preprocess_text(s) for s in str(value).split("|") if preprocess_text(s))

def jaccard(a,b):
    return len(a&b)/len(a|b) if a and b else 0.

def numeric(series,name,minimum,maximum=None,optional=False):
    text=series.astype(str).str.strip()
    value=pd.to_numeric(text.replace("",np.nan),errors="coerce")
    bad=(text.ne("")&value.isna())|(~np.isfinite(value)&value.notna())|(value<minimum)
    if maximum is not None:
        bad|=value>maximum
    if not optional:
        bad|=value.isna()
    if bad.any():
        raise ValueError(f"Invalid {name} value.")
    return value.astype(float)

def prepare(movies):
    m=movies.copy()
    for col in ["movie_id","title","director","language","country","description","genres","cast"]:
        m[col]=m[col].str.strip()
    m["genre_set"]=m.genres.map(tokens)
    m["cast_set"]=m.cast.map(tokens)
    m["director_key"]=m.director.map(preprocess_text)
    m["language_key"]=m.language.map(preprocess_text)
    m["country_key"]=m.country.map(preprocess_text)
    m["title_key"]=m.title.map(preprocess_text)
    m["plot_text"]=m.description.map(preprocess_text)
    m["year_value"]=numeric(m.release_year,"release_year",1800,2200)
    duration=m.duration.str.strip().str.replace(r"\s*(?:min|mins|minutes)$","",case=False,regex=True)
    m["duration_value"]=numeric(duration,"duration",1,1000)
    m["rating_value"]=numeric(m.rating,"rating",0,10,optional=True)
    m["vote_value"]=numeric(m.vote_count,"vote_count",0,optional=True)
    for col in ("year_value","duration_value","vote_value"):
        v=m[col].dropna()
        if not (v%1==0).all():
            raise ValueError(f"{col} must contain integers.")
    return m
