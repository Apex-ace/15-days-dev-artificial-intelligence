"""Load and validate the original catalogue without modifying source bytes."""
import pandas as pd
from config import DATA_FILE,COLUMNS
from preprocessing import prepare

def validate_dataset(movies):
    missing=set(COLUMNS)-set(movies)
    if movies.empty or missing or not movies.columns.is_unique:
        raise ValueError(f"Invalid catalogue; missing columns: {sorted(missing)}")
    for col in ("movie_id","title","genres","description"):
        if movies[col].str.strip().eq("").any():
            raise ValueError(f"Empty value in {col}.")
    if not movies.movie_id.str.strip().is_unique:
        raise ValueError("Each movie needs a unique ID.")
    m=prepare(movies)
    if not m.genre_set.map(bool).all() or m.plot_text.eq("").any() or m.title_key.eq("").any():
        raise ValueError("Every movie requires meaningful genres, title and description.")
    return m

def load_movies(path=DATA_FILE):
    try:
        m=pd.read_csv(path,dtype=str,keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Empty catalogue.") from exc
    return validate_dataset(m)
