"""Read the catalogue without changing the original CSV."""
from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "movies.csv"
COLUMNS = {
    "movie_id", "title", "release_year", "genres", "director", "cast",
    "language", "duration", "rating", "vote_count", "description", "country",
}


def validate_dataset(movies):
    """Report problems that would make selection or ranking unreliable."""
    missing = COLUMNS.difference(movies.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if movies.empty:
        raise ValueError("The catalogue contains no movies.")
    for column in ("movie_id", "title", "genres", "description"):
        if movies[column].isna().any() or movies[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty value in {column}.")
    if not movies["movie_id"].is_unique:
        raise ValueError("Each movie needs a unique ID.")


def load_movies(path=DATA_FILE):
    """Keep IDs as text so a missing optional field cannot change their type."""
    try:
        movies = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The catalogue is empty.") from error
    if "movie_id" in movies:
        movies["movie_id"] = movies["movie_id"].str.strip()
    validate_dataset(movies)
    for field in COLUMNS:
        movies[field] = movies[field].str.strip()
    for field in ("release_year","duration","rating","vote_count"):
        raw=movies[field].str.replace(r"(?i)\s*min$", "", regex=True) if field=="duration" else movies[field]
        values=pd.to_numeric(raw,errors="coerce")
        bad=movies[field].ne("") & values.isna()
        if bad.any():
            raise ValueError(f"Invalid numeric value in {field}.")
    return movies
