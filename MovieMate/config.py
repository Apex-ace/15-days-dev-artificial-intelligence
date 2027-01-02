"""Shared recommendation settings; weights describe content rather than movie quality."""
from dataclasses import dataclass
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA_FILE=ROOT/"data/movies.csv"
MODEL_FILE=ROOT/"models/moviemate.joblib"
SCHEMA_VERSION=1
COLUMNS=["movie_id","title","release_year","genres","director","cast","language","duration",
         "rating","vote_count","description","country"]

@dataclass(frozen=True)
class Config:
    seed:int=42
    train_fraction:float=.70
    validation_fraction:float=.15
    plot_weight:float=.65
    genre_weight:float=.23
    crew_weight:float=.08
    context_weight:float=.04
    top_k:int=5
    quality_weight:float=0.
    word_weight_grid:tuple=(0.,.25,.5,.75,1.)
    def __post_init__(self):
        weights=(self.plot_weight,self.genre_weight,self.crew_weight,self.context_weight)
        if min(weights)<0 or abs(sum(weights)-1)>1e-9:
            raise ValueError("Content weights must be nonnegative and sum to 1.")
        if not 0<self.train_fraction<1 or not 0<self.validation_fraction<1 or self.train_fraction+self.validation_fraction>=1:
            raise ValueError("Train and validation fractions must leave a test set.")
        if not 0<=self.quality_weight<=.3 or not 1<=self.top_k<=100:
            raise ValueError("Invalid quality weight or result count.")
