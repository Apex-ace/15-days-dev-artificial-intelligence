"""Rank movies using explicit content components, with optional preferences."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from config import COLUMNS
from preprocessing import preprocess_text,jaccard

@dataclass(frozen=True)
class Filters:
    genre:str|None=None
    language:str|None=None
    year_min:int|None=None
    year_max:int|None=None
    min_rating:float|None=None
    max_duration:int|None=None
    def __post_init__(self):
        if self.year_min is not None and self.year_max is not None and self.year_min>self.year_max:
            raise ValueError("Minimum year exceeds maximum year.")
        if self.min_rating is not None and not 0<=self.min_rating<=10:
            raise ValueError("Minimum rating must be between 0 and 10.")
        if self.max_duration is not None and self.max_duration<=0:
            raise ValueError("Maximum duration must be positive.")

def search_movie(movies,query):
    query=query.strip()
    if not query:
        return movies.iloc[:0]
    return movies[movies.title.str.contains(query,case=False,regex=False)]

def available_genres(movies):
    return sorted({g.title() for gs in movies.genre_set for g in gs})

def preference_mask(movies,filters):
    mask=np.ones(len(movies),dtype=bool)
    if filters.genre:
        g=preprocess_text(filters.genre)
        mask&=movies.genre_set.map(lambda x:g in x).to_numpy()
    if filters.language:
        mask&=(movies.language_key==preprocess_text(filters.language)).to_numpy()
    if filters.year_min is not None:
        mask&=(movies.year_value>=filters.year_min).to_numpy()
    if filters.year_max is not None:
        mask&=(movies.year_value<=filters.year_max).to_numpy()
    if filters.min_rating is not None:
        mask&=(movies.rating_value>=filters.min_rating).to_numpy()
    if filters.max_duration is not None:
        mask&=(movies.duration_value<=filters.max_duration).to_numpy()
    return mask

def quality_scores(model):
    m=model.movies
    r=m.rating_value.fillna(model.rating_prior).to_numpy()
    votes=m.vote_value.fillna(0).to_numpy()
    return (votes*r+model.vote_prior*model.rating_prior)/(votes+model.vote_prior)/10

def _seed_components(model,seed):
    m=model.movies
    plot=model.plot_scores(seed.plot_text)
    genre=np.array([jaccard(seed.genre_set,x) for x in m.genre_set])
    director=np.array([float(bool(seed.director_key) and seed.director_key==x) for x in m.director_key])
    cast=np.array([jaccard(seed.cast_set,x) for x in m.cast_set])
    crew=(director+cast)/2
    language=(m.language_key==seed.language_key).to_numpy(dtype=float) if seed.language_key else np.zeros(len(m))
    country=(m.country_key==seed.country_key).to_numpy(dtype=float) if seed.country_key else np.zeros(len(m))
    year=np.exp(-abs(m.year_value.to_numpy()-seed.year_value)/15)
    duration=np.exp(-abs(m.duration_value.to_numpy()-seed.duration_value)/45)
    context=(language+country+year+duration)/4
    return np.column_stack([plot,genre,crew,context])

def _rank(model,components,eligible,exclude_titles,k,filters,quality_weight,plot_only=False):
    if not 1<=k<=100:
        raise ValueError("top_k must be between 1 and 100.")
    if not 0<=quality_weight<=.3:
        raise ValueError("quality_weight must be between 0 and 0.3.")
    m=model.movies
    plot,genre,crew,context=components.T
    conf=model.config
    content=plot if plot_only else components@np.array([conf.plot_weight,conf.genre_weight,conf.crew_weight,conf.context_weight])
    quality=quality_scores(model)
    score=(1-quality_weight)*content+quality_weight*quality
    keep=eligible&preference_mask(m,filters)&(~m.title_key.isin(exclude_titles).to_numpy())
    result=m[COLUMNS].assign(plot_similarity=plot,genre_similarity=genre,crew_similarity=crew,
                            context_similarity=context,content_score=content,quality_score=quality,score=score)
    result=result.loc[keep].sort_values("score",ascending=False,kind="stable")
    result=result.assign(_title=result.title.map(preprocess_text)).drop_duplicates("_title").drop(columns="_title").head(k)
    return result

def recommend_movies(model,movie_ids,top_k=None,filters=Filters(),quality_weight=None):
    ids=[str(movie_ids)] if isinstance(movie_ids,(str,int)) else [str(i) for i in movie_ids]
    ids=list(dict.fromkeys(ids))
    if not ids:
        raise ValueError("Provide at least one movie ID.")
    m=model.movies
    seeds=m[m.movie_id.isin(ids)]
    if len(seeds)!=len(ids):
        raise ValueError("Unknown movie ID.")
    components=np.mean([_seed_components(model,row) for row in seeds.itertuples(index=False)],axis=0)
    # Quality and context alone must not recommend unrelated movies.
    eligible=(components[:,0]>0)|(components[:,1]>0)|(components[:,2]>0)
    return _rank(model,components,eligible,set(seeds.title_key),
                 model.config.top_k if top_k is None else top_k,filters,
                 model.config.quality_weight if quality_weight is None else quality_weight)

def recommend_text(model,plot,top_k=None,filters=Filters(),quality_weight=None):
    scores=model.plot_scores(plot)
    components=np.column_stack([scores,np.zeros((len(scores),3))])
    return _rank(model,components,scores>0,set(),model.config.top_k if top_k is None else top_k,
                 filters,model.config.quality_weight if quality_weight is None else quality_weight,plot_only=True)
