"""Multi-seed profile, exclusions, catalogue filters and diversity-aware reranking."""
import argparse,json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from data_loader import load_movies
from recommender import create_feature_matrix

def recommend_profile(movies,liked,disliked=(),top_k=10,genres=(),language=None,min_year=None,max_year=None,min_rating=None,
                      diversity=.35,dislike_weight=.65):
    if not liked or top_k<1 or not 0<=diversity<=1 or not 0<=dislike_weight<=2:raise ValueError("Invalid preferences")
    ids=movies.movie_id.astype(str).tolist(); liked=list(dict.fromkeys(map(str,liked)));disliked=list(dict.fromkeys(map(str,disliked)))
    if set(liked)&set(disliked) or not set(liked+disliked)<=set(ids):raise ValueError("Unknown or conflicting movie IDs")
    if min_year is not None and max_year is not None and min_year>max_year:raise ValueError("Invalid year range")
    mat=create_feature_matrix(movies)
    lp=[ids.index(x) for x in liked];dp=[ids.index(x) for x in disliked]
    sim=cosine_similarity(mat[lp],mat);positive=sim.mean(axis=0)
    negative=cosine_similarity(mat[dp],mat).max(axis=0) if dp else np.zeros(len(ids))
    relevance=positive-dislike_weight*negative
    years=pd.to_numeric(movies.release_year,errors="coerce");ratings=pd.to_numeric(movies.rating,errors="coerce")
    genre_sets=[set(g.strip().casefold() for g in x.split("|") if g.strip()) for x in movies.genres]
    requested=set(g.casefold() for g in genres)
    eligible=[]
    for i,mid in enumerate(ids):
        if mid in liked or mid in disliked or relevance[i]<=0:continue
        if requested and not requested<=genre_sets[i]:continue
        if language and movies.iloc[i].language.casefold()!=language.casefold():continue
        if min_year is not None and (pd.isna(years.iloc[i]) or years.iloc[i]<min_year):continue
        if max_year is not None and (pd.isna(years.iloc[i]) or years.iloc[i]>max_year):continue
        if min_rating is not None and (pd.isna(ratings.iloc[i]) or ratings.iloc[i]<min_rating):continue
        eligible.append(i)
    picks=[];seen={movies.iloc[i].title.strip().casefold() for i in lp+dp};out=[]
    redundancy=np.zeros(len(ids))
    while eligible and len(picks)<top_k:
        mmr=(1-diversity)*relevance-diversity*redundancy
        j=max(eligible,key=lambda i:(mmr[i],relevance[i],-i));eligible.remove(j)
        title=movies.iloc[j].title.strip()
        if title.casefold() in seen:continue
        seed_pos=int(np.argmax(sim[:,j]));seed=lp[seed_pos]
        out.append({"movie_id":ids[j],"title":title,"genres":movies.iloc[j].genres,"language":movies.iloc[j].language,
                    "profile_score":float(relevance[j]),"diversity_adjusted_score":float(mmr[j]),
                    "most_similar_liked_id":ids[seed],"shared_genres":sorted(genre_sets[j]&genre_sets[seed])})
        picks.append(j);seen.add(title.casefold())
        redundancy=np.maximum(redundancy,cosine_similarity(mat[j],mat)[0])
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--liked",nargs="+",required=True);p.add_argument("--disliked",nargs="*",default=[])
    p.add_argument("--genre",action="append",default=[]);p.add_argument("--language");p.add_argument("--min-year",type=int);p.add_argument("--max-year",type=int);p.add_argument("--min-rating",type=float)
    p.add_argument("--top-k",type=int,default=10);p.add_argument("--diversity",type=float,default=.35)
    a=p.parse_args();out=recommend_profile(load_movies(),a.liked,a.disliked,a.top_k,a.genre,a.language,a.min_year,a.max_year,a.min_rating,a.diversity)
    print(json.dumps({"recommendations":out,"note":"Content preference scores are not calibrated user ratings."},indent=2))
