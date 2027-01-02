"""Inspect ranking quality, catalogue coverage and self-recommendation invariants."""
import argparse,json
from data_loader import load_movies
from recommender import create_feature_matrix,recommend_movies

def review(movies,top_k=5,genre_weight=2,metadata_weight=.35):
    matrix=create_feature_matrix(movies,genre_weight=genre_weight,metadata_weight=metadata_weight)
    seen=set(); counts=[]; similarities=[]
    for movie_id in movies.movie_id:
        rows=recommend_movies(movies,movie_id,matrix,top_k=top_k,include_scores=True)
        assert movie_id not in rows.movie_id.tolist()
        assert rows.similarity.is_monotonic_decreasing
        counts.append(len(rows));seen.update(rows.movie_id);similarities.extend(rows.similarity.tolist())
    return {"catalogue_movies":len(movies),"coverage":len(seen)/len(movies),"mean_recommendations":sum(counts)/len(counts),
            "mean_similarity":sum(similarities)/len(similarities) if similarities else 0,
            "note":"Catalogue diagnostics only: no interaction or relevance labels were supplied."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--movie-id");p.add_argument("--top-k",type=int,default=5);p.add_argument("--genre-weight",type=int,default=2);p.add_argument("--metadata-weight",type=float,default=.35)
    a=p.parse_args();m=load_movies()
    if a.movie_id:
        mat=create_feature_matrix(m,genre_weight=a.genre_weight,metadata_weight=a.metadata_weight)
        print(recommend_movies(m,a.movie_id,mat,top_k=a.top_k,include_scores=True)[["movie_id","title","similarity"]].to_string(index=False))
    else: print(json.dumps(review(m,a.top_k,a.genre_weight,a.metadata_weight),indent=2))
