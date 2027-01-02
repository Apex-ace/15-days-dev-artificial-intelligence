"""Genre-masked retrieval proxy; not user relevance or satisfaction evaluation."""
import numpy as np
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import jaccard

def split_catalogue(movies,config):
    order=np.random.default_rng(config.seed).permutation(len(movies))
    a=int(len(order)*config.train_fraction)
    b=a+int(len(order)*config.validation_fraction)
    if min(a,b-a,len(order)-b)<1:
        raise ValueError("Catalogue too small for evaluation.")
    return movies.iloc[order[:a]].copy(),movies.iloc[order[a:b]].copy(),movies.iloc[order[b:]].copy()

def relevance(index,queries):
    return np.array([[jaccard(a,b) for b in index.genre_set] for a in queries.genre_set])

def components(model,queries):
    return (cosine_similarity(model.word.transform(queries.plot_text),model.word_matrix),
            cosine_similarity(model.char.transform(queries.plot_text),model.char_matrix))

def metrics(scores,rel,k=5):
    k=min(k,scores.shape[1])
    order=np.argsort(-scores,axis=1,kind="stable")[:,:k]
    ranked=np.take_along_axis(rel,order,axis=1)
    # Graded Jaccard relevance, stable ranking for ties.
    discounts=1/np.log2(np.arange(k)+2)
    ideal=np.sort(rel,axis=1)[:,::-1][:,:k]
    dcg=(ranked*discounts).sum(axis=1)
    idcg=(ideal*discounts).sum(axis=1)
    ndcg=np.divide(dcg,idcg,out=np.zeros_like(dcg),where=idcg>0)
    return {"queries":len(scores),"ndcg_at_k":float(ndcg.mean()),
            "genre_precision_at_k":float((ranked>0).mean()),
            "genre_hit_rate_at_k":float((ranked>0).any(axis=1).mean()),
            "mean_genre_jaccard_at_k":float(ranked.mean())}

def choose_word_weight(model,validation):
    rel=relevance(model.movies,validation)
    w,c=components(model,validation)
    rows=[]
    for mix in model.config.word_weight_grid:
        rows.append({"word_weight":mix,**metrics(mix*w+(1-mix)*c,rel,model.config.top_k)})
    winner=max(rows,key=lambda r:(r["ndcg_at_k"],r["mean_genre_jaccard_at_k"]))
    return winner["word_weight"],rows

def evaluate(model,queries):
    rel=relevance(model.movies,queries)
    w,c=components(model,queries)
    random=np.random.default_rng(model.config.seed).random(w.shape)
    return {"selected_plot_encoder":metrics(model.word_weight*w+(1-model.word_weight)*c,rel,model.config.top_k),
            "word_only_baseline":metrics(w,rel,model.config.top_k),
            "random_baseline":metrics(random,rel,model.config.top_k)}
