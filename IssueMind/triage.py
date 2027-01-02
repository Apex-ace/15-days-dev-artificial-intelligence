"""Batch duplicate-review triage using the unchanged calibrated reference corpus."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from src.data_loader import load,DATA
from src.embeddings import index
from src.preprocessing import clean,texts

def triage(items,artifact,top_k=3,batch_threshold=.85):
    if not isinstance(items,list) or not items or top_k<1 or not 0<=batch_threshold<=1:raise ValueError("Invalid triage input")
    ids=[str(r["id"]) for r in items]
    if len(set(ids))!=len(ids) or any(not i.strip() for i in ids):raise ValueError("New issue IDs must be unique")
    queries=[clean(r.get("title",""),r.get("description","")) for r in items]
    if any(not s for s in queries):raise ValueError("Every issue needs text")
    meta=json.loads(Path(artifact).read_text())
    for file,signature in meta["dataset_sha256"].items():
        if hashlib.sha256((DATA/file).read_bytes()).hexdigest()!=signature:raise ValueError("Candidate corpus changed; recalibrate")
    frame,_=load();pool=frame.loc[meta["candidate_ids"]]
    vectors,transform=index(tuple(texts(pool)),meta["method"])
    embedded=transform(queries);historic=cosine_similarity(embedded,vectors).clip(-1,1)
    # Direct new/new pairs only; no transitive auto-merging.
    # Fit a separate lexical space on incoming issues so novel vocabulary does not disappear.
    # This space is only for batch review, never for calibrated historical comparisons.
    lexical=TfidfVectorizer(analyzer="char",ngram_range=(1,4),sublinear_tf=True).fit_transform(queries)
    pairwise=cosine_similarity(lexical).clip(-1,1)
    review=[];links=[]
    for i,r in enumerate(items):
        found=[]
        for j in np.argsort(-historic[i],kind="stable")[:top_k]:
            if historic[i,j]<meta["threshold"]:continue
            found.append({"historical_id":int(pool.index[j]),"title":str(pool.iloc[j].title),"similarity":float(historic[i,j])})
        review.append({"new_id":ids[i],"status":"duplicate_review" if found else "unmatched_review","historical_candidates":found})
        for j in range(i+1,len(items)):
            similarity=1.0 if queries[i]==queries[j] else float(pairwise[i,j])
            if similarity>=batch_threshold:
                links.append({"new_id_a":ids[i],"new_id_b":ids[j],"similarity":similarity,"status":"review_pair"})
    return {"historical_threshold":meta["threshold"],"batch_threshold":batch_threshold,"queue":review,"batch_pairs":links,
            "note":"Historical threshold was calibrated; batch character similarity threshold is a heuristic. No issues are merged automatically."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--calibration",required=True);p.add_argument("--output",type=Path,default=Path("triage.json"))
    p.add_argument("--top-k",type=int,default=3);p.add_argument("--batch-threshold",type=float,default=.85)
    a=p.parse_args();items=json.loads(a.input.read_text());result=triage(items,a.calibration,a.top_k,a.batch_threshold)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({"queued":len(result["queue"]),"batch_pairs":len(result["batch_pairs"]),"output":str(a.output)},indent=2))
