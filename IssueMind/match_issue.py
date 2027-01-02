"""Apply a calibrated TF-IDF threshold to the exact candidate corpus used at calibration."""
import argparse,json,hashlib
from pathlib import Path
from src.data_loader import load,DATA
from src.similarity import search

def match(query,artifact,top_k=5):
    info=json.loads(Path(artifact).read_text())
    for file,signature in info["dataset_sha256"].items():
        if hashlib.sha256((DATA/file).read_bytes()).hexdigest()!=signature:
            raise ValueError("Dataset changed; recalibrate threshold.")
    frame,_=load()
    pool=frame.loc[info["candidate_ids"]]
    return search(pool,query,threshold=min(1.0,info["threshold"]),method=info["method"],top_k=top_k) if info["threshold"]<=1 else pool.iloc[:0].assign(score=[])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("query");p.add_argument("--calibration",required=True);p.add_argument("--top-k",type=int,default=5)
    a=p.parse_args();r=match(a.query,a.calibration,a.top_k);print(r[["title","score"]].to_string() if len(r) else "No match above the calibrated threshold.")
