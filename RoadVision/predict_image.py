"""Use an existing local classifier; low softmax scores may be rejected."""
import argparse,json
from src.preprocessing import read,resize
from src.prediction import restore,top_predictions

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("--min-confidence",type=float,default=.7);a=p.parse_args()
    if not 0<=a.min_confidence<=1: p.error("confidence must be between 0 and 1")
    top=top_predictions(restore(),resize(read(a.image)),top_k=3)
    print(json.dumps({"status":"candidate" if top[0][1]>=a.min_confidence else "abstain","top_predictions":top,
        "note":"Uncalibrated closed-set softmax; not for driving or safety decisions."},indent=2))
