"""Predict with a trusted locally trained artifact and an exact input schema."""
import argparse,json
from pathlib import Path
from .artifact import load_artifact,sample_frame

def infer(folder,values):
    model,meta=load_artifact(folder)
    frame=sample_frame(values,meta["features"],categorical=[])
    if (frame.to_numpy()<0).any() or min(frame.iloc[0,:2])<=0: raise ValueError("Use nonnegative sensors and positive Kelvin temperatures")
    from .prediction import score
    threshold=meta["report"]["threshold"]
    result=score(model,frame,threshold)
    return {"score":float(result.score.iloc[0]),"threshold":float(threshold),"alert":bool(result.flag.iloc[0]),"note":"Outlier alert, not a failure probability."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--input",required=True,type=Path,help="JSON object with the exact feature names")
    a=p.parse_args();print(json.dumps(infer(a.model,json.loads(a.input.read_text())),indent=2,allow_nan=False))
