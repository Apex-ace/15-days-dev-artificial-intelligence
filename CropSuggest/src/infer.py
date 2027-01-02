"""Predict with a trusted locally trained artifact and an exact input schema."""
import argparse,json
from pathlib import Path
from .artifact import load_artifact,sample_frame

def infer(folder,values):
    model,meta=load_artifact(folder)
    frame=sample_frame(values,meta["features"],categorical=[])
    x=frame.iloc[0]
    if min(x.N,x.P,x.K,x.rainfall)<0 or not 0<=x.humidity<=100 or not 0<=x.ph<=14:
        raise ValueError("Invalid soil or weather measurements")
    pred=model.predict(frame)[0]
    confidence=float(model.predict_proba(frame)[0][list(model.classes_).index(pred)])
    return {"suggested_crop":str(pred),"uncalibrated_probability":confidence,"note":"Educational prediction; local agronomy expertise is required."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--input",required=True,type=Path,help="JSON object with the exact feature names")
    a=p.parse_args();print(json.dumps(infer(a.model,json.loads(a.input.read_text())),indent=2,allow_nan=False))
