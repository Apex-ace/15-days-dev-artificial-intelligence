"""Predict with a trusted locally trained artifact and an exact input schema."""
import argparse,json
from pathlib import Path
from .artifact import load_artifact,sample_frame

def infer(folder,values):
    model,meta=load_artifact(folder)
    frame=sample_frame(values,meta["features"],categorical=["mainroad","guestroom","basement","hotwaterheating","airconditioning","prefarea","furnishingstatus"])
    x=frame.iloc[0]
    if x.area<=0 or any(x[k]<0 or x[k]%1 for k in ("bedrooms","bathrooms","parking","stories")) or x.stories<1:
        raise ValueError("Area must be positive and room/floor counts must be valid integers")
    price=float(model.predict(frame)[0])
    return {"estimated_price_source_units":price,"note":"Model estimate, not a property valuation."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--input",required=True,type=Path,help="JSON object with the exact feature names")
    a=p.parse_args();print(json.dumps(infer(a.model,json.loads(a.input.read_text())),indent=2,allow_nan=False))
