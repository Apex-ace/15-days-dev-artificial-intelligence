"""Predict a tightly cropped image, batch folder or run benchmark evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.config import MODEL,FILE
from src.artifacts import restore
from src.preprocessing import read,resize
from src.prediction import predict_batch,scores
from src.data_loader import load
from src.evaluation import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command")
    one=sub.add_parser("predict")
    one.add_argument("--image",type=Path,required=True)
    one.add_argument("--top-k",type=int,default=3)
    batch=sub.add_parser("batch")
    batch.add_argument("--folder",type=Path,required=True)
    batch.add_argument("--output",type=Path,required=True)
    batch.add_argument("--top-k",type=int,default=3)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--data",type=Path,default=FILE)
    sub.add_parser("metrics")
    for cmd in (one,batch,ev):
        cmd.add_argument("--artifact",type=Path,default=MODEL)
    args=p.parse_args()
    try:
        model,meta=restore(getattr(args,"artifact",MODEL))
        if args.command in (None,"metrics"):
            print(json.dumps(meta,indent=2))
        elif args.command=="predict":
            out=predict_batch(model,resize(read(args.image)),args.top_k)[0]
            print(json.dumps(out,indent=2))
        elif args.command=="batch":
            paths=sorted(f for f in args.folder.iterdir() if f.is_file() and f.suffix.lower() in (".png",".jpeg",".jpg",".ppm",".bmp"))
            if not paths:
                raise ValueError("No supported images found.")
            result=[]
            for path in paths:
                try:
                    item=predict_batch(model,resize(read(path)),args.top_k)[0]
                    result.append({"file":path.name,**item})
                except (ValueError,OSError) as error:
                    result.append({"file":path.name,"error":str(error)})
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
            print(f"Saved {len(result)} results to {args.output}")
        else:
            x,y,s,*_=load(args.data)
            print(json.dumps(evaluate(y[s==2],scores(model,x[s==2]),x[s==2],model.config),indent=2))
    except (OSError,ValueError) as exc:
        p.exit(1,f"{exc}\n")

if __name__=="__main__":
    main()
