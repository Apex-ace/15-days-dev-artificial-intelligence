"""Train, evaluate or predict house prices using one saved model."""
import argparse
import json
from pathlib import Path
import pandas as pd
from src.config import DATA,MANIFEST,MODEL,FEATURES,Config
from src.train import train
from src.predict import predict,predict_batch
from src.artifacts import load_model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command")
    t=sub.add_parser("train")
    t.add_argument("--data",type=Path,default=DATA)
    t.add_argument("--manifest",type=Path)
    t.add_argument("--new-split",action="store_true")
    t.add_argument("--artifact",type=Path,default=MODEL)
    t.add_argument("--seed",type=int,default=42)
    t.add_argument("--coverage",type=float,default=.9)
    s=sub.add_parser("predict")
    s.add_argument("--values",nargs=12)
    s.add_argument("--input",type=Path)
    s.add_argument("--output",type=Path)
    s.add_argument("--artifact",type=Path,default=MODEL)
    s.add_argument("--data",type=Path,default=DATA)
    e=sub.add_parser("evaluate")
    e.add_argument("--artifact",type=Path,default=MODEL)
    e.add_argument("--data",type=Path,default=DATA)
    args=p.parse_args()
    try:
        if args.command=="train":
            manifest=None if args.new_split else (args.manifest or (MANIFEST if args.data.resolve()==DATA.resolve() else None))
            train(args.data,args.artifact,Config(seed=args.seed,coverage=args.coverage),manifest)
            return
        model,metadata=load_model(getattr(args,"artifact",MODEL),getattr(args,"data",DATA))
        if args.command=="evaluate":
            print(json.dumps({k:v for k,v in metadata.items() if k!="partitions"},indent=2))
            return
        if args.command=="predict" and args.input:
            if args.values or not args.output:
                p.error("CSV inference needs --input and --output without --values.")
            result=predict_batch(model,pd.read_csv(args.input))
            args.output.parent.mkdir(parents=True,exist_ok=True)
            result.to_csv(args.output,index=False)
            print(f"Predictions saved to {args.output}")
            return
        if args.command=="predict" and args.output:
            p.error("--output requires --input.")
        values=getattr(args,"values",None)
        if values is None:
            print("PricePredict — estimates in dataset source units")
            values=[input(f"{f}: ") for f in FEATURES]
        print(predict(model,values).to_json(indent=2))
        print("Educational estimate only, not a property valuation. Currency and area units are unspecified.")
    except (OSError,ValueError,EOFError,KeyboardInterrupt) as exc:
        p.exit(1,f"Cannot continue: {exc or 'input cancelled'}\n")

if __name__=="__main__":
    main()
