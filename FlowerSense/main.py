"""Train and use FlowerSense from a terminal."""
import argparse
import json
from pathlib import Path
import pandas as pd
from src.config import DATA, MODEL, FEATURES, PROMPTS, Config
from src.train import train
from src.artifacts import load_model
from src.predict import predict,predict_batch

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command")
    t=sub.add_parser("train")
    t.add_argument("--data",type=Path,default=DATA)
    t.add_argument("--artifact",type=Path,default=MODEL)
    t.add_argument("--seed",type=int,default=42)
    t.add_argument("--folds",type=int,default=5)
    t.add_argument("--test-size",type=float,default=.2)
    t.add_argument("--low-score",type=float,default=.65)
    p=sub.add_parser("predict")
    p.add_argument("--values",nargs=4,type=float,metavar="VALUE")
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--artifact",type=Path,default=MODEL)
    p.add_argument("--data",type=Path,default=DATA)
    args=parser.parse_args()
    if args.command=="train":
        train(args.data,args.artifact,Config(args.seed,args.test_size,args.folds,args.low_score))
        return
    try:
        model,_=load_model(getattr(args,"artifact",MODEL),getattr(args,"data",DATA))
        if args.command=="predict" and args.input:
            if args.values or not args.output:
                parser.error("CSV prediction requires --input and --output, without --values.")
            result=predict_batch(model,pd.read_csv(args.input))
            args.output.parent.mkdir(parents=True,exist_ok=True)
            result.to_csv(args.output,index=False)
            print(f"Predictions saved to {args.output}")
            return
        if args.command=="predict" and args.output:
            parser.error("--output requires --input.")
        values=getattr(args,"values",None)
        if values is None:
            print("FlowerSense — Iris species classification")
            values=[float(input(prompt+": ")) for prompt in PROMPTS]
        row=predict(model,values)
        print(row.to_json(indent=2))
        print("Scores are model estimates among three known Iris species, not proof of species identity. Unknown species can still receive known labels.")
    except (OSError,ValueError,EOFError,KeyboardInterrupt) as e:
        parser.exit(1,f"Cannot continue: {e or 'input cancelled'}\n")

if __name__=="__main__":
    main()
