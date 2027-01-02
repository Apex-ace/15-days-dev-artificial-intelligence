"""Train or use IssueMind from the terminal."""
import argparse
import json
from pathlib import Path
from src.config import DATA,MODEL,Config
from src.train import train
from src.artifacts import load_model
from src.data_loader import load
from src.similarity import search

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command")
    t=sub.add_parser("train")
    t.add_argument("--data",type=Path,default=DATA)
    t.add_argument("--artifact",type=Path,default=MODEL)
    t.add_argument("--seed",type=int,default=42)
    s=sub.add_parser("search")
    s.add_argument("--title",default="")
    s.add_argument("--description",default="")
    s.add_argument("--repository",required=True)
    s.add_argument("--exclude",type=int)
    s.add_argument("--top-k",type=int,default=5)
    s.add_argument("--include-below",action="store_true")
    s.add_argument("--data",type=Path,default=DATA)
    s.add_argument("--artifact",type=Path,default=MODEL)
    e=sub.add_parser("evaluate")
    e.add_argument("--artifact",type=Path,default=MODEL)
    e.add_argument("--data",type=Path,default=DATA)
    args=p.parse_args()
    try:
        if args.command=="train" or args.command is None:
            train(getattr(args,"data",DATA),getattr(args,"artifact",MODEL),Config(seed=getattr(args,"seed",42)))
        else:
            model,metadata=load_model(args.artifact,args.data)
            if args.command=="evaluate":
                print(json.dumps(metadata,indent=2))
            else:
                frame,_=load(args.data)
                result=search(model,frame,args.title,args.description,args.repository,args.exclude,args.top_k,args.include_below)
                print(result.reset_index().to_json(orient="records",indent=2))
    except (OSError,ValueError) as exc:
        p.exit(1,f"{exc}\n")

if __name__=="__main__":
    main()
