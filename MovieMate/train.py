"""Select plot encoder on validation proxy, test once, then fit full catalogue."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from config import DATA_FILE,MODEL_FILE,Config
from data_loader import load_movies
from model import fit
from evaluation import split_catalogue,choose_word_weight,evaluate
from artifacts import save_model

def train(data=DATA_FILE,artifact=MODEL_FILE,config=Config()):
    movies=load_movies(data)
    training,validation,test=split_catalogue(movies,config)
    benchmark=fit(training,config=config)
    chosen,comparison=choose_word_weight(benchmark,validation)
    benchmark.word_weight=chosen
    metadata={"config":asdict(config),"catalogue_rows":len(movies),"word_weight":chosen,
              "partitions":{"train":len(training),"validation":len(validation),"test":len(test)},
              "validation_comparison":comparison,"test_proxy":evaluate(benchmark,test),
              "evaluation_description":"Plot-only retrieval against training catalogue, genre Jaccard proxy; no user feedback.",
              "production_index":"Refitted on full catalogue with selected word/character mixture."}
    production=fit(movies,chosen,config)
    save_model(production,metadata,artifact,data)
    print(json.dumps(metadata,indent=2))
    return production,metadata

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA_FILE)
    parser.add_argument("--artifact",type=Path,default=MODEL_FILE)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    train(args.data,args.artifact,Config(seed=args.seed))
