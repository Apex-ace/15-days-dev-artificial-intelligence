"""Fit the FAQ retrieval model, tune on validation and evaluate once on test."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from config import DATA_FILE, EVAL_FILE, MODEL_FILE, Config
from data_loader import load_knowledge_base, load_evaluation
from model import fit
from evaluation import tune, evaluate
from artifacts import save_model

def train(data=DATA_FILE, evaluation=EVAL_FILE, artifact=MODEL_FILE, config=Config()):
    entries = load_knowledge_base(data)
    queries = load_evaluation(evaluation,entries)
    model = fit(entries,config)
    tune(model,queries["validation"])
    val,_ = evaluate(model,queries["validation"])
    test, details = evaluate(model,queries["test"])
    metadata = {"entries":len(entries),"config":asdict(config),
                "parameters":{"word_weight":model.word_weight,"min_score":model.min_score,"min_margin":model.min_margin},
                "validation":val,"test":test,"test_predictions":details}
    save_model(model,metadata,artifact,data)
    print(json.dumps({k:v for k,v in metadata.items() if k!="test_predictions"},indent=2))
    return model,metadata

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA_FILE)
    p.add_argument("--evaluation",type=Path,default=EVAL_FILE)
    p.add_argument("--artifact",type=Path,default=MODEL_FILE)
    args=p.parse_args()
    train(args.data,args.evaluation,args.artifact)
