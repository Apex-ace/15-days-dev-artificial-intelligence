"""Compare original CNN and transfer heads on validation, then evaluate test."""
from dataclasses import asdict
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,accuracy_score
from src.config import Config,FILE,WEIGHTS,MODEL,LEGACY,NAMES
from src.data_loader import load,fingerprint
from src.cnn_model import load_weights
from src.features import extract
from src.prediction import SignModel,score_features
from src.evaluation import evaluate
from src.artifacts import save

def train(data=FILE,weights_path=WEIGHTS,artifact=MODEL,config=Config()):
    x,y,s,g,i=load(data)
    w=load_weights(weights_path)
    print("Extracting original CNN and shape features...",flush=True)
    emb,prior,shape=extract(x,w,config.batch)
    tr,va,te=(s==k for k in range(3))
    configs={"Frozen original CNN":(None,False)}
    for name,use_shape in [("CNN embedding + balanced logistic head",False),("CNN embedding + HOG/RGB balanced logistic head",True)]:
        features=np.concatenate([emb,shape],axis=1) if use_shape else emb
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=.7,class_weight="balanced",max_iter=500,random_state=config.seed))
        estimator.fit(features[tr],y[tr])
        configs[name]=(estimator,use_shape)
        print("Fitted",name,flush=True)
    rows=[];models={}
    for name,(estimator,use_shape) in configs.items():
        mixtures=[0.] if estimator is None else [.25,.5,.75,1.]
        for mix in mixtures:
            model=SignModel(w,estimator,name,mix,use_shape,config)
            p=score_features(model,emb[va],prior[va],shape[va])
            row={"model":name,"learned_head_weight":mix,"validation_macro_f1":float(f1_score(y[va],p.argmax(1),average="macro")),"validation_accuracy":float(accuracy_score(y[va],p.argmax(1)))}
            rows.append(row);models[(name,mix)]=model
    best=max(rows,key=lambda r:(r["validation_macro_f1"],r["validation_accuracy"]))
    model=models[(best["model"],best["learned_head_weight"])]
    p=score_features(model,emb[te],prior[te],shape[te])
    meta={"config":asdict(config),"model":model.name,"head_weight":model.mixture,
          "cache_sha256":fingerprint(data),"weights_sha256":fingerprint(weights_path),
          "partitions":{str(k):{"frames":int((s==k).sum()),"groups":len(set(g[s==k]))} for k in range(3)},
          "comparison":rows,"test":evaluate(y[te],p,x[te],config),
          "original_cnn_test":evaluate(y[te],prior[te],x[te],config)}
    save(model,meta,artifact)
    print(json.dumps({k:v for k,v in meta.items() if k not in ("test","original_cnn_test")},indent=2))
    print("Test:",json.dumps({k:v for k,v in meta["test"].items() if k not in ("confusion_matrix","per_class")},indent=2))
    return model,meta

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=FILE)
    p.add_argument("--weights",type=Path,default=WEIGHTS)
    p.add_argument("--artifact",type=Path,default=MODEL)
    args=p.parse_args()
    train(args.data,args.weights,args.artifact)
