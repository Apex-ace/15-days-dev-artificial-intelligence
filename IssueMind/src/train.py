"""Train on disjoint repositories and tune exclusively on validation."""
from dataclasses import asdict
import json
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from .config import Config,DATA,MODEL
from .data_loader import load,split,full_pairs
from .embeddings import fit_encoder,pair_features
from .similarity import DuplicateModel
from .evaluation import choose_threshold,evaluate,evaluate_scores,ranking_metrics
from .artifacts import save_model

def train(data=DATA,artifact=MODEL,config=Config()):
    issues,pairs=load(data)
    partitions=split(issues,pairs,config)
    training,training_labeled=partitions["train"]
    validation,validation_labeled=partitions["validation"]
    test,test_labeled=partitions["test"]
    training_full=full_pairs(training,training_labeled)
    validation_full=full_pairs(validation,validation_labeled)
    test_full=full_pairs(test,test_labeled)
    encoder=fit_encoder(training)
    X=pair_features(encoder,training.loc[training_full.issue_a],training.loc[training_full.issue_b])
    V=pair_features(encoder,validation.loc[validation_full.issue_a],validation.loc[validation_full.issue_b])
    y=training_full.is_duplicate
    vy=validation_full.is_duplicate
    options={
      "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1500,random_state=config.seed)),
      "Random forest":RandomForestClassifier(n_estimators=220,min_samples_leaf=3,class_weight="balanced_subsample",random_state=config.seed,n_jobs=2),
      "Histogram gradient boosting":HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=10,l2_regularization=1,class_weight="balanced",random_state=config.seed,early_stopping=False),
    }
    comparison=[];models={}
    for name,m in options.items():
        m.fit(X,y)
        scores=m.predict_proba(V)[:,1]
        threshold=choose_threshold(vy,scores,config.beta)
        metrics=evaluate_scores(validation_full,scores,threshold,config.beta)
        comparison.append({"model":name,"threshold":threshold,"average_precision":metrics["average_precision"],"f_beta":metrics["f_beta"],**ranking_metrics(validation_full,scores,config.top_k)})
        models[name]=m
    best=max(comparison,key=lambda r:(r["average_precision"],r["f_beta"]))
    model=DuplicateModel(encoder,models[best["model"]],best["model"],best["threshold"],config)
    metadata={"config":asdict(config),"model":model.name,"threshold":model.threshold,"comparison":comparison,
              "partitions":{k:{"repositories":sorted(f.repository.unique()),"issues":len(f),"labeled_pairs":len(p),"full_pairs":len(full_pairs(f,p))} for k,(f,p) in partitions.items()},
              "validation":evaluate(model,validation,validation_labeled,validation_full),
              "test":evaluate(model,test,test_labeled,test_full)}
    save_model(model,metadata,artifact,data)
    print(json.dumps(metadata,indent=2))
    return model,metadata
