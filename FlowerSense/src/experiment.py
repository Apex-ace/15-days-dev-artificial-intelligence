"""Select models with training-only grouped CV and score the untouched holdout once."""
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from .load_data import load_data, select_data, DATA
from .artifact import save_artifact
from .splitting import holdout, folds, groups_for

CLASSIFICATION=True

def candidates(seed):
    return {"dummy":DummyClassifier(strategy="prior"),"knn_unscaled":KNeighborsClassifier(n_neighbors=5),
        "knn_scaled_3":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=3)),
        "knn_scaled_5":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5)),
        "logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed)),
        "forest":RandomForestClassifier(n_estimators=80,min_samples_leaf=2,random_state=seed,n_jobs=1)}

def run_experiment(seed=42,test_size=0.2):
    X,y=select_data(load_data())
    a,b,c,d=holdout(X,y,test_size,seed,CLASSIFICATION)
    cv=folds(a,c,CLASSIFICATION,seed)
    metric="f1_macro" if CLASSIFICATION else "neg_mean_absolute_error"
    models=candidates(seed)
    cv_results={}
    for name,model in models.items():
        values=cross_val_score(model,a,c,cv=cv,scoring=metric,error_score="raise",n_jobs=1)
        cv_results[name]={"mean":float(values.mean()),"std":float(values.std())}
    winner=max(cv_results,key=lambda name:cv_results[name]["mean"])
    model=models[winner].fit(a,c)
    baseline=models["dummy"].fit(a,c)
    def evaluate(estimator):
        pred=estimator.predict(b)
        if CLASSIFICATION:
            classes=sorted(set(y))
            return {"accuracy":float(accuracy_score(d,pred)),"macro_f1":float(f1_score(d,pred,average="macro",zero_division=0)),
                    "balanced_accuracy":float(balanced_accuracy_score(d,pred)),
                    "labels":classes,"confusion_matrix":confusion_matrix(d,pred,labels=classes).tolist()}
        return {"mae":float(mean_absolute_error(d,pred)),"rmse":float(mean_squared_error(d,pred)**0.5),"r2":float(r2_score(d,pred))}
    metrics={"model":winner,"cv_scoring":metric,"cv_folds":len(cv),"cv_results":cv_results,
             "train_rows":len(a),"test_rows":len(b),"feature_group_overlap":int(len(set(groups_for(a))&set(groups_for(b)))),
             "features":list(X.columns),"seed":seed,"test_size":test_size,
             "holdout":evaluate(model),"dummy_holdout":evaluate(baseline)}
    return model,metrics

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--test-size",type=float,default=0.2)
    p.add_argument("--output",default=None,help="Optional trained model artifact directory")
    args=p.parse_args()
    model,report=run_experiment(args.seed,args.test_size)
    if args.output: save_artifact(model,report,args.output,DATA,report["features"])
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__": main()
