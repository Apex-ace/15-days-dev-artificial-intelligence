"""Select a classifier by stratified 5-fold training CV, then refit and test."""
from dataclasses import dataclass, asdict
import json
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_validate
from sklearn.metrics import f1_score, accuracy_score
from .config import Config, DATA, MODEL, FEATURES
from .load_data import load_data, select_data
from .preprocessing import split_data, validation_cv, pipeline
from .evaluation import evaluate
from .artifacts import save_model

@dataclass
class FlowerModel:
    estimator: object
    name: str
    config: Config
    ranges: dict

def candidates(config):
    return {
        "KNN baseline (raw)":pipeline(KNeighborsClassifier(n_neighbors=5)),
        "KNN scaled":pipeline(KNeighborsClassifier(n_neighbors=5,weights="distance"),True),
        "Random forest":pipeline(RandomForestClassifier(n_estimators=180,random_state=config.seed,n_jobs=2)),
        "RBF support vector classifier":pipeline(SVC(C=3,gamma="scale",probability=True,random_state=config.seed),True),
        "Logistic regression":pipeline(LogisticRegression(C=3,max_iter=1000,random_state=config.seed),True),
        "Linear discriminant analysis":pipeline(LinearDiscriminantAnalysis(),True),
        "SVC with shape features":pipeline(SVC(C=3,gamma="scale",probability=True,random_state=config.seed),True,True),
        "Logistic regression with shape features":pipeline(LogisticRegression(C=3,max_iter=1000,random_state=config.seed),True,True),
    }

def ranked_macro_f1(model, x, y):
    return f1_score(y,model.classes_[np.argmax(model.predict_proba(x),axis=1)],average="macro")

def ranked_accuracy(model, x, y):
    return accuracy_score(y,model.classes_[np.argmax(model.predict_proba(x),axis=1)])

def train(data=DATA, artifact=MODEL, config=Config()):
    df = load_data(data)
    X,y = select_data(df)
    X_train,X_test,y_train,y_test = split_data(X,y,config)
    cv = validation_cv(y_train,config)
    models = candidates(config)
    comparison = []
    for name, model in models.items():
        result = cross_validate(model,X_train,y_train,cv=cv,scoring={"macro_f1":ranked_macro_f1,"accuracy":ranked_accuracy},n_jobs=1,error_score="raise")
        comparison.append({"name":name,"cv_macro_f1":float(np.mean(result["test_macro_f1"])),
                           "cv_macro_f1_std":float(np.std(result["test_macro_f1"])),
                           "cv_accuracy":float(np.mean(result["test_accuracy"]))})
    best = max(comparison,key=lambda r:(r["cv_macro_f1"],r["cv_accuracy"]))
    estimator = models[best["name"]].fit(X_train,y_train)
    ranges = {f:{"min":float(X_train[f].min()),"max":float(X_train[f].max())} for f in FEATURES}
    bundle = FlowerModel(estimator,best["name"],config,ranges)
    metrics = evaluate(estimator,X_test,y_test)
    metadata = {"source_rows":len(pd.read_csv(data)), "dataset_rows":len(df), "duplicate_rows_removed":len(pd.read_csv(data))-len(df),"train_rows":len(X_train),"test_rows":len(X_test),
                "test_indices":X_test.index.tolist(),"config":asdict(config),"model":bundle.name,
                "comparison":comparison,"test":metrics}
    save_model(bundle,metadata,artifact,data)
    print(json.dumps({"model":bundle.name,"comparison":comparison,
                      "test":{k:v for k,v in metrics.items() if isinstance(v,float)}},indent=2))
    return bundle,metadata
