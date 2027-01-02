"""Choose regression by grouped training CV; calibrate on prior validation split."""
from dataclasses import dataclass,asdict
import json
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_validate
from sklearn.metrics import mean_absolute_error
from .config import DATA,MANIFEST,MODEL,Config,NUMERIC
from .load_data import load_data,select_data
from .preprocessing import pipeline,split,feature_groups,grouped_cv
from .evaluation import positive_prediction,regression_metrics,calibrate,evaluate
from .artifacts import save_model

@dataclass
class PriceModel:
    estimator:object
    name:str
    config:Config
    interval_radius:float
    band_cutoffs:tuple
    ranges:dict

def candidates(config):
    def log(reg):
        return TransformedTargetRegressor(regressor=reg,func=np.log1p,inverse_func=np.expm1)
    return {
        "Median baseline":pipeline(DummyRegressor(strategy="median"),numeric_only=True),
        "Linear baseline (five numeric)":pipeline(LinearRegression(),True,numeric_only=True),
        "Linear regression (all fields)":pipeline(LinearRegression(),True),
        "Ridge (all fields)":pipeline(Ridge(alpha=5),True),
        "Log-price Ridge":pipeline(log(Ridge(alpha=5)),True),
        "Log-price Ridge + interactions":pipeline(log(Ridge(alpha=5)),True,True),
        "Random forest":pipeline(RandomForestRegressor(n_estimators=250,min_samples_leaf=4,random_state=config.seed,n_jobs=2)),
        "Extra trees":pipeline(ExtraTreesRegressor(n_estimators=250,min_samples_leaf=4,random_state=config.seed,n_jobs=2)),
        "Gradient boosting":pipeline(GradientBoostingRegressor(n_estimators=150,max_depth=2,loss="huber",learning_rate=.05,random_state=config.seed)),
        "Histogram gradient boosting":pipeline(HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=12,min_samples_leaf=10,l2_regularization=1,random_state=config.seed,early_stopping=False)),
    }

def neg_mae(model,x,y):
    return -mean_absolute_error(y,positive_prediction(model,x))

def train(data=DATA,artifact=MODEL,config=Config(),manifest=MANIFEST):
    df=load_data(data)
    parts=split(df,config,manifest)
    x,y=select_data(parts["train"])
    groups=feature_groups(x)
    cv=grouped_cv(config,groups)
    candidates_dict=candidates(config)
    comparison=[]
    for name,est in candidates_dict.items():
        result=cross_validate(est,x,y,cv=cv,groups=groups,scoring=neg_mae,n_jobs=1,error_score="raise")
        comparison.append({"model":name,"cv_mae":float(-result["test_score"].mean()),"cv_mae_std":float(result["test_score"].std())})
    # Do not select the five-feature or median benchmarks for production: the requested
    # model accepts all property fields and needs to learn their effects.
    full_models=[r for r in comparison if r["model"] not in ("Median baseline","Linear baseline (five numeric)")]
    best=min(full_models,key=lambda r:r["cv_mae"])
    estimator=candidates_dict[best["model"]].fit(x,y)
    cal,cy=select_data(parts["calibration"])
    radius,group_count=calibrate(cy,positive_prediction(estimator,cal),feature_groups(cal),config.coverage)
    cutoffs=tuple(float(v) for v in np.quantile(y,[1/3,2/3]))
    ranges={f:{"min":float(x[f].min()),"max":float(x[f].max())} for f in NUMERIC}
    model=PriceModel(estimator,best["model"],config,radius,cutoffs,ranges)
    test,ty=select_data(parts["test"])
    metadata={"config":asdict(config),"model":model.name,"dataset_rows":len(df),
        "split_source":"supplied manifest" if manifest is not None else "grouped random split",
        "partitions":{k:{"rows":len(f),"indices":f.index.tolist()} for k,f in parts.items()},
        "comparison":comparison,"interval_radius":radius,"calibration_groups":group_count,
        "band_cutoffs":list(cutoffs),"test":evaluate(ty,positive_prediction(estimator,test),radius,cutoffs)}
    save_model(model,metadata,artifact,data)
    print(json.dumps({k:v for k,v in metadata.items() if k!="partitions"},indent=2))
    return model,metadata
