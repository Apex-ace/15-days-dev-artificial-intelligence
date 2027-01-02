"""Optional 12-feature regression: all supplied property fields, no new source data."""
import argparse,json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from .load_data import load_data,FEATURES,TARGET,DATA
from .artifact import save_artifact
from .splitting import holdout,folds
CATEGORICAL=["mainroad","guestroom","basement","hotwaterheating","airconditioning","prefarea","furnishingstatus"]
ALL_FEATURES=FEATURES+CATEGORICAL

def run(seed=42,test_size=.2):
    frame=load_data()
    if set(ALL_FEATURES)-set(frame): raise ValueError("Missing full-feature columns")
    X=frame[ALL_FEATURES].copy()
    for col in CATEGORICAL:
        X[col]=X[col].astype("string").str.strip().str.lower()
        allowed={"furnished","semi-furnished","unfurnished"} if col=="furnishingstatus" else {"yes","no"}
        if X[col].isna().any() or not set(X[col]).issubset(allowed):
            raise ValueError(f"Invalid category in {col}")
        X[col]=X[col].astype(str)
    a,b,c,d=holdout(X,frame[TARGET],test_size,seed,False)
    cv=folds(a,c,False,seed)
    def preprocessor():
        return ColumnTransformer([("numeric",StandardScaler(),FEATURES),
            ("category",OneHotEncoder(handle_unknown="error",sparse_output=False),CATEGORICAL)])
    models={"dummy":make_pipeline(preprocessor(),DummyRegressor(strategy="median")),
            "ridge":make_pipeline(preprocessor(),Ridge(alpha=5)),
            "forest":make_pipeline(preprocessor(),RandomForestRegressor(n_estimators=120,min_samples_leaf=4,random_state=seed,n_jobs=1))}
    results={k:float(-cross_val_score(m,a,c,cv=cv,scoring="neg_mean_absolute_error",error_score="raise").mean()) for k,m in models.items()}
    name=min(results,key=results.get); model=models[name].fit(a,c)
    pred=model.predict(b)
    return model,{"model":name,"cv_mae":results,"features":ALL_FEATURES,"train_rows":len(a),"test_rows":len(b),"seed":seed,
        "holdout":{"mae":float(mean_absolute_error(d,pred)),"rmse":float(mean_squared_error(d,pred)**.5),"r2":float(r2_score(d,pred))}}

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int,default=42);parser.add_argument("--test-size",type=float,default=.2)
    parser.add_argument("--output",default=None)
    a=parser.parse_args();model,report=run(a.seed,a.test_size)
    if a.output: save_artifact(model,report,a.output,DATA,ALL_FEATURES)
    print(json.dumps(report,indent=2,allow_nan=False))
