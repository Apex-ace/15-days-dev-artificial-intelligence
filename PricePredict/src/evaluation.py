"""Regression, derived price bands, and group-calibrated interval diagnostics."""
import numpy as np
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score,median_absolute_error,accuracy_score,f1_score,confusion_matrix

BANDS=["low","middle","high"]
def positive_prediction(estimator,x):
    with np.errstate(over="ignore", invalid="ignore"):
        result=estimator.predict(x)
    if not np.isfinite(result).all():
        raise ValueError("Model prediction overflowed; verify measurements and units.")
    return np.maximum(0,result)

def bands(values,cutoffs):
    return np.select([np.asarray(values)<=cutoffs[0],np.asarray(values)<=cutoffs[1]],["low","middle"],default="high")

def regression_metrics(y,p):
    return {"mae":float(mean_absolute_error(y,p)),"rmse":float(root_mean_squared_error(y,p)),
            "median_absolute_error":float(median_absolute_error(y,p)),
            "r2":float(r2_score(y,p)),
            "mape_percent":float(np.mean(np.abs((np.asarray(y)-p)/np.asarray(y)))*100)}

def calibrate(y,p,groups,coverage):
    # A group's largest error protects identical-input groups from being split across folds.
    import pandas as pd
    residuals=pd.DataFrame({"group":groups,"error":np.abs(np.asarray(y)-p)}).groupby("group").error.max().to_numpy()
    rank=int(np.ceil((len(residuals)+1)*coverage))
    if rank>len(residuals):
        raise ValueError("Not enough calibration groups for requested coverage.")
    return float(np.sort(residuals)[rank-1]),len(residuals)

def evaluate(y,p,radius,cutoffs):
    y=np.asarray(y)
    lower=np.maximum(0,p-radius)
    upper=p+radius
    actual,pred=bands(y,cutoffs),bands(p,cutoffs)
    return {**regression_metrics(y,p),"interval_coverage":float(np.mean((y>=lower)&(y<=upper))),
            "mean_interval_width":float(np.mean(upper-lower)),
            "price_band_accuracy":float(accuracy_score(actual,pred)),
            "price_band_macro_f1":float(f1_score(actual,pred,labels=BANDS,average="macro",zero_division=0)),
            "band_confusion_matrix":confusion_matrix(actual,pred,labels=BANDS).tolist()}
