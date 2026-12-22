"""Live inference from seasonal observations; no future measurements accepted."""
from pathlib import Path
import json, math
import numpy as np
import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
ROOT=Path(__file__).resolve().parent
META=json.loads((ROOT/"models/metrics.json").read_text())
MODELS={h:lgb.Booster(model_file=str(ROOT/f"models/model_h{h}.txt")) for h in (1,2,4)}
CLF=lgb.Booster(model_file=str(ROOT/"models/classifier.txt"))
class Observation(BaseModel):
    year:int=Field(ge=2000,le=2100)
    month:int
    depth_m:float=Field(allow_inf_nan=False)
class Request(BaseModel):
    latitude:float=Field(ge=-90,le=90)
    longitude:float=Field(ge=-180,le=180)
    well_depth_m:float|None=Field(default=None,ge=0,allow_inf_nan=False)
    observations:list[Observation]=Field(min_length=1,max_length=404)
def features(req):
    periods={}
    for o in req.observations:
        if o.month not in (1,5,8,11): raise ValueError("Use January, May, August or November.")
        k=(o.year-2000)*4+(1,5,8,11).index(o.month)
        if k in periods: raise ValueError("Duplicate seasonal observation.")
        periods[k]=np.float32(o.depth_m)
    t=max(periods); d=periods[t]; past=sorted(k for k in periods if k<t)
    nan=float("nan")
    f={"depth_current":d}
    for k in (1,2,3,4,8): f[f"lag{k}"]=periods.get(t-k,nan)
    a=np.array([periods[k] for k in past],dtype=np.float64)
    b=np.array([f[f"lag{k}"] for k in (1,2,3,4)],dtype=np.float32); b=b[np.isfinite(b)]
    f.update(prev_obs_depth=periods[past[-1]] if past else nan,periods_since_prev_obs=t-past[-1] if past else nan,
        hist_mean=a.mean() if len(a) else nan,hist_std=a.std() if len(a)>=2 else nan,
        trailing4_mean=b.mean() if len(b) else nan,trailing4_std=b.std() if len(b)>=2 else nan,
        chg_prev_season=f["lag1"]-f["lag2"],chg_same_season_yoy=f["lag4"]-f["lag8"],
        n_hist_obs=len(a),hist_missing_frac=1-len(a)/(t-past[0]) if past else nan,
        season_sin=np.sin(np.float32(2*np.pi)*np.float32(t%4)/np.float32(4)),
        season_cos=np.cos(np.float32(2*np.pi)*np.float32(t%4)/np.float32(4)),
        latitude=req.latitude,longitude=req.longitude,well_depth_m=req.well_depth_m if req.well_depth_m is not None else nan)
    f["chg_since_prev_obs"]=d-f["prev_obs_depth"]
    return t,f
def predict(req):
    t,f=features(req)
    x=np.array([[f[k] for k in CLF.feature_name()]],dtype=np.float32)
    forecasts=[]
    for h,model in MODELS.items():
        v=float(model.predict(x,num_threads=1)[0])+float(f["depth_current"])
        w=next(r["width"] for r in META["regression"] if r["h"]==h)/2
        forecasts.append(dict(horizon_seasons=h,year=2000+(t+h)//4,month=(1,5,8,11)[(t+h)%4],depth_m=v,lower_m=v-w,upper_m=v+w))
    raw=float(CLF.predict(x,raw_score=True,num_threads=1)[0])
    c=META["calibration"]; logit=c["coef"]*raw+c["intercept"]
    prob=float(1/(1+np.exp(-logit)))
    contrib=CLF.predict(x,pred_contrib=True,num_threads=1)[0]
    return dict(forecasts=forecasts,annual_decline_probability=prob,alert=prob>=c["threshold"],alert_threshold=c["threshold"],
        contributions=dict(zip(CLF.feature_name(),map(float,contrib[:-1]))),raw_bias=float(contrib[-1]),raw_log_odds=raw,
        missing_features=[k for k,v in f.items() if not np.isfinite(v)],
        warning="Experimental annual decline of at least 1 m; not official depletion classification. Intervals are empirical, not guarantees.")
app=FastAPI(title="Groundwater Intelligence")
@app.get("/health")
def health(): return {"status":"ok","models":4}
@app.post("/predict")
def endpoint(req:Request):
    try: return predict(req)
    except ValueError as e: raise HTTPException(422,str(e))

class DriftRequest(BaseModel):
    probabilities:list[float]=Field(min_length=100,max_length=100000)
@app.post("/monitor")
def monitor(req:DriftRequest):
    a=np.array(req.probabilities)
    if not np.isfinite(a).all() or (a<0).any() or (a>1).any(): raise HTTPException(422,"Probabilities must be finite and in [0,1].")
    ref=json.loads((ROOT/"models/drift_reference.json").read_text())
    n=np.histogram(a,bins=ref["edges"])[0]
    p=(n+0.5)/(n.sum()+5); r=np.array(ref["counts"]); q=(r+0.5)/(r.sum()+5)
    return {"psi":float(np.sum((p-q)*np.log(p/q))),"n":len(a),"reference":ref["source"],"limitation":"Prediction distribution shift only; not accuracy or causal drift."}
