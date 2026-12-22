"""GW3 initial temporal experiments; no final test evaluation."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from gw2.config import Config
from gw2.ingest import load_raw_research
from gw2.identity import resolve_identity
from gw2.transform import build_observations, build_targets
from gw2.features import compute_observation_features, NUMERIC_FEATURES
from gw2.splits import _eligible_wells_for_train
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, average_precision_score, roc_auc_score, brier_score_loss, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import joblib

import pandas as pd
import time
import xgboost as xgb
from gw2 import splits
def run_exp(a,b,h,tag,features,classification=False,absolute=False,est=None):
    start=time.time()
    model=est or (lgb.LGBMClassifier(n_estimators=180,num_leaves=31,learning_rate=.08,n_jobs=2,verbosity=-1,random_state=42) if classification else lgb.LGBMRegressor(objective='regression_l1',n_estimators=180,num_leaves=31,learning_rate=.08,n_jobs=2,verbosity=-1,random_state=42))
    y=a.change_target>=1 if classification else a.target_depth if absolute else a.change_target
    model.fit(a[features],y)
    p=model.predict_proba(b[features])[:,1] if classification else model.predict(b[features])+(0 if absolute else b.depth_current.to_numpy())
    actual=(b.change_target>=1).to_numpy() if classification else b.target_depth.to_numpy()
    d=dict(tag=tag,h=h,n_train=len(a),n_val=len(b),features=features,seconds=time.time()-start)
    if classification: d.update(ap=average_precision_score(actual,p),roc=roc_auc_score(actual,p),brier=brier_score_loss(actual,p),f1=f1_score(actual,p>=.5),recall=recall_score(actual,p>=.5),precision=precision_score(actual,p>=.5,zero_division=0))
    else:
        err=np.abs(actual-p); d.update(mae=float(err.mean()),rmse=mean_squared_error(actual,p)**.5,r2=r2_score(actual,p),well_mae=float(pd.Series(err).groupby(b.canonical_well_id.to_numpy()).mean().mean()),large_decline_mae=float(err[b.change_target.to_numpy()>=2].mean()))
    ev=b[['canonical_well_id','origin_period','target_period']].copy(); ev['actual']=actual; ev['prediction']=p
    ev.to_csv(out/f'{tag}_h{h}.csv.gz',index=False)
    extra.append(d); (out/'additional_metrics.json').write_text(json.dumps(extra,indent=2)); print(tag,h,{k:round(d[k],4) for k in ['mae','ap','roc','seconds'] if k in d},flush=True)
    return model

def main():
    global out, extra
    ap=argparse.ArgumentParser()
    ap.add_argument("--research-zip",required=True)
    ap.add_argument("--output",default="outputs/gw3_additional")
    args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    cfg=Config(); cfg.paths.raw_research_zip=args.research_zip
    raw,_=load_raw_research(cfg)
    ident=resolve_identity(raw,cfg)
    obs=build_observations(ident.observations_rows,ident.wells,cfg)
    dev=obs.loc[obs.period_index<=87].copy()
    feat=compute_observation_features(dev,cfg)
    tar=build_targets(dev,cfg)
    ex=tar.merge(feat.drop(columns=["canonical_well_id"]),left_on=["well_idx","origin_period"],right_on=["well_idx","period_index"],validate="many_to_one")
    ex=ex[ex.canonical_well_id.astype(str).isin(_eligible_wells_for_train(dev,75))]
    tr=ex[ex.target_period<=75]; va=ex[ex.origin_period>=76]
    cols=list(NUMERIC_FEATURES)
    extra=[]
    sets={'A':['depth_current'],'B':['depth_current','season_sin','season_cos'],'C':[c for c in cols if c not in ['latitude','longitude','well_depth_m']]}
    for h in [1,2,4]:
        run_exp(tr[tr.horizon==h],va[va.horizon==h],h,'absolute',cols,absolute=True)
    for key,fs in sets.items():
        run_exp(tr[tr.horizon==4],va[va.horizon==4],4,'ablation_'+key,fs)
        run_exp(tr[tr.horizon==4],va[va.horizon==4],4,'class_ablation_'+key,fs,classification=True)
    a=tr[tr.horizon==4]; b=va[va.horizon==4]
    run_exp(a,b,4,'xgb_change',cols,est=xgb.XGBRegressor(n_estimators=180,max_depth=6,learning_rate=.08,n_jobs=2,tree_method='hist',objective='reg:absoluteerror',random_state=42))
    run_exp(a,b,4,'xgb_classifier',cols,classification=True,est=xgb.XGBClassifier(n_estimators=180,max_depth=6,learning_rate=.08,n_jobs=2,tree_method='hist',random_state=42))
    full=tar.merge(feat.drop(columns=['canonical_well_id']),left_on=['well_idx','origin_period'],right_on=['well_idx','period_index'],validate='many_to_one')
    parts=splits.build_partitions(cfg,ident.wells)
    gp=full.leakage_group.astype(str).map(parts['group_partition'])
    bp=full.canonical_well_id.astype(str).map(parts['well_block']).map(parts['block_partition'])
    for tag,part in [('spatial',gp),('spatial_block',bp)]:
        aa=full[(part=='train')&(full.target_period<=75)]
        bb=full[(part=='val')&(full.origin_period>=76)]
        for h in [1,2,4]:
            run_exp(aa[aa.horizon==h],bb[bb.horizon==h],h,tag,cols)
        run_exp(aa[aa.horizon==4],bb[bb.horizon==4],4,tag+'_class',cols,classification=True)
    for fold in cfg.splits.folds[:2]:
        cut=(fold['train_max_year']-2000)*4+3
        end=(fold['val_max_year']-2000)*4+3
        elig=splits._eligible_wells_for_train(dev,cut)
        aa=full[(full.target_period<=cut)&full.canonical_well_id.isin(elig)]
        bb=full[(full.origin_period>cut)&(full.target_period<=end)&full.canonical_well_id.isin(elig)]
        run_exp(aa[aa.horizon==4],bb[bb.horizon==4],4,fold['name'],cols)
        run_exp(aa[aa.horizon==4],bb[bb.horizon==4],4,fold['name']+'_class',cols,classification=True)

if __name__=="__main__": main()
