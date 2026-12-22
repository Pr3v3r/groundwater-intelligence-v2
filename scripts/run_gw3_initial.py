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

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--research-zip",required=True)
    ap.add_argument("--output",default="outputs/gw3_initial")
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
    results=[]
    assert tr.horizon.value_counts().to_dict()=={1:676616,2:672906,4:679794}
    assert va.horizon.value_counts().to_dict()=={1:84159,2:74030,4:70309}
    with threadpool_limits(limits=2):
        for h in [1,2,4]:
            a=tr[tr.horizon==h]; b=va[va.horizon==h]
            for name,model in [
                ("ridge_change",make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),Ridge(alpha=10))),
                ("lightgbm_change",lgb.LGBMRegressor(objective="regression_l1",n_estimators=180,num_leaves=31,learning_rate=.08,n_jobs=2,verbosity=-1,random_state=42))]:
                model.fit(a[cols],a.change_target)
                pred=model.predict(b[cols])+b.depth_current.to_numpy()
                results.append(dict(h=h,model=name,mae=mean_absolute_error(b.target_depth,pred),rmse=mean_squared_error(b.target_depth,pred)**.5,r2=r2_score(b.target_depth,pred)))
                evidence=b[["canonical_well_id","origin_period","target_period","target_depth"]].copy()
                evidence["prediction"]=pred
                evidence.to_csv(out/f"{name}_h{h}.csv.gz",index=False)
                joblib.dump(model,out/f"{name}_h{h}.joblib")
        a=tr[tr.horizon==4]; b=va[va.horizon==4]
        for name,model in [
            ("logistic",make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),LogisticRegression(max_iter=200))),
            ("lightgbm_classifier",lgb.LGBMClassifier(n_estimators=180,num_leaves=31,learning_rate=.08,n_jobs=2,verbosity=-1,random_state=42))]:
            model.fit(a[cols],a.change_target>=1)
            pr=model.predict_proba(b[cols])[:,1]; y=b.change_target>=1
            results.append(dict(model=name,ap=average_precision_score(y,pr),roc=roc_auc_score(y,pr),brier=brier_score_loss(y,pr),f1=f1_score(y,pr>=.5),precision=precision_score(y,pr>=.5),recall=recall_score(y,pr>=.5)))
            evidence=b[["canonical_well_id","origin_period","target_period"]].copy()
            evidence["label"]=y; evidence["probability"]=pr
            evidence.to_csv(out/f"{name}.csv.gz",index=False)
            joblib.dump(model,out/f"{name}.joblib")
    (out/"metrics.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__": main()
