from fastapi.testclient import TestClient
from service import app
import pytest
c=TestClient(app)
def payload(): return dict(latitude=13,longitude=77,well_depth_m=40,observations=[dict(year=2021,month=5,depth_m=8),dict(year=2022,month=5,depth_m=9)])
def test_health(): assert c.get("/health").json()["models"]==4
def test_prediction():
    r=c.post("/predict",json=payload()); assert r.status_code==200
    d=r.json(); assert len(d["forecasts"])==3
    assert 0<=d["annual_decline_probability"]<=1
    assert d["raw_bias"]+sum(d["contributions"].values())==pytest.approx(d["raw_log_odds"])
    for f in d["forecasts"]: assert f["lower_m"]<=f["depth_m"]<=f["upper_m"]
def test_duplicate():
    p=payload(); p["observations"]*=2; assert c.post("/predict",json=p).status_code==422
def test_invalid_month():
    p=payload(); p["observations"][0]["month"]=2; assert c.post("/predict",json=p).status_code==422
def test_no_history():
    p=payload(); p["observations"]=p["observations"][-1:]; assert c.post("/predict",json=p).status_code==200
def test_order():
    p=payload(); a=c.post("/predict",json=p).json(); p["observations"].reverse(); assert a==c.post("/predict",json=p).json()
def test_drift(): assert c.post("/monitor",json={"probabilities":[.2]*100}).json()["psi"]>=0
def test_bad_drift(): assert c.post("/monitor",json={"probabilities":[2]*100}).status_code==422
