"""Portfolio dashboard. Uses the unchanged inference service locally or via API_URL."""
import os
import json
import math
from pathlib import Path
import calendar
import pandas as pd
import requests
import streamlit as st
import altair as alt

st.set_page_config(page_title="Groundwater Intelligence", page_icon="💧", layout="wide")
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "outputs" / "GW6_temporal_results.json"
DEMO = pd.DataFrame({"year": [2021, 2022], "month": [5, 5], "depth_m": [8., 9.]})
NAMES = {1: "Next season", 2: "Two seasons", 4: "One year"}

@st.cache_resource
def local_service():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from service import Request, predict
    return Request, predict

def infer(payload):
    url = os.getenv("API_URL")
    if url:
        response = requests.post(url.rstrip("/") + "/predict", json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    Request, predict = local_service()
    return predict(Request(**payload))

def run(payload):
    st.session_state.pop("assessment", None)
    try:
        st.session_state["assessment"] = (payload, infer(payload))
    except Exception as exc:
        st.error(f"Prediction unavailable: {exc}")

st.title("Groundwater Intelligence")
st.caption("INDIA  /  SEASONAL FORECASTING  /  ANNUAL DECLINE EARLY WARNING")
st.markdown("Explore future groundwater depth, uncertainty and the factors behind each warning.")
a,b,c = st.columns(3)
a.metric("Historical measurements", "1.12M")
b.metric("Next-season MAE reduction", "28%", help="2022–2024 temporal holdout versus seasonal persistence.")
c.metric("Historical coverage", "2000–2024")
st.divider()

with st.sidebar:
    st.header("Assessment inputs")
    st.caption("Use observed groundwater depths in metres below ground level.")
    if st.button("Load demo example", use_container_width=True):
        for key in ("lat", "lon", "well", "history"):
            st.session_state.pop(key, None)
        st.session_state.pop("assessment", None)
    with st.form("inputs"):
        lat = st.number_input("Latitude", -90., 90., 13.03, format="%.4f", key="lat")
        lon = st.number_input("Longitude", -180., 180., 77.06, format="%.4f", key="lon")
        known = st.checkbox("Well depth is known", value=True)
        well = st.number_input("Well depth (m)", min_value=0., value=40., key="well", disabled=not known)
        st.caption("Monitoring months: January (1), May (5), August (8), November (11).")
        history = st.data_editor(DEMO, num_rows="dynamic", hide_index=True, key="history",
            column_config={"year":st.column_config.NumberColumn("Year", min_value=2000,max_value=2100,step=1),
            "month":st.column_config.SelectboxColumn("Month",options=[1,5,8,11]),
            "depth_m":st.column_config.NumberColumn("Depth (m)",format="%.2f")})
        submitted = st.form_submit_button("Generate assessment", type="primary", use_container_width=True)
    st.caption("Experimental decision support. Not an official CGWB resource classification.")

if submitted:
    try:
        rows = history.dropna(how="all")
        if rows.empty or rows.isna().any().any():
            raise ValueError("Provide at least one complete observation; remove incomplete rows.")
        if not all(float(v).is_integer() for v in rows["year"]):
            raise ValueError("Years must be integers.")
        payload = {"latitude":lat,"longitude":lon,"well_depth_m":well if known else None,
                   "observations":[{"year":int(r.year),"month":int(r.month),"depth_m":float(r.depth_m)} for r in rows.itertuples()]}
        if not all(math.isfinite(r["depth_m"]) for r in payload["observations"]):
            raise ValueError("Depths must be finite.")
        run(payload)
    except Exception as exc:
        st.session_state.pop("assessment",None)
        st.error(str(exc))
elif "assessment" not in st.session_state:
    run({"latitude":13.03,"longitude":77.06,"well_depth_m":40.,
         "observations":DEMO.to_dict("records")})

overview, explanation, performance = st.tabs(["Forecast overview", "Model explanations", "Held-out performance"])
assessment = st.session_state.get("assessment")
if assessment:
    payload,d = assessment
    obs = pd.DataFrame(payload["observations"]).sort_values(["year","month"])
    current = float(obs.iloc[-1]["depth_m"])
    obs["date"] = pd.to_datetime(dict(year=obs.year,month=obs.month,day=1))
    fc = pd.DataFrame(d["forecasts"])
    fc["date"] = pd.to_datetime(dict(year=fc.year,month=fc.month,day=1))
    fc["horizon"] = fc.horizon_seasons.map(NAMES)
    with overview:
        st.caption(f"Last submitted assessment • {payload['latitude']:.4f}°, {payload['longitude']:.4f}° • origin {obs.date.iloc[-1]:%b %Y}")
        a,b,c=st.columns(3)
        a.metric("Current groundwater depth",f"{current:.2f} m")
        b.metric("Probability of annual decline ≥ 1 m",f"{d['annual_decline_probability']:.1%}")
        c.metric("Annual forecast depth",f"{fc.loc[fc.horizon_seasons==4,'depth_m'].iloc[0]:.2f} m")
        message=f"{'Elevated decline warning' if d['alert'] else 'No elevated warning'} · alert threshold {d['alert_threshold']:.1%}"
        (st.warning if d["alert"] else st.info)(message)
        left,right=st.columns([2,1])
        with left:
            st.subheader("Groundwater depth trajectory")
            hist=obs[["date","depth_m"]].assign(series="Observed")
            pred=pd.concat([hist.tail(1).assign(series="Forecast"),fc[["date","depth_m"]].assign(series="Forecast")],ignore_index=True)
            lines=alt.Chart(pd.concat([hist,pred])).mark_line(point=True).encode(
                x=alt.X("date:T",title="Monitoring period"),y=alt.Y("depth_m:Q",title="Depth below ground (m)",scale=alt.Scale(zero=False)),
                color=alt.Color("series:N",scale=alt.Scale(domain=["Observed","Forecast"],range=["#64748b","#0891b2"])),
                tooltip=["series","date:T",alt.Tooltip("depth_m:Q",format=".2f")])
            bands=alt.Chart(fc).mark_area(opacity=.18,color="#0891b2").encode(x="date:T",y="lower_m:Q",y2="upper_m:Q")
            bars=alt.Chart(fc).mark_rule(color="#0891b2",opacity=.65).encode(x="date:T",y="lower_m:Q",y2="upper_m:Q")
            st.altair_chart((bands+bars+lines).properties(height=340).interactive(),use_container_width=True)
            st.caption("Shaded area and vertical bars: nominal 90% empirical prediction intervals. Increasing depth means falling groundwater level.")
        with right:
            st.subheader("Assessment location")
            st.map(pd.DataFrame({"lat":[payload["latitude"]],"lon":[payload["longitude"]]}),zoom=6)
            st.caption("Input coordinates, not a verified monitoring station.")
        st.subheader("Forecast details")
        table=fc.assign(Period=fc.date.dt.strftime("%b %Y"),Change=fc.depth_m-current)
        st.dataframe(table[["horizon","Period","depth_m","Change","lower_m","upper_m"]].rename(columns={"horizon":"Horizon","depth_m":"Depth (m)","Change":"Change (m)","lower_m":"Lower (m)","upper_m":"Upper (m)"}),hide_index=True,use_container_width=True)
        st.download_button("Download forecast CSV",table.to_csv(index=False),"groundwater_forecast.csv","text/csv")
        st.caption(d["warning"])
    with explanation:
        st.subheader("What influenced the annual warning?")
        st.caption("TreeSHAP contributions to the raw classifier log-odds, before probability calibration. Positive values increase the raw score; negative values decrease it.")
        contrib=pd.DataFrame(list(d["contributions"].items()),columns=["Feature","Contribution"])
        contrib["Magnitude"]=contrib.Contribution.abs()
        contrib=contrib.nlargest(12,"Magnitude")
        chart=alt.Chart(contrib).mark_bar().encode(x=alt.X("Contribution:Q",title="Raw log-odds contribution"),y=alt.Y("Feature:N",sort=contrib.Feature.tolist()),color=alt.condition("datum.Contribution >= 0",alt.value("#c47a22"),alt.value("#0891b2")),tooltip=["Feature",alt.Tooltip("Contribution:Q",format=".4f")])
        st.altair_chart(chart.properties(height=380),use_container_width=True)
        st.caption("Associations learned by the model, not causal effects.")
        with st.expander("Missing historical features"):
            st.write(d["missing_features"] or "None")
            st.caption("Missing inputs are handled by the trained model; sparse histories may be less reliable.")
else:
    with overview: st.info("Submit a valid observation history to view forecasts.")
    with explanation: st.info("Generate an assessment first.")

with performance:
    st.subheader("Independent temporal holdout · 2022–2024")
    if RESULTS.exists():
        result=json.loads(RESULTS.read_text())
        r=pd.DataFrame(result["regression"])
        r["Horizon"]=r.h.map(NAMES)
        r["MAE reduction (%)"]=100*r.improvement
        r["Coverage (%)"]=100*r.coverage
        st.dataframe(r[["Horizon","n","baseline","mae","rmse","r2","MAE reduction (%)","Coverage (%)","width"]].rename(columns={"n":"Examples","baseline":"Baseline MAE (m)","mae":"Model MAE (m)","rmse":"RMSE (m)","r2":"R²","width":"Interval width (m)"}),hide_index=True,use_container_width=True)
        q=result["classification"]
        a,b,c,e=st.columns(4)
        a.metric("Decline events detected",f"{q['tp']:,} / {q['events']:,}")
        b.metric("Recall",f"{q['recall']:.1%}")
        c.metric("Precision",f"{q['precision']:.1%}")
        e.metric("Average precision",f"{q['ap']:.3f}")
        st.write(f"False warnings: {q['alerts']-q['tp']:,} · Missed events: {q['events']-q['tp']:,} · Brier score: {q['brier']:.3f}")
        st.caption("Frozen temporal evaluation only. High RMSE reflects difficult extreme observations. No real-world adoption or official risk validation is claimed.")
    else:
        st.warning("Held-out evidence file unavailable.")
    st.markdown("**Data source:** [Quality controlled groundwater levels over India](https://doi.org/10.6084/m9.figshare.29293877.v3). Government-derived observations; CC BY 4.0 dataset.")
    st.markdown("**Method:** LightGBM change forecasting, calibrated annual decline classifier, empirical residual intervals and TreeSHAP explanations.")
    st.caption("Rainfall integration and final geographic testing were not completed. Docker deployment is unverified.")
