import os
import requests
import streamlit as st
import pandas as pd
st.title("Groundwater Intelligence")
st.caption("Experimental seasonal forecasts and annual decline warning")
lat=st.number_input("Latitude",value=13.0)
lon=st.number_input("Longitude",value=77.0)
depth=st.number_input("Well depth (m)",min_value=0.0,value=40.0)
history=st.data_editor(pd.DataFrame({"year":[2021,2022],"month":[5,5],"depth_m":[8.,9.]}),num_rows="dynamic")
if st.button("Predict"):
    try:
        r=requests.post(os.getenv("API_URL","http://localhost:8000")+"/predict",json={"latitude":lat,"longitude":lon,"well_depth_m":depth,"observations":history.to_dict("records")},timeout=30)
        r.raise_for_status(); d=r.json()
        st.metric("Probability of annual decline ≥ 1 m",f"{d['annual_decline_probability']:.1%}")
        st.write("Elevated warning" if d["alert"] else "No elevated warning")
        st.dataframe(d["forecasts"])
        st.bar_chart(pd.Series(d["contributions"]).sort_values(),horizontal=True)
        st.caption("Contributions explain raw model log-odds, not causal effects.")
        st.write(d["warning"])
    except Exception as e: st.error(str(e))
