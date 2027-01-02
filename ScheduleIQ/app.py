"""Minimal optional Streamlit interface; uses the same configuration and solver as CLI."""
from pathlib import Path
import streamlit as st
from src.config import Config
from src.data_loader import College, DEFAULT_DATA
from src.optimizer import solve
from src.output import schedule_frame,timetable,metrics

st.title("ScheduleIQ")
folder=st.text_input("Data directory",str(DEFAULT_DATA))
seed=st.number_input("Random seed",min_value=0,value=42)
repeat=st.number_input("Repeated subject weight",min_value=0,value=4)
balance=st.number_input("Daily overload weight",min_value=0,value=3)
gap=st.number_input("Idle periods weight",min_value=0,value=1)
limit=st.number_input("MILP time limit (seconds)",min_value=1,value=15)
if st.button("Generate timetable"):
    st.session_state.pop("schedule_result",None)
    try:
        c=College(Path(folder))
        cfg=Config(repeat_weight=int(repeat),balance_weight=int(balance),gap_weight=int(gap),seed=int(seed),time_limit=float(limit))
        with st.spinner("Optimizing timetable"):
            result=solve(c,cfg)
        st.session_state.schedule_result=(c,cfg,result)
    except (ValueError,OSError) as exc:
        st.error(str(exc))
if "schedule_result" in st.session_state:
    c,cfg,r=st.session_state.schedule_result
    st.write(metrics(c,r,cfg))
    if r.plan:
        resource=st.selectbox("View by",["division","faculty","room"])
        ids={"division":c.divisions,"faculty":c.faculty,"room":c.rooms}[resource]
        identifier=st.selectbox("Resource",list(ids))
        st.dataframe(timetable(c,r.plan,resource,identifier))
        df=schedule_frame(c,r.plan)
        st.dataframe(df)
        st.download_button("Download timetable",df.to_csv(index=False),"schedule.csv","text/csv")
    else:
        st.error("No validated timetable available.")
