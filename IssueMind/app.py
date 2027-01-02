"""Minimal Streamlit interface using the exact saved model and thresholds."""
import pandas as pd
import streamlit as st
from src.config import DATA,MODEL,DISPLAY_COLUMNS
from src.artifacts import load_model,fingerprints
from src.data_loader import load
from src.similarity import search

st.set_page_config(page_title="IssueMind",layout="wide")
st.title("IssueMind — Duplicate issue search")

@st.cache_resource
def get_model(stamp,source_hashes):
    return load_model()

@st.cache_data
def get_issues(source_hashes):
    return load()

try:
    hashes=tuple(sorted(fingerprints(DATA).items()))
    model,metadata=get_model(MODEL.stat().st_mtime_ns,hashes)
    issues,_=get_issues(hashes)
except (ValueError,OSError) as exc:
    st.error(f"Model/data unavailable. Run python main.py train. {exc}")
    st.stop()

page=st.sidebar.radio("Page",["Search","Issue explorer","Evaluation"])
st.sidebar.caption(f"{model.name} | cutoff {model.threshold:.4f}")
if page=="Search":
    with st.form("query"):
        repo=st.selectbox("Repository",sorted(issues.repository.unique()))
        title=st.text_input("Issue title")
        body=st.text_area("Description")
        top=st.number_input("Maximum results",min_value=1,max_value=100,value=model.config.top_k)
        show=st.checkbox("Include results below cutoff")
        submitted=st.form_submit_button("Find duplicates")
    if submitted:
        try:
            out=search(model,issues,title,body,repo,top_k=int(top),include_below=show)
            if out.empty:
                st.info("No candidates crossed the model cutoff.")
            else:
                st.dataframe(out[["title","description","score","duplicate_flag","status"]],use_container_width=True)
                st.caption("Scores are uncalibrated. Review each candidate before merging tickets.")
        except ValueError as exc:
            st.error(str(exc))
elif page=="Issue explorer":
    repo=st.selectbox("Repository",sorted(issues.repository.unique()))
    text=st.text_input("Find title or description")
    out=issues[issues.repository==repo]
    out=out[(out.title+" "+out.description).str.contains(text,case=False,regex=False)]
    st.dataframe(out[DISPLAY_COLUMNS],use_container_width=True)
else:
    st.subheader("Validation model comparison")
    st.dataframe(pd.DataFrame(metadata["comparison"]),use_container_width=True)
    st.subheader("Held-out repositories")
    st.dataframe(pd.DataFrame(metadata["test"]).T,use_container_width=True)
    st.caption("Synthetic repositories share symptom/report templates. Results do not establish performance on independent real repositories.")
