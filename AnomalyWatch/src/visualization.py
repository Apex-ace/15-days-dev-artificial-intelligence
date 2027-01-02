"""Shared dashboard presentation helpers."""
from pathlib import Path
import streamlit as st
ASSETS = Path(__file__).resolve().parents[1] / "assets"
PAGES = ["Overview", "Sensor explorer", "Machine inspection", "Batch prediction", "Model evaluation"]

def start():
    st.set_page_config(page_title="AnomalyWatch", page_icon="⚙️", layout="wide")
    st.sidebar.image(str(ASSETS / "logo.svg"), width=48)
    st.sidebar.title("AnomalyWatch")
    return st.sidebar.radio("Workspace", PAGES)

def metrics(values):
    cols = st.columns(len(values))
    for col, (name, val) in zip(cols, values.items()):
        col.metric(name, val)
