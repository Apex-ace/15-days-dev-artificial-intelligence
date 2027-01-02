"""Streamlit dashboard; uses the exact saved model and shared inference code."""
import streamlit as st
import pandas as pd
import plotly.express as px
from src.config import ARTIFACT_PATH, DATA_PATH, FEATURES, INPUTS, TARGET, TYPES
from src.data_loader import load
from src.artifacts import load_model, sha256
from src.preprocessing import split
from src.prediction import score, inspect
from src.evaluation import evaluate
from src.visualization import start, metrics

page = start()
st.title("AnomalyWatch" if page == "Overview" else page)

@st.cache_resource
def get_model(path, stamp):
    return load_model(path)

@st.cache_data
def get_data(path, stamp):
    return load(path)

try:
    model, meta = get_model(str(ARTIFACT_PATH), ARTIFACT_PATH.stat().st_mtime_ns)
    df = get_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    if sha256(DATA_PATH) != meta["dataset_sha256"]:
        raise ValueError("Dataset changed. Run python main.py train before using the dashboard.")
    _, _, test = split(df, model.config)
    out = score(model, test)
    report = evaluate(out, model.config.beta)
except (OSError, ValueError) as exc:
    st.error(f"Model/data unavailable: {exc}. Run python main.py train from the project folder.")
    st.stop()

st.sidebar.caption(model.classifier_name)
st.sidebar.caption(f"Failure cutoff: {model.failure_threshold:.4f}")
st.sidebar.caption(f"Novelty cutoff: {model.anomaly_threshold:.4f}")
st.sidebar.caption("AI4I 2020 · synthetic dataset")
st.caption("Failure scores are uncalibrated model scores; novelty scores are separate. Not a live equipment safety system.")

if page == "Overview":
    m = report["failure_classifier"]
    metrics({"Dataset rows": f"{len(df):,}", "Held-out readings": f"{len(test):,}", "Recorded failures": report["failures"], "Review alerts": int(out.review_flag.sum())})
    metrics({"Precision": f"{m['precision']:.1%}", "Recall": f"{m['recall']:.1%}", "F1": f"{m['f1']:.3f}", "Average precision": f"{m['average_precision']:.3f}"})
    a,b = st.columns([2,1])
    with a:
        st.plotly_chart(px.scatter(out, x="Rotational speed [rpm]", y="Torque [Nm]", color="status", hover_data=["UDI","failure_score","anomaly_score"]), use_container_width=True)
    with b:
        st.subheader("Validation and test partitions")
        st.dataframe(pd.DataFrame(meta["partitions"]).T, use_container_width=True)
        st.write("Classifier identifies failure-like readings; Isolation Forest identifies unusual readings. Review alerts are either condition.")
    st.subheader("Held-out review queue")
    st.dataframe(out.loc[out.review_flag, ["UDI", *INPUTS, "status","failure_score","anomaly_score"]], use_container_width=True)
elif page == "Sensor explorer":
    field = st.selectbox("Sensor measurement", FEATURES)
    st.plotly_chart(px.histogram(df, x=field, color=TARGET, marginal="box", barmode="overlay"), use_container_width=True)
    st.dataframe(df[FEATURES].describe().T, use_container_width=True)
    st.plotly_chart(px.imshow(df[FEATURES].corr(), text_auto=".2f", zmin=-1,zmax=1,color_continuous_scale="RdBu_r"), use_container_width=True)
elif page == "Machine inspection":
    with st.form("inspection"):
        typ = st.selectbox("Product quality type", TYPES)
        vals = []
        for field in FEATURES:
            r = model.reference_ranges[field]
            vals.append(st.number_input(field, min_value=0.01 if field in FEATURES[:2] else 0.0,
                                        value=r["median"], format="%.2f"))
        submitted = st.form_submit_button("Analyze reading")
    if submitted:
        try:
            row = inspect(model, vals, typ).iloc[0]
            metrics({"Status": row.status, "Failure score": f"{row.failure_score:.4f}", "Novelty score": f"{row.anomaly_score:.4f}"})
            if row.review_flag:
                st.warning("Review this measurement.")
            else:
                st.success("No alert at the selected model cutoffs.")
            if row.outside_training_range:
                st.warning("Outside training range: " + row.out_of_range_sensors)
            st.dataframe(row.to_frame("Value").astype(str), use_container_width=True)
        except ValueError as exc:
            st.error(str(exc))
elif page == "Batch prediction":
    st.download_button("Download CSV template", df[INPUTS].head(3).to_csv(index=False), "input_template.csv", "text/csv")
    upload = st.file_uploader("Upload CSV with the six named input columns", type="csv")
    if upload is not None:
        try:
            batch = score(model, pd.read_csv(upload))
            metrics({"Rows": len(batch), "Failure flags": int(batch.failure_flag.sum()), "Novelty flags": int(batch.anomaly_flag.sum()), "Review alerts": int(batch.review_flag.sum())})
            st.dataframe(batch, use_container_width=True)
            st.download_button("Download predictions", batch.to_csv(index=False), "predictions.csv", "text/csv")
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
else:
    st.subheader("Validation model comparison")
    st.dataframe(pd.DataFrame(meta["validation_candidates"]), use_container_width=True)
    st.subheader("Independent held-out metrics")
    st.dataframe(pd.DataFrame({k:v for k,v in report.items() if isinstance(v,dict) and "precision" in v}).T, use_container_width=True)
    m = report["failure_classifier"]
    st.plotly_chart(px.imshow([[m["tn"],m["fp"]],[m["fn"],m["tp"]]], text_auto=True,
                              x=["No alert","Failure flag"], y=["No failure","Failure"], color_continuous_scale="Blues"), use_container_width=True)
    st.plotly_chart(px.histogram(out, x="failure_score", color=TARGET, barmode="overlay").add_vline(x=model.failure_threshold, line_dash="dash"), use_container_width=True)
    st.subheader("Failure-mode coverage")
    st.dataframe(pd.DataFrame(report["failure_modes"]).T, use_container_width=True)
    st.caption("Modes absent from test cannot be evaluated. Anomaly comparison uses failure labels as a proxy, not anomaly ground truth.")
