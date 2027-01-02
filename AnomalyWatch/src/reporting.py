"""Generate reproducible, self-contained evaluation report and charts."""
import base64
import html
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, ConfusionMatrixDisplay
from .config import TARGET

def generate(df, out, meta, folder):
    folder.mkdir(parents=True, exist_ok=True)
    y = out[TARGET]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for label, col in [("Failure classifier","failure_score"), ("Novelty detector","anomaly_score")]:
        PrecisionRecallDisplay.from_predictions(y, out[col], name=label, ax=axes[0])
        RocCurveDisplay.from_predictions(y, out[col], name=label, ax=axes[1])
    axes[0].axhline(y.mean(), color="gray", linestyle="--", label="Failure prevalence")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Precision–recall")
    axes[1].set_title("ROC")
    ConfusionMatrixDisplay.from_predictions(y, out.failure_flag, labels=[0,1], display_labels=["Normal","Failure"], ax=axes[2], colorbar=False, cmap="Blues")
    axes[2].set_title("Failure classifier")
    chart = folder / "evaluation.png"
    fig.savefig(chart, dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,4), layout="constrained")
    for k, g in out.groupby(TARGET):
        ax.hist(g.failure_score, bins=np.linspace(0,1,31), alpha=.65, label="Failure" if k else "No failure", density=True)
    ax.axvline(meta["failure_threshold"], color="#dc2626", linestyle="--", label="Validation-tuned cutoff")
    ax.set(xlabel="Uncalibrated failure score", ylabel="Density", title="Held-out score distributions")
    ax.legend()
    chart2 = folder / "score_distribution.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    sections = []
    def table(frame):
        return frame.to_html(index=True, border=0, float_format=lambda n:f"{n:.4f}", escape=True)
    def img(path, desc):
        return f'<img alt="{desc}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'
    parts = pd.DataFrame(meta["partitions"]).T
    candidates = pd.DataFrame(meta["validation_candidates"]).set_index("model")
    metrics = pd.DataFrame({k:v for k,v in meta["test"].items() if isinstance(v,dict) and "precision" in v}).T
    modes = pd.DataFrame(meta["test"]["failure_modes"]).T
    fields = ["precision","recall","f1","average_precision","roc_auc","balanced_accuracy","tn","fp","fn","tp"]
    parts_html = table(parts)
    candidates_html = table(candidates)
    metrics_html = table(metrics[fields])
    modes_html = table(modes)
    stats = table(df.select_dtypes("number").describe().T)
    (folder / "AnomalyWatch_Evaluation_Report.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AnomalyWatch · Evaluation</title><style>
    body{{max-width:1150px;margin:40px auto;padding:0 20px;font:15px/1.6 Arial,sans-serif;color:#172033;background:#f4f6f8}} h1,h2{{color:#123a43}} section{{background:white;padding:24px;border-radius:12px;margin:20px 0;overflow:auto}} table{{border-collapse:collapse;font-size:13px;width:100%}} th,td{{padding:8px;text-align:right;border-bottom:1px solid #dce2ea}} th:first-child{{text-align:left}} img{{max-width:100%}} .note{{color:#475569}}
    </style><h1>AnomalyWatch · Model evaluation</h1><p>AI4I 2020 synthetic predictive maintenance data · chronological holdout</p>
    <section><h2>Selected model: {html.escape(meta['classifier'])}</h2><p>Failure cutoff: {meta['failure_threshold']:.5f} · Anomaly cutoff: {meta['anomaly_threshold']:.5f}. Both set on validation, not test.</p>{parts_html}</section>
    <section><h2>Validation model selection</h2>{candidates_html}<p>Selected by validation average precision; cutoff maximizes validation F{meta['config']['beta']:g}.</p></section>
    <section><h2>Independent test performance</h2>{metrics_html}{img(chart,'Precision-recall, ROC and confusion matrix')}{img(chart2,'Held-out score distributions')}<p class="note">Anomaly metrics compare unusual readings against failure labels as a proxy; the union is a review policy. The supervised score is not a calibrated probability.</p></section>
    <section><h2>Failure-mode coverage</h2>{modes_html}<p>Failure modes may overlap and are never model inputs. Modes absent from the holdout cannot be evaluated.</p></section>
    <section><h2>Data summary</h2>{stats}</section>
    <section><h2>Limitations</h2><p>AI4I is synthetic, not real plant telemetry. The sequence is not a timestamped forecast dataset. This detects current readings associated with failure or novelty; it does not estimate remaining life. Validate against real equipment before operational use.</p><p>Dataset: <a href="https://doi.org/10.24432/C5HS5C">UCI AI4I 2020</a> · CC BY 4.0.</p></section></html>""", encoding="utf-8")
