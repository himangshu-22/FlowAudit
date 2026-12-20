"""Local dashboard. Only loads locally trained bundles from the project directory."""

from pathlib import Path
import hashlib, io, json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import joblib
from engine import MODES, monitor, score

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="FlowAudit", layout="wide")
st.markdown(
    """<style>
.block-container {padding-top:3.6rem;max-width:1450px}
[data-testid="stMetric"]{background:white;border:1px solid #dce5ec;border-radius:13px;padding:12px 18px}
[data-testid="stMetricValue"] {font-weight:650}
[data-testid="stMetricValue"]{font-size:clamp(1.1rem,2vw,1.85rem)}
h1,h2,h3 {letter-spacing:-.035em}
</style>""",
    unsafe_allow_html=True,
)
st.markdown(
    """<div style="background:#102e40;color:white;padding:17px 24px;border-radius:12px;font-size:17px;font-weight:700;letter-spacing:1px"><span style="color:#5de0bc">▰ ▰ ▰</span>　FLOWAUDIT <span style="font-weight:400;letter-spacing:0;color:#bbd0db">　/　Network flow analysis</span></div>""",
    unsafe_allow_html=True,
)
runs = [
    n for n in ["Demo", "CICIDS2017"] if (ROOT / "runs" / n / "summary.json").exists()
]
if not runs:
    st.info("Run python train.py in the project folder, then reload this page.")
    st.stop()
a, b, c = st.columns([2.2, 1, 1.3])
run = b.selectbox("Dataset", runs, index=len(runs) - 1)
root = ROOT / "runs" / run
meta = json.loads((root / "summary.json").read_text())
page = a.radio("Workspace", ["Evaluation", "Live replay", "Method"], horizontal=True)
model = c.selectbox("Detector", MODES, index=3)
adaptive = model in ["Hybrid adaptive", "Adaptive IF"]


def trace(d, key):
    fig = go.Figure()
    fig.add_scatter(
        x=d.index,
        y=d.score,
        mode="lines",
        name="Anomaly score",
        line=dict(color="#1469a4", width=1.4),
    )
    fig.add_scatter(
        x=d.index,
        y=d.cutoff if adaptive else [meta["threshold"]] * len(d),
        mode="lines",
        name="Decision threshold",
        line=dict(color="#db632c", width=2),
    )
    if adaptive:
        for col, label, color in [
            ("drift", "ADWIN change", "#8052b7"),
            ("update", "Update", "#00816b"),
        ]:
            sub = d[d[col] == 1]
            fig.add_scatter(
                x=sub.index,
                y=sub.score,
                mode="markers",
                name=label,
                marker=dict(color=color, size=10),
            )
    fig.update_layout(
        height=285,
        margin=dict(l=10, r=15, t=28, b=10),
        legend=dict(orientation="h", y=1.2),
        xaxis_title="Flow index",
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, key=key, width="stretch")


def download(d, name):
    st.download_button(
        "Download " + name, d.to_csv(index=False).encode(), name, "text/csv"
    )


@st.cache_resource
def load(path, stamp):
    return joblib.load(path)


@st.fragment(run_every=3)
def live():
    src = ROOT / ("demo_stream.csv" if run == "Demo" else "flows.csv")
    st.caption(
        "Local CSV · checks every 3 seconds · "
        + src.name
        + " · last 2,000 predictions retained"
    )
    if not src.exists():
        st.info(
            "Run python replay.py from a second CMD window."
            if run == "Demo"
            else "Place an authorized updating flows.csv beside app.py."
        )
        return
    path = root / "local.joblib"
    stamp = path.stat().st_mtime_ns
    bundle = load(path, stamp)
    raw = src.read_bytes()
    raw = raw[: raw.rfind(b"\n") + 1]
    if not raw:
        st.info("Waiting for a complete line.")
        return
    s = st.session_state.get("reader")
    if (
        st.button("Reset and reread")
        or not s
        or s["id"] != (run, stamp)
        or hashlib.sha256(raw[: s["size"]]).digest() != s["digest"]
    ):
        s = dict(
            id=(run, stamp),
            size=0,
            count=0,
            m=monitor(bundle),
            recent=pd.DataFrame(),
            hits={k: 0 for k in MODES},
        )
    if len(raw) > s["size"]:
        try:
            d = pd.read_csv(io.BytesIO(raw), encoding="latin1", low_memory=False).iloc[
                s["count"] :
            ]
            if len(d):
                pred = score(bundle, d, s["m"])
                pred.index += s["count"]
                s["count"] += len(d)
                for k in MODES:
                    s["hits"][k] += int(pred[k].sum())
                s["recent"] = pd.concat([s["recent"], pred]).tail(2000)
            s.update(size=len(raw), digest=hashlib.sha256(raw).digest())
            st.session_state.reader = s
        except (ValueError, KeyError) as e:
            st.error(str(e))
            return
    if not s["count"]:
        st.info("Waiting for rows.")
        return
    for col, title, value in zip(
        st.columns(4),
        ["Processed", "Flagged", "ADWIN changes", "Experimental updates"],
        [s["count"], s["hits"][model], s["m"].drift_events, s["m"].threshold_updates],
    ):
        col.metric(title, f"{value:,}")
    st.caption(
        "Drift counters track the adaptive branch. An alert is a prediction. No live accuracy is inferred."
    )
    d = s["recent"]
    if model != "Random Forest":
        trace(d, "live")
    st.dataframe(d.tail(30).iloc[::-1], width="stretch")
    download(d, "recent.csv")


if page == "Live replay":
    st.title("Live replay")
    st.write(meta["source"] + " · " + model)
    live()
elif page == "Method":
    st.title("How to read the experiment")
    st.write(
        "Random Forest predicts a training class. Isolation Forest scores unusual flows. A hybrid flags either alert. An IF-only alert has no confirmed attack type."
    )
    st.write(
        "ADWIN monitors scores. A stable confirmation window can change the next threshold. It cannot establish the cause of a change."
    )
    st.write(
        "Validation holds out groups of identical inputs. The separate day tests transfer to different traffic. CSV order may differ from actual time."
    )
    st.json(meta)
else:
    left, right = st.columns([3, 1])
    left.title("Detection performance")
    split = right.selectbox("Evaluation set", ["Held out", "Validation"])
    stream = meta["streams"][split]
    st.caption(
        f'{meta["source"]}   /   {split}   /   {stream["rows"]:,} flows   /   {model}   •   '
        + (
            "Illustrative data only"
            if run == "Demo"
            else "CSV order · chronology unverified"
        )
    )
    allmetrics = pd.read_csv(root / "metrics.csv")
    table = allmetrics[allmetrics.split == split].set_index("model")
    r = table.loc[model]
    for col, k, label in zip(
        st.columns(6),
        ["rows", "accuracy", "precision", "recall", "F1", "FPR"],
        ["Flows", "Accuracy", "Precision", "Recall", "F1 score", "False-positive rate"],
    ):
        if k == "rows":
            value = f"{stream['rows']:,}"
        elif pd.isna(r[k]):
            value = "—"
        elif 0 < r[k] < 0.00005:
            value = "<0.01%"
        else:
            value = f"{r[k]:.2%}"
        col.metric(label, value)
    refname = {
        "Hybrid adaptive": "Hybrid static",
        "Adaptive IF": "Isolation Forest",
        "Hybrid static": "Isolation Forest",
        "Isolation Forest": "Random Forest",
        "Random Forest": "Isolation Forest",
    }[model]
    ref = table.loc[refname]
    st.markdown(
        f"**{model} vs {refname}**　 ·　 {int(r.TP-ref.TP):+,} detected attack flows　 ·　 {int(r.FP-ref.FP):+,} false alarms"
    )
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True):
            st.subheader("Detector comparison")
            metric = st.radio(
                "Metric",
                ["F1", "Precision", "Recall", "FPR", "Accuracy"],
                horizontal=True,
                label_visibility="collapsed",
            )
            vals = table[
                {
                    "Precision": "precision",
                    "Recall": "recall",
                    "Accuracy": "accuracy",
                }.get(metric, metric)
            ]
            fig = go.Figure(
                go.Bar(
                    x=vals,
                    y=vals.index,
                    orientation="h",
                    marker_color=[
                        "#00796f" if m == model else "#89aec9" for m in vals.index
                    ],
                    text=[
                        (
                            "—"
                            if pd.isna(v)
                            else "<0.01%" if 0 < v < 0.00005 else f"{v:.2%}"
                        )
                        for v in vals
                    ],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y} · %{x:.4%}<extra></extra>",
                )
            )
            fig.update_layout(
                height=230,
                margin=dict(l=0, t=0, r=60, b=0),
                yaxis_autorange="reversed",
                xaxis=dict(range=[0, 1], tickformat=".0%"),
                bargap=0.42,
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            st.subheader("Confusion matrix")
            st.caption("Actual label by alert decision")
            values = [[r.TN, r.FP], [r.FN, r.TP]]
            cells = [
                [f"<b>{int(v):,}</b><br>{tag}" for v, tag in zip(row, tags)]
                for row, tags in zip(
                    values,
                    [
                        ["Correct rejection", "False alarm"],
                        ["Missed attack", "Detected attack"],
                    ],
                )
            ]
            mat = go.Figure(
                go.Heatmap(
                    x=["No alert", "Alert"],
                    y=["Benign", "Attack"],
                    z=[[1, 0], [0, 1]],
                    text=cells,
                    texttemplate="%{text}",
                    textfont=dict(size=14, color="#133849"),
                    showscale=False,
                    colorscale=[[0, "#ffe2ce"], [1, "#b5e8dc"]],
                    xgap=5,
                    ygap=5,
                    hoverinfo="skip",
                )
            )
            mat.update_layout(
                height=242,
                margin=dict(l=0, r=0, t=5, b=0),
                yaxis_autorange="reversed",
                xaxis_side="top",
            )
            st.plotly_chart(mat, width="stretch", config={"displayModeBar": False})
    with st.expander("All metrics and counts"):
        st.dataframe(table, width="stretch")
    st.subheader("Detection by label")
    labels = pd.read_csv(root / "labels.csv")
    part = labels[(labels.split == split) & (labels.model == model)].copy()
    part["seen in training"] = part.label.isin(meta["classes"])
    attacks = part[part.label != "BENIGN"].sort_values("rate")
    if len(attacks):
        st.caption(
            f"Average recall across attack labels, weighted equally: {attacks.rate.mean():.2%} · Overall recall weights each flow equally."
        )
        graph = go.Figure()
        for title, values, color in [
            ("Detected", attacks.alerts, "#00796f"),
            ("Missed", attacks.flows - attacks.alerts, "#edaa73"),
        ]:
            graph.add_bar(
                name=title,
                x=values / attacks.flows,
                y=attacks.label,
                orientation="h",
                marker_color=color,
                customdata=values,
                hovertemplate="%{y} · %{customdata:,} flows (%{x:.2%})<extra>"
                + title
                + "</extra>",
            )
        graph.update_layout(
            height=max(154, len(attacks) * 44 + 90),
            barmode="stack",
            bargap=0.45,
            yaxis_type="category",
            margin=dict(t=0, b=0, r=10, l=0),
            legend=dict(orientation="h", y=1.05, yanchor="bottom"),
            xaxis=dict(range=[0, 1], tickformat=".0%"),
        )
        st.plotly_chart(graph, width="stretch")
    st.dataframe(
        part[["label", "seen in training", "flows", "alerts", "rate"]].style.format(
            {"rate": "{:.2%}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "For benign flows, rate means false alarms. For attacks, it measures any alert, regardless of the predicted class."
    )
    path = root / (split.replace(" ", "_") + ".csv")

    @st.cache_data(max_entries=2)
    def predictions(path, stamp):
        return pd.read_csv(path)

    d = predictions(path, path.stat().st_mtime_ns)
    if model != "Random Forest":
        st.subheader("Anomaly scores")
        start = st.slider("First flow", 0, len(d) - 2000, 0) if len(d) > 2000 else 0
        trace(d.iloc[start : start + 2000], "offline")
        st.caption(
            "Isolation Forest scores only. The hybrid also uses Random Forest alerts."
        )
    st.subheader("ADWIN drift monitor")
    st.caption(
        "Adaptive branch across the entire split, regardless of detector selection. Flow order follows the CSV. A change does not establish its cause."
    )
    for col, title, value in zip(
        st.columns(4),
        ["Score changes", "Threshold updates", "Initial threshold", "Final threshold"],
        [
            stream["drifts"],
            stream["updates"],
            format(meta["threshold"], ".5f"),
            format(stream["final"], ".5f"),
        ],
    ):
        col.metric(title, value)
    changes = d[d.drift.eq(1) | d["update"].eq(1)].copy()
    changes["after"] = d.cutoff.shift(-1, fill_value=stream["final"]).loc[changes.index]
    fig = go.Figure()
    fig.add_scatter(
        x=[0] + (changes.index + 1).tolist() + [len(d)],
        y=[meta["threshold"]] + changes.after.tolist() + [stream["final"]],
        mode="lines",
        line_shape="hv",
        line_color="#087c72",
        name="Threshold",
    )
    for field, title, color in [
        ("drift", "Drift", "#7050a8"),
        ("update", "Update", "#c85616"),
    ]:
        events = changes[changes[field].eq(1)]
        fig.add_scatter(
            x=events.index,
            y=events.cutoff,
            mode="markers",
            name=title,
            marker_color=color,
        )
    fig.update_layout(
        height=250,
        margin=dict(t=0, b=0, l=0, r=5),
        xaxis_title="Flow index",
        legend=dict(orientation="h", y=1.16),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Updates apply to the following flow. The chart ends at the final threshold."
    )
    st.subheader("Export results")
    x, y, z = st.columns(3)
    with x:
        download(allmetrics, "metrics.csv")
    with y:
        download(labels, "labels.csv")
    with z:
        st.download_button(
            "Download predictions.csv", path.read_bytes(), "predictions.csv", "text/csv"
        )
