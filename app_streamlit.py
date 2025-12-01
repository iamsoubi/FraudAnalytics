import os
from typing import List

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import networkx as nx

from config_loader import load_config
from rag_utils import build_faiss_index, query_index
from scoring_core import (
    score_dataframe_with_llm,
    get_training_df_and_texts,
    compute_metrics,
)
from llm_client_vertex import llm_chat_about_results
from report_generator import build_pdf_report
from safe_file_loader import (
    safe_load_csv_from_bytes,
    safe_load_csv_from_path,
    safe_detect_encoding,
)

# ----------------------------
# CONFIG AND SETUP
# ----------------------------
cfg = load_config()
ART = cfg["paths"]["artifacts_dir"]
os.makedirs(ART, exist_ok=True)

st.set_page_config(
    page_title="LLM Fraud Analytics Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("LLM Fraud Analytics Studio")
st.caption(
    "LLM-based fraud detection with RAG, hybrid scoring, analytics, network graph, and chat."
)

ss = st.session_state

# ----------------------------
# SESSION DEFAULTS
# ----------------------------
defaults = {
    "trained": False,
    "instructions": "",
    "training_preview": None,
    "test_df": None,
    "scored_df": None,
    "metrics": None,
    "fraud_chat_history": [],
    "general_chat_history": [],
    "temperature": cfg["gcp"].get("temperature", 0.4),
    "top_k": cfg["gcp"].get("top_k", 40),
    "top_p": cfg["gcp"].get("top_p", 0.95),
    "max_output_tokens": cfg["gcp"].get("max_output_tokens", 1024),
    "debug_prompts": False,
}
for k, v in defaults.items():
    if k not in ss:
        ss[k] = v


# ----------------------------
# SIDEBAR: STATUS AND SETTINGS
# ----------------------------
st.sidebar.header("Status")
st.sidebar.write("Training completed: {}".format("YES" if ss.trained else "NO"))
st.sidebar.write(
    "Scoring completed: {}".format("YES" if ss.scored_df is not None else "NO")
)

st.sidebar.markdown("---")
st.sidebar.header("LLM settings")

ss.temperature = st.sidebar.slider(
    "Temperature", 0.0, 1.0, float(ss.temperature), 0.05
)
ss.top_k = st.sidebar.slider("Top-K", 1, 100, int(ss.top_k), 1)
ss.top_p = st.sidebar.slider("Top-P", 0.0, 1.0, float(ss.top_p), 0.01)
ss.max_output_tokens = st.sidebar.slider(
    "Max output tokens", 128, 4096, int(ss.max_output_tokens), 64
)
ss.debug_prompts = st.sidebar.checkbox("Show debug prompts", value=bool(ss.debug_prompts))


# ----------------------------
# HELPERS
# ----------------------------
def load_training_df_from_disk():
    path = cfg["paths"]["training_csv"]
    if os.path.exists(path):
        return safe_load_csv_from_path(path)
    return None


def render_kpis(df: pd.DataFrame):
    if df is None or df.empty:
        return
    n = len(df)
    fraud_pred = (df.get("llm_label", 0) == 1).sum()
    fraud_rate = fraud_pred / n if n else 0.0
    avg_risk = float(df.get("llm_risk_score", 0.0).mean())
    avg_hybrid = float(df.get("hybrid_score", 0.0).mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transactions", n)
    c2.metric("Predicted fraud", "{} ({:.1f}%)".format(fraud_pred, fraud_rate * 100))
    c3.metric("Average LLM risk", "{:.3f}".format(avg_risk))
    c4.metric("Average hybrid score", "{:.3f}".format(avg_hybrid))


def build_graph(df: pd.DataFrame):
    """
    Build a simple heterogeneous network:
    accounts, merchants, transactions, devices, ip, email, mobile.
    """
    G = nx.Graph()

    def add_node(val, typ):
        if pd.isna(val):
            return
        s = str(val)
        if not s.strip():
            return
        G.add_node(s, type=typ)

    def add_edge(a, b):
        if pd.isna(a) or pd.isna(b):
            return
        G.add_edge(str(a), str(b))

    for _, row in df.iterrows():
        acc = row.get("account_id")
        mer = row.get("merchant_id")
        tx = row.get("transaction_id")
        ip = row.get("ip_address")
        dev = row.get("device_id")
        mail = row.get("email")
        mob = row.get("mobile")

        for v, typ in [
            (acc, "account"),
            (mer, "merchant"),
            (tx, "transaction"),
            (ip, "ip"),
            (dev, "device"),
            (mail, "email"),
            (mob, "mobile"),
        ]:
            add_node(v, typ)

        add_edge(acc, mer)
        add_edge(acc, tx)
        add_edge(acc, ip)
        add_edge(acc, dev)
        add_edge(acc, mail)
        add_edge(acc, mob)

    if G.number_of_nodes() == 0:
        return None

    pos = nx.spring_layout(G, seed=42)

    edge_x = []
    edge_y = []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    node_x = []
    node_y = []
    node_text = []
    for n, d in G.nodes(data=True):
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_text.append("{} ({})".format(n, d.get("type")))

    edge_trace = go.Scattergl(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1, color="gray"),
        hoverinfo="none",
    )

    node_trace = go.Scattergl(
        x=node_x,
        y=node_y,
        mode="markers",
        marker=dict(size=10, color="blue"),
        text=node_text,
        hoverinfo="text",
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="Fraud Network Graph",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def autodetect_label_column(df: pd.DataFrame) -> str:
    candidates = ["is_fraud", "fraud_flag", "fraud", "label", "y", "target"]
    cols = [c.lower() for c in df.columns]
    for cand in candidates:
        for c in df.columns:
            if c.lower() == cand:
                return c
    return ""


# ----------------------------
# STEP 0: ABOUT
# ----------------------------
with st.expander("About this app", expanded=True):
    st.write(
        "This application provides an end-to-end LLM-based fraud analytics pipeline:\n"
        "- Upload training data and optional domain instructions\n"
        "- Build a single FAISS RAG index over training rows\n"
        "- Score new transactions with an LLM-based classifier plus anomaly signal\n"
        "- Explore metrics, distributions, and time-series\n"
        "- Visualize an interaction network of accounts, merchants, devices, and more\n"
        "- Ask questions in a fraud-focused chat or a general chat window"
    )

st.markdown("---")

# ----------------------------
# STEP 1: TRAINING
# ----------------------------
st.header("Step 1: Upload training data and train")

col_train, col_instr = st.columns([2, 1])

with col_train:
    train_file = st.file_uploader("Training CSV", type=["csv"])

with col_instr:
    instr_file = st.file_uploader("Optional instructions (TXT)", type=["txt"])

if instr_file is not None:
    raw = instr_file.read()
    instr_file.seek(0)
    try:
        text = raw.decode("utf-8")
    except Exception:
        enc = safe_detect_encoding(raw)
        text = raw.decode(enc, errors="replace")
    ss.instructions = text
    os.makedirs(os.path.dirname(cfg["paths"]["instructions_txt"]), exist_ok=True)
    with open(cfg["paths"]["instructions_txt"], "w", encoding="utf-8") as f:
        f.write(text)
    st.success("Instructions file saved.")

train_btn = st.button("Train model and build FAISS index")

if train_btn:
    if train_file is None:
        st.error("Please upload a training CSV first.")
    else:
        raw = train_file.read()
        train_file.seek(0)
        df_train = safe_load_csv_from_bytes(raw)

        os.makedirs(os.path.dirname(cfg["paths"]["training_csv"]), exist_ok=True)
        df_train.to_csv(cfg["paths"]["training_csv"], index=False)

        df, texts, meta = get_training_df_and_texts()
        build_faiss_index(texts, meta)

        ss.trained = True
        ss.training_preview = df_train.head(6)
        st.success("Training data saved and FAISS index built.")

if ss.training_preview is not None:
    st.subheader("Training data preview (first 6 rows)")
    st.dataframe(ss.training_preview, use_container_width=True)

st.markdown("---")

# ----------------------------
# STEP 2: SCORING
# ----------------------------
st.header("Step 2: Upload test data and score")

if not ss.trained:
    st.info("Complete Step 1 first to unlock scoring.")
else:
    test_file = st.file_uploader("Test CSV", type=["csv"], key="test_csv_loader")

    score_btn = st.button("Run scoring on test data")

    if score_btn:
        if test_file is None:
            st.error("Please upload a test CSV first.")
        else:
            raw = test_file.read()
            test_file.seek(0)
            df_test = safe_load_csv_from_bytes(raw)
            ss.test_df = df_test

            with st.spinner("Scoring with LLM and anomaly model..."):
                ss.scored_df = score_dataframe_with_llm(
                    df_test, instructions=ss.instructions
                )

                # optional metrics if ground truth exists
                label_col = autodetect_label_column(df_test)
                if label_col:
                    try:
                        ss.metrics = compute_metrics(
                            ss.scored_df, label_col=label_col, score_col="hybrid_score"
                        )
                    except Exception:
                        ss.metrics = None
                else:
                    ss.metrics = None

            st.success("Scoring complete.")

    if ss.scored_df is not None:
        st.subheader("Scored test data (showing first 50 rows)")
        st.dataframe(ss.scored_df.head(50), use_container_width=True)

        st.download_button(
            "Download scored CSV",
            data=ss.scored_df.to_csv(index=False).encode("utf-8"),
            file_name="scored_results.csv",
        )

st.markdown("---")

# ----------------------------
# STEP 3: ANALYTICS AND TIME-SERIES
# ----------------------------
st.header("Step 3: Analytics and time-series")

if ss.scored_df is None:
    st.info("You need scored data from Step 2 to view analytics.")
else:
    df = ss.scored_df.copy()

    render_kpis(df)

    st.subheader("Score distribution (hybrid_score)")
    if "hybrid_score" in df.columns:
        fig_hist = go.Figure(data=[go.Histogram(x=df["hybrid_score"])])
        fig_hist.update_layout(
            xaxis_title="Hybrid score", yaxis_title="Count", bargap=0.1
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("Column 'hybrid_score' not found in scored data.")

    # Simple time series if a time column exists
    time_col = ""
    for cand in ["timestamp", "tx_datetime", "transaction_time", "date"]:
        for c in df.columns:
            if c.lower() == cand:
                time_col = c
                break
        if time_col:
            break

    if time_col:
        st.subheader("Time-series of transaction count and fraud rate")
        try:
            ts = pd.to_datetime(df[time_col], errors="coerce")
            df_ts = df.copy()
            df_ts["__date__"] = ts.dt.date
            daily = df_ts.groupby("__date__").agg(
                count=("hybrid_score", "count"),
                fraud_rate=("llm_label", "mean"),
            )
            daily = daily.reset_index().sort_values("__date__")

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Bar(
                    x=daily["__date__"],
                    y=daily["count"],
                    name="Transaction count",
                    yaxis="y1",
                )
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=daily["__date__"],
                    y=daily["fraud_rate"],
                    name="Fraud rate",
                    yaxis="y2",
                )
            )
            fig_ts.update_layout(
                xaxis=dict(title="Date"),
                yaxis=dict(title="Count", side="left"),
                yaxis2=dict(
                    title="Fraud rate",
                    overlaying="y",
                    side="right",
                    rangemode="tozero",
                ),
                legend=dict(orientation="h"),
            )
            st.plotly_chart(fig_ts, use_container_width=True)
        except Exception:
            st.info("Could not parse time column for time-series.")
    else:
        st.info(
            "No obvious timestamp column found (looked for 'timestamp', 'tx_datetime', 'transaction_time', 'date')."
        )

    # PDF report download
    st.subheader("Download summary report")
    pdf_bytes = build_pdf_report(df, metrics=ss.metrics)
    st.download_button(
        "Download Fraud Summary PDF",
        data=pdf_bytes,
        file_name="fraud_summary.pdf",
        mime="application/pdf",
    )

st.markdown("---")

# ----------------------------
# STEP 4: NETWORK GRAPH
# ----------------------------
st.header("Step 4: Fraud network graph")

if ss.scored_df is None:
    st.info("You need scored data from Step 2 to build the network graph.")
else:
    df_graph = ss.scored_df.copy()
    fig_graph = build_graph(df_graph)
    if fig_graph is None:
        st.info(
            "Could not build graph because required columns like account_id, merchant_id, etc. were not present."
        )
    else:
        st.plotly_chart(fig_graph, use_container_width=True)

st.markdown("---")

# ----------------------------
# STEP 5: FRAUD ANALYSIS CHAT (DATA + RAG AWARE)
# ----------------------------
st.header("Step 5: Fraud analysis chat (data and RAG aware)")

if (
    ss.scored_df is None
    and ss.test_df is None
    and load_training_df_from_disk() is None
):
    st.info("You need at least some training, test, or scored data to ask fraud questions.")
else:
    st.markdown("Chat history:")
    for msg in ss.fraud_chat_history:
        st.markdown("**{}:** {}".format(msg["role"], msg["content"]))

    fraud_q = st.text_input(
        "Ask about fraud patterns, risky merchants/accounts/devices, or suspicious clusters."
    )

    if st.button("Ask fraud assistant"):
        if fraud_q.strip():
            # 1) RAG: query FAISS index using the question
            rag_rows: List[dict] = []
            try:
                rag_rows = query_index(fraud_q, k=30)
            except Exception:
                rag_rows = []

            # 2) Fallback to raw data if no RAG results
            frames = []
            if rag_rows:
                df_rag = pd.DataFrame(rag_rows)
                frames.append(df_rag)
            tr = load_training_df_from_disk()
            if tr is not None:
                frames.append(tr)
            if ss.test_df is not None:
                frames.append(ss.test_df)
            if ss.scored_df is not None:
                frames.append(ss.scored_df)

            if frames:
                big = pd.concat(frames, axis=0, ignore_index=True)
                if "hybrid_score" in big.columns:
                    big = big.sort_values("hybrid_score", ascending=False)
                context_csv = big.head(60).to_csv(index=False)
            else:
                context_csv = ""

            ss.fraud_chat_history.append({"role": "user", "content": fraud_q})
            answer = llm_chat_about_results(context_csv, fraud_q)
            ss.fraud_chat_history.append({"role": "assistant", "content": answer})
            st.experimental_rerun()

st.markdown("---")

# ----------------------------
# STEP 6: GENERAL CHAT
# ----------------------------
st.header("Step 6: General LLM chat (not limited to dataset)")

for msg in ss.general_chat_history:
    st.markdown("**{}:** {}".format(msg["role"], msg["content"]))

general_q = st.text_input("Ask anything (general question, not limited to fraud):")

if st.button("Ask general assistant"):
    if general_q.strip():
        ss.general_chat_history.append({"role": "user", "content": general_q})
        ans = llm_chat_about_results("", general_q)
        ss.general_chat_history.append({"role": "assistant", "content": ans})
        st.experimental_rerun()