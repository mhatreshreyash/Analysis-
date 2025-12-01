# app.py
"""
Streamlit Scientific / Criteria Analysis App
- Upload a CSV or the app will attempt to load a server-side CSV (useful during local testing)
- Inspect data, run summary statistics, visualize, build criteria and score rows
- Export results as CSV
Deployable on share.streamlit.io (Streamlit Cloud)
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import io
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Tuple, Dict

st.set_page_config(page_title="Data Analyzer (Criteria + UX)", layout="wide", page_icon="📊")

# ---------- Helper functions ----------
@st.cache_data
def load_csv_from_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data
def infer_datetime_columns(df: pd.DataFrame) -> list:
    dt_cols = []
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.datetime64):
            dt_cols.append(c)
        else:
            # try to parse a sample to avoid heavy conversion on large files
            try:
                sample = df[c].dropna().astype(str).head(50)
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().sum() / max(1, len(sample)) > 0.5:
                    dt_cols.append(c)
            except Exception:
                pass
    return dt_cols

def get_numeric_and_categorical(df: pd.DataFrame) -> Tuple[list, list]:
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric, categorical

def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    desc = df.describe(include='all').T
    desc['missing'] = df.isna().sum()
    return desc

def apply_criteria(df: pd.DataFrame, criteria: Dict) -> pd.DataFrame:
    """
    criteria: dict of column -> dict {op: '>=', value: 10, weight: 1}
    returns df with new columns: 'criteria_pass', 'criteria_score'
    """
    df = df.copy()
    total_weight = sum((c.get("weight", 1) for c in criteria.values())) or 1
    pass_flags = []
    scores = []
    for idx, row in df.iterrows():
        score = 0.0
        passes = []
        for col, rule in criteria.items():
            op = rule.get("op")
            val = rule.get("value")
            weight = float(rule.get("weight", 1))
            try:
                cell = row[col]
                ok = False
                # handle nan
                if pd.isna(cell):
                    ok = False
                else:
                    if op == ">=":
                        ok = cell >= val
                    elif op == "<=":
                        ok = cell <= val
                    elif op == ">":
                        ok = cell > val
                    elif op == "<":
                        ok = cell < val
                    elif op == "==":
                        ok = cell == val
                    elif op == "!=":
                        ok = cell != val
                    elif op == "in":
                        ok = str(cell) in str(val)
                    else:
                        ok = False
                passes.append(bool(ok))
                if ok:
                    score += weight
            except Exception:
                passes.append(False)
        pass_flags.append(all(passes) if len(passes)>0 else False)
        scores.append(score / total_weight if total_weight else 0.0)
    df["criteria_pass"] = pass_flags
    df["criteria_score"] = scores
    return df

def styled_df_download_link(df: pd.DataFrame, filename: str = "results.csv"):
    towrite = io.BytesIO()
    df.to_csv(towrite, index=False)
    towrite.seek(0)
    return towrite

# ---------- UI ----------
st.title("📊 Data Analyzer — Criteria-based Analysis")
st.markdown("""
Upload a CSV file (or use the optional server-side file during testing).  
This app helps you inspect your data, design criteria (thresholds/weights), score rows, visualize patterns and export results.
""")

# Sidebar: data input and options
with st.sidebar:
    st.header("1) Data")
    upload = st.file_uploader("Upload CSV file", type=["csv"], accept_multiple_files=False)
    # Optional: attempt to load a known server-side file (useful in local testing; remove if not desired)
    SERVER_CSV_PATH = "/mnt/data/a66b132d-99f8-4c30-bd08-e2832d500be5.csv"  # <-- will exist only in this environment
    use_server_file = False
    if os.path.exists(SERVER_CSV_PATH):
        use_server_file = st.checkbox("Use server-side uploaded CSV (testing)", value=True)
    if use_server_file and not upload:
        df = load_csv_from_path(SERVER_CSV_PATH)
        st.success("Loaded server-side CSV")
    elif upload:
        try:
            df = pd.read_csv(upload)
            st.success("Uploaded CSV loaded")
        except Exception as e:
            st.error(f"Failed to read uploaded CSV: {e}")
            df = pd.DataFrame()
    else:
        st.info("Upload a CSV to begin or enable server-side testing file.")
        df = pd.DataFrame()

    st.markdown("---")
    st.header("2) Quick settings")
    max_rows_preview = st.number_input("Rows to preview (page size)", min_value=5, max_value=1000, value=25, step=5)
    enable_time_parse = st.checkbox("Try to auto-parse datetimes", value=True)
    st.markdown("---")
    st.caption("Tip: if your CSV is large (>50k rows), consider sampling or filtering early.")

# If df empty, stop further UI
if df.empty:
    st.warning("No data loaded yet — upload a CSV on the left to continue.")
    st.stop()

# Data type conversions
if enable_time_parse:
    # Try to convert obvious datetime columns
    dt_cols = infer_datetime_columns(df)
    for c in dt_cols:
        try:
            df[c] = pd.to_datetime(df[c], errors="coerce")
        except Exception:
            pass

numeric_cols, categorical_cols = get_numeric_and_categorical(df)

# Top row info
st.subheader("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Numeric cols", len(numeric_cols))
c4.metric("Categorical cols", len(categorical_cols))

# Preview & Data types
with st.expander("🔎 Data preview and types", expanded=True):
    st.markdown("Preview (first rows). Use the filters below to slice the dataset.")
    st.dataframe(df.head(max_rows_preview))
    st.markdown("Column types:")
    types_df = pd.DataFrame({"column": df.columns, "dtype": [str(df[c].dtype) for c in df.columns]})
    st.table(types_df)

# Summary stats
with st.expander("📈 Summary statistics", expanded=False):
    st.markdown("Descriptive stats with missing counts")
    st.dataframe(summary_table(df))

# Missing value report
with st.expander("⚠️ Missing values report", expanded=False):
    miss = df.isna().sum().sort_values(ascending=False)
    miss_percent = (miss / len(df) * 100).round(2)
    miss_report = pd.DataFrame({"missing_count": miss, "missing_percent": miss_percent})
    st.dataframe(miss_report[miss_report.missing_count > 0])

# ---------- Criteria builder ----------
st.sidebar.markdown("---")
st.sidebar.header("3) Criteria Builder (for scoring)")

criteria = {}
st.sidebar.markdown("Create rules: choose a column, operator and value, and give it a weight.")
num_rule_slots = st.sidebar.number_input("Number of rules to configure", min_value=1, max_value=10, value=3, step=1)

for i in range(num_rule_slots):
    st.sidebar.markdown(f"**Rule {i+1}**")
    col = st.sidebar.selectbox(f"Column (rule {i+1})", options=["(none)"] + df.columns.tolist(), key=f"col_{i}")
    if col and col != "(none)":
        # suggest operator type based on dtype
        if col in numeric_cols:
            op = st.sidebar.selectbox(f"Operator (rule {i+1})", options=[">=", "<=", ">", "<", "==", "!="], key=f"op_{i}")
            val = st.sidebar.number_input(f"Value (rule {i+1})", value=0.0, key=f"val_{i}", format="%.6g")
        else:
            op = st.sidebar.selectbox(f"Operator (rule {i+1})", options=["==", "!=", "in"], key=f"op_{i}")
            val = st.sidebar.text_input(f"Value (rule {i+1})", value="", key=f"val_{i}")
        weight = st.sidebar.number_input(f"Weight (rule {i+1})", min_value=0.0, value=1.0, key=f"weight_{i}", format="%.2f")
        # convert val to numeric if numeric column
        if col in numeric_cols:
            criteria[col] = {"op": op, "value": float(val), "weight": float(weight)}
        else:
            criteria[col] = {"op": op, "value": val, "weight": float(weight)}
    else:
        # empty rule
        pass

st.sidebar.markdown("---")
if st.sidebar.button("Apply criteria and score dataset"):
    df_scored = apply_criteria(df, criteria)
    st.success("Criteria applied — results available below.")
else:
    df_scored = None

# ---------- Main analysis area ----------
st.subheader("Analysis & Visualizations")

# Interactive filter builder (simple)
with st.expander("🔧 Interactive filters (slice data)"):
    st.write("Add column-based filters to slice the dataset before visualization.")
    filters = {}
    for col in st.multiselect("Choose columns to filter", options=df.columns.tolist(), default=[]):
        if col in numeric_cols:
            lo, hi = st.slider(f"Range for {col}", float(df[col].min(skipna=True)), float(df[col].max(skipna=True)), (float(df[col].min(skipna=True)), float(df[col].max(skipna=True))), key=f"f_{col}")
            filters[col] = ("range", lo, hi)
        else:
            vals = st.multiselect(f"Select values for {col}", options=pd.Series(df[col].dropna().unique()).astype(str).tolist(), key=f"f2_{col}")
            filters[col] = ("in", vals)
    # Apply filters
    df_view = df.copy()
    for col, rule in filters.items():
        if rule[0] == "range":
            df_view = df_view[df_view[col].between(rule[1], rule[2])]
        elif rule[0] == "in":
            if len(rule[1])>0:
                df_view = df_view[df_view[col].astype(str).isin(rule[1])]
st.markdown(f"Filtered rows: **{len(df_view)}** (after filters)")

# Column selector for visualization
vis_col = st.selectbox("Choose a column to visualize (primary)", options=df.columns.tolist())
secondary_col = st.selectbox("Optional column (for color/compare)", options=["(none)"] + df.columns.tolist())

# Visual: histogram / boxplot / scatter
vis_type = st.radio("Plot type", options=["Histogram / Distribution", "Boxplot", "Scatter (X vs Y)"])
if vis_type == "Histogram / Distribution":
    if vis_col in numeric_cols:
        fig = px.histogram(df_view, x=vis_col, nbins=40, marginal="box", title=f"Distribution of {vis_col}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        counts = df_view[vis_col].value_counts().reset_index().rename(columns={"index": vis_col, vis_col: "count"})
        fig = px.bar(counts, x=vis_col, y="count", title=f"Counts for {vis_col}")
        st.plotly_chart(fig, use_container_width=True)
elif vis_type == "Boxplot":
    if vis_col in numeric_cols:
        fig = px.box(df_view, y=vis_col, points="all", title=f"Boxplot of {vis_col}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Boxplot requires numeric column.")
elif vis_type == "Scatter (X vs Y)":
    x_col = st.selectbox("X column", options=numeric_cols or df.columns.tolist(), index=0)
    y_col = st.selectbox("Y column", options=numeric_cols or df.columns.tolist(), index=min(1, len(numeric_cols)-1 if numeric_cols else 0))
    if x_col and y_col:
        fig = px.scatter(df_view, x=x_col, y=y_col, color=secondary_col if secondary_col!="(none)" else None, trendline="ols")
        st.plotly_chart(fig, use_container_width=True)

# Correlation heatmap for numeric columns
with st.expander("🔗 Correlation heatmap (numeric columns)"):
    if len(numeric_cols) >= 2:
        corr = df_view[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation matrix")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Need at least two numeric columns for correlation.")

# Time-series plotting (if datetime present)
dt_candidates = [c for c in df.columns if np.issubdtype(df[c].dtype, np.datetime64)]
if dt_candidates:
    with st.expander("⏱️ Time-series (detected datetime columns)"):
        date_col = st.selectbox("Choose datetime column", options=dt_candidates)
        val_col = st.selectbox("Value column (numeric)", options=numeric_cols)
        if st.button("Plot time series"):
            ts = df_view[[date_col, val_col]].dropna().sort_values(date_col)
            fig = px.line(ts, x=date_col, y=val_col, title=f"{val_col} over {date_col}")
            st.plotly_chart(fig, use_container_width=True)

# If criteria applied, show scored preview and download
if df_scored is not None:
    st.subheader("✅ Criteria results")
    st.markdown("Preview of scored dataset (first rows). You can download the full scored dataset.")
    st.dataframe(df_scored.head(max_rows_preview))
    towrite = styled_df_download_link(df_scored)
    st.download_button(label="📥 Download scored CSV", data=towrite, file_name="scored_results.csv", mime="text/csv")

# Data explorer: allow sorting and exporting a filtered slice
with st.expander("🔎 Explorer & export"):
    st.markdown("Sort, pick columns and export the current slice")
    cols = st.multiselect("Columns to show", options=list(df_view.columns), default=list(df_view.columns)[:min(8, df_view.shape[1])])
    sort_by = st.selectbox("Sort by (optional)", options=["(none)"] + list(df_view.columns))
    ascending = st.checkbox("Ascending sort", value=False)
    df_export = df_view[cols].copy() if cols else df_view.copy()
    if sort_by != "(none)":
        df_export = df_export.sort_values(by=sort_by, ascending=ascending)
    st.dataframe(df_export.head(max_rows_preview))
    towrite2 = io.BytesIO()
    df_export.to_csv(towrite2, index=False)
    towrite2.seek(0)
    st.download_button("📥 Download current slice (CSV)", data=towrite2, file_name="slice_export.csv", mime="text/csv")

st.markdown("---")
st.caption("Made with ❤️ — push this repo to GitHub and use share.streamlit.io to deploy. For large datasets, prefer sampling or backend DB integration.")
