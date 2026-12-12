"""Streamlit entry point. Run with ml-autopsy serve or streamlit run ui/app.py."""

import sys
from base64 import b64encode
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit Cloud starts from ui/app.py without installing the local package.
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.audit import OUTCOMES, Audit, audit
from engine.ingest import Inputs, demo_inputs, load_inputs
from engine.report import json_report, markdown, metric_table
from engine.validate import ValidationError
from ui.visuals import overview

st.set_page_config(page_title="Model Autopsy", page_icon=":material/grid_view:", layout="wide")

STYLE = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1184px; padding: 4.3rem 2rem 3rem;}
.ma-brand {display:flex; align-items:center; gap:14px; line-height:1.1;}
.ma-icon {display:grid; grid-template-columns: repeat(3,9px); gap:3px; padding:10px;
          border-radius:14px; background:#101f36;}
.ma-icon b {height:9px; border-radius:2px; background:#506583;}
.ma-icon b:nth-child(2),.ma-icon b:nth-child(6) {background:#65e8bc;}
.ma-icon b:nth-child(5) {background:#ffab7e;}
.ma-wordmark {font-size:1.75rem; letter-spacing:-.06rem; font-weight:750;}
.ma-source {font-size:.92rem; margin-top:6px; opacity:.8; line-height:1.4;}
.ma-chart img {width:100%; display:block;}
.ma-chart .ma-small {display:none;}
@media (max-width:750px) {
 [data-testid="stMainBlockContainer"] {padding:4rem 1rem;}
 .ma-chart .ma-small {display:block;}
 .ma-chart .ma-wide {display:none;}
}
</style>
"""


def reset_controls():
    st.session_state.threshold = 0.50
    st.session_state.support = 10
    st.session_state.pop("last_audit", None)


def switch_data(inputs: Inputs):
    st.session_state.inputs = inputs
    reset_controls()
    st.rerun()


@st.dialog("Start an audit", width="large")
def upload():
    st.write(
        "Use the same row order in each CSV. Include a unique `row_id` in every file to verify alignment."
    )
    st.caption(
        "Use 0 and 1 for labels. Supply y_true in any file. Class 1 probabilities in y_score "
        "take precedence over y_pred. Files are sent to the Streamlit server. Run locally for private data."
    )
    with st.form("files"):
        left, right = st.columns(2)
        with left:
            data = st.file_uploader("Features", type="csv", max_upload_size=10)
            labels = st.file_uploader("Labels (optional)", type="csv", max_upload_size=10)
        with right:
            baseline = st.file_uploader("Model A predictions", type="csv", max_upload_size=10)
            challenger = st.file_uploader("Model B predictions (optional)", type="csv", max_upload_size=10)
        submit = st.form_submit_button("Run audit", type="primary")
    if submit:
        if data is None or baseline is None:
            st.warning("Choose a feature file and predictions for model A.")
        else:
            try:
                inputs = load_inputs(data, baseline, labels, challenger)
            except ValidationError as exc:
                st.error(str(exc))
            else:
                switch_data(inputs)
    if st.button("Use the Adult example"):
        switch_data(demo_inputs())


def header(inputs):
    left, right = st.columns([5, 1], vertical_alignment="center")
    source = (
        "Adult income · Five-fold held-out predictions"
        if inputs.demo
        else "Uploaded data · Binary classification"
    )
    with left:
        st.html(f"""
        <div class="ma-brand">
          <div class="ma-icon" aria-hidden="true">{"<b></b>" * 9}</div>
          <div><div class="ma-wordmark" role="heading" aria-level="1">Model Autopsy</div>
          <div class="ma-source">{source}</div></div>
        </div>""")
    with right:
        if st.button("Load CSVs", icon=":material/upload:", width="stretch"):
            upload()


def render_overview(result: Audit):
    def image(narrow):
        svg = overview(result, narrow=narrow)
        encoded = b64encode(svg.encode()).decode()
        css = "ma-small" if narrow else "ma-wide"
        alt = " · ".join(f"{k} {v}" for k, v in result.counts.items())
        if not alt:
            alt = f"{result.models[0]['errors']} errors across {len(result.rows)} rows"
        return f'<img class="{css}" alt="{alt}" src="data:image/svg+xml;base64,{encoded}">'

    st.html(f'<div class="ma-chart">{image(False)}{image(True)}</div>')
    if result.inputs.demo:
        st.caption(
            "A is logistic regression. B is a random forest. Class 1 means income above $50K. "
            "Changes are in percentage points. This small sample is for exploring errors."
        )
    elif result.inputs.alignment == "row order":
        st.warning("Matched by position only. Verify the order or include row_id in each file.")
    else:
        st.caption(f"Matched by {result.inputs.alignment}. Rows appear in the original input order.")


def controls(inputs):
    scored = sum("y_score" in m for m in inputs.models)
    left, center, right = st.columns([3, 1.3, 1], vertical_alignment="center")
    with left:
        if scored:
            label = (
                "Decision threshold"
                if scored == len(inputs.models)
                else "Decision threshold · scored model only"
            )
            st.slider(
                label,
                0.0,
                1.0,
                step=0.01,
                key="threshold",
                help="Scores at or above the cutoff predict 1. This overrides any supplied y_pred.",
            )
        else:
            st.caption("Using the supplied class labels. Upload y_score to explore thresholds.")
    with center:
        st.number_input("Minimum group size", min_value=1, step=1, key="support")
    with right:
        st.button("Reset", icon=":material/restart_alt:", on_click=reset_controls, width="stretch")


def cases(result):
    paired = bool(result.counts)
    column = "Outcome" if paired else "A result"
    options = (["Changed", *OUTCOMES] if paired else ["Errors", "FP", "FN", "TP", "TN"]) + ["All"]
    selected = (
        st.segmented_control(
            "Filter rows", options, default=options[0], key="case_filter", label_visibility="collapsed"
        )
        or "All"
    )
    rows = result.rows
    if selected == "Changed":
        rows = rows[rows[column].isin(OUTCOMES[:2])]
    elif selected == "Errors":
        rows = rows[rows[column].isin(["FP", "FN"])]
    elif selected != "All":
        rows = rows[rows[column] == selected]
    if rows.empty:
        st.info("No rows match this filter at the current threshold.")
        return
    if paired:
        rows = rows[["Row", "Outcome", *[c for c in rows if c not in ("Row", "Outcome")]]]
    st.caption(
        f"{len(rows):,} of {len(result.rows):,} rows · Select a row to inspect its features. "
        "FP means false positive and FN means false negative."
    )
    selection = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height="auto",
        on_select="rerun",
        selection_mode="single-row",
        key="case_rows",
    )
    if selection.selection.rows:
        pos = selection.selection.rows[0]
        if pos < len(rows):
            inspect_row(result, rows.index[pos])
    st.download_button(
        "Download filtered rows",
        rows.to_csv(index=False),
        "cases.csv",
        "text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def inspect_row(result, index):
    from engine.drilldown import find_nearest_neighbors

    data = result.inputs.data
    st.write(f"**Input row {index + 1}**")
    st.dataframe(data.loc[[index]], hide_index=True, width="stretch")
    neighbors = find_nearest_neighbors(data, index, result.inputs.features, k=3)
    if neighbors:
        st.caption("Nearest rows by standardized numeric features. Missing values are filled with zero.")
        indices = [item["index"] for item in neighbors]
        st.dataframe(result.rows.loc[indices], hide_index=True, width="stretch")


def groups(result):
    from engine.slicing import get_slice_subset

    slices = result.models[0]["slices"]
    if not slices:
        st.info("No eligible groups. Try lowering the minimum size or adding feature columns.")
        return
    if result.changes:
        st.caption(
            "Largest absolute shifts first. A positive change means more errors for B. "
            "Each value compares the same group at the current cutoff."
        )
        table = pd.DataFrame(
            [
                {
                    "Group": s["rule"],
                    "Rows": s["support"],
                    "A errors": s["errors_a"],
                    "B errors": s["errors_b"],
                    "Error rate change": f"{100 * s['delta']:+.1f} pp",
                }
                for s in result.changes
            ]
        )
        by_rule = {s["rule"]: s for s in slices}
        ordered = [by_rule[item["rule"]] for item in result.changes]
    else:
        st.caption("Lift is the group error rate divided by the overall error rate.")
        table = pd.DataFrame(
            [
                {
                    "Group": s["rule"],
                    "Rows": s["support"],
                    "Errors": s["error_count"],
                    "Error rate": f"{s['error_rate']:.1%}",
                    "Lift": f"{s['lift']:.2f}×",
                }
                for s in slices
            ]
        )
        ordered = slices
    selected = st.dataframe(
        table,
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        width="stretch",
        key="group_rows",
    )
    st.caption(
        "Select a group to inspect rows. Numeric features use quantile bins. "
        "Groups overlap and small samples can exaggerate differences."
    )
    if selected.selection.rows and selected.selection.rows[0] < len(ordered):
        s = ordered[selected.selection.rows[0]]
        subset = get_slice_subset(result.tables[0], s["feature"], s["value"])
        st.dataframe(result.rows.loc[subset.index], hide_index=True, width="stretch")


def diagnostics(result):
    st.dataframe(metric_table(result.models), hide_index=True, width="stretch")
    st.caption(
        "Positive class 1 · Undefined precision, recall and F1 are shown as zero. "
        "Calibration uses ten equal-width bins. High confidence means at least 80% "
        "probability assigned to the selected class."
    )
    i = 0
    if result.counts:
        choice = st.radio("Inspect predictions", result.inputs.names, horizontal=True)
        i = result.inputs.names.index(choice)
    table = result.tables[i]
    features = result.inputs.features
    if "y_score" in table:
        from engine.blindspots import identify_confident_wrong

        wrong = identify_confident_wrong(table)
        st.write(f"**{len(wrong)} high-confidence errors**")
        if len(wrong):
            st.dataframe(result.rows.loc[wrong.index], hide_index=True, width="stretch")
        with st.expander("Calibration by score range"):
            bins = result.models[i]["metrics"]["calibration"]["bins"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Score range": f"{b['bin_lower']:.1f} to {b['bin_upper']:.1f}",
                            "Rows": b["count"],
                            "Mean predicted": b["mean_predicted"],
                            "Observed positive rate": b["mean_actual"],
                        }
                        for b in bins
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
    if result.models[i]["clusters"]:
        st.subheader("Error clusters")
        st.caption(
            "K-means uses scaled numbers and one-hot categories. The plot projects errors onto "
            "two principal components. Nearby points can differ in the full feature space."
        )
        profiles = result.models[i]["clusters"]
        points = result.projections[i]
        st.scatter_chart(points, x="PC 1", y="PC 2", color="Cluster", height=250)
        group_id = st.selectbox("Inspect cluster", [p["cluster_id"] for p in profiles])
        st.dataframe(
            result.rows.loc[points.index[points["Cluster"] == str(group_id)]],
            hide_index=True,
            width="stretch",
        )
    if features and table["is_error"].nunique() > 1:
        with st.expander("Which features help predict mistakes?"):
            st.caption(
                "This exploratory logistic regression predicts whether a row was misclassified. "
                "Importance is the in-sample drop in proxy accuracy after shuffling one feature. "
                "It cannot establish a cause or explain the original classifier’s decisions."
            )
            if st.button("Fit error model"):
                from engine.attribution import error_importance

                st.dataframe(error_importance(table, features), hide_index=True, width="stretch")


def export(result):
    st.subheader("Take the audit with you")
    st.write(
        "The report includes the current threshold, metrics, group sizes and error clusters. "
        "Review group names and values for sensitive information before sharing."
    )
    left, center, right = st.columns(3)
    report = markdown(result)
    with left:
        st.download_button(
            "Markdown report",
            report,
            "report.md",
            "text/markdown",
            icon=":material/download:",
            type="primary",
            width="stretch",
            on_click="ignore",
        )
    with center:
        st.download_button(
            "JSON report",
            json_report(result),
            "report.json",
            "application/json",
            icon=":material/download:",
            width="stretch",
            on_click="ignore",
        )
    with right:
        st.download_button(
            "All predictions",
            result.rows.to_csv(index=False),
            "predictions.csv",
            "text/csv",
            icon=":material/download:",
            width="stretch",
            on_click="ignore",
        )
    st.code(report, language="markdown")


def main():
    st.html(STYLE)
    if "inputs" not in st.session_state:
        st.session_state.inputs = demo_inputs()
        reset_controls()
    inputs = st.session_state.inputs
    header(inputs)
    panel = st.container()
    controls(inputs)
    cutoff = st.session_state.get("threshold", 0.5)
    support = st.session_state.support
    result = st.session_state.get("last_audit")
    if result is None or result.threshold != cutoff or result.min_support != support:
        result = audit(inputs, cutoff, support)
        st.session_state.last_audit = result
    with panel:
        render_overview(result)
    views = {"Cases": cases, "Groups": groups, "Diagnostics": diagnostics, "Export": export}
    tabs = st.tabs(list(views), key="view", on_change="rerun")
    for tab, render in zip(tabs, views.values()):
        if tab.open:
            with tab:
                render(result)


main()
