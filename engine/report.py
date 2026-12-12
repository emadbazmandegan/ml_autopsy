"""Portable Markdown and strict JSON for both single and paired audits."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from engine.audit import Audit


def _cell(value):
    """Keep user-supplied feature names and values inside a Markdown table cell."""
    text = " ".join(str(value).splitlines())
    return re.sub(r"([\\|\[\]`*])", r"\\\1", text).replace("<", "&lt;")


def metric_table(models):
    table = {}
    for model in models:
        m = model["metrics"]
        cm = m["confusion_matrix"]
        column = {
            "Accuracy": f"{m['accuracy']:.1%}",
            "Precision": f"{m['precision']:.1%}",
            "Recall": f"{m['recall']:.1%}",
            "F1": f"{m['f1']:.3f}",
            "Errors": str(model["errors"]),
            "False positives": str(cm["fp"]),
            "False negatives": str(cm["fn"]),
            "True positives": str(cm["tp"]),
            "True negatives": str(cm["tn"]),
        }
        if any(entry["uses_scores"] for entry in models):
            for key, name in (
                ("roc_auc", "ROC AUC"),
                ("pr_auc", "Average precision"),
                ("ece", "Calibration error"),
            ):
                column[name] = f"{m[key]:.3f}" if m.get(key) is not None else "—"
            cw = m.get("confident_wrong")
            column["High-confidence errors"] = (
                f"{cw['confident_wrong_count']} / {cw['confident_count']}" if cw else "—"
            )
        table[model["name"]] = column
    return pd.DataFrame(table).rename_axis("Metric").reset_index()


def _table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(value) for value in row) + " |"

    return "\n".join([line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *map(line, rows)])


def generate_slices_section(slices_df, top_n=10):
    if slices_df.empty:
        return "## Top Failure Slices\n\nNo groups matched the minimum size."
    rows = [
        (
            row.get("rank", i),
            _cell(row["rule"]),
            row["support"],
            f"{row['error_rate']:.1%}",
            f"{row['lift']:.2f}×",
        )
        for i, row in enumerate(slices_df.head(top_n).to_dict("records"), start=1)
    ]
    return "## Top Failure Slices\n\n" + _table(["Rank", "Slice", "Support", "Error Rate", "Lift"], rows)


def generate_clusters_section(profiles):
    if not profiles:
        return "## Error Clusters\n\nNo error clusters to display."
    return "## Error Clusters\n\n" + _table(
        ["Group", "Errors", "Share of errors", "Most common error"],
        [
            (f"Cluster {p['cluster_id']}", p["size"], f"{p['size_pct']:.1%}", p["dominant_error"])
            for p in profiles
        ],
    )


def markdown(result: Audit) -> str:
    models = result.models
    parts = ["# Model Autopsy Report", "## Executive Summary"]
    if result.inputs.demo:
        parts.append(
            "**Adult income sample** · Five shared stratified folds. Each score comes from a "
            "model trained on the other four folds. Positive means income above $50K. "
            "This small example illustrates a workflow and cannot establish model superiority."
        )
    parts.append(
        f"**{len(result.rows):,} rows** · Alignment by {_cell(result.inputs.alignment)} · "
        f"Minimum group size of {result.min_support:,}"
    )
    if result.counts:
        counts = result.counts
        parts.append(
            f"Moving from {models[0]['name']} to {models[1]['name']} fixed "
            f"**{counts['Fixed']}** errors and introduced **{counts['Regressed']}**. "
            f"Both were wrong on {counts['Both wrong']} rows and correct on {counts['Both correct']}."
        )
    for model in models:
        rule = (
            f"class 1 when `y_score ≥ {result.threshold:g}`"
            if model["uses_scores"]
            else "supplied class labels"
        )
        parts.append(f"**{model['name']}** uses {rule}.")
    metrics = metric_table(models)
    parts.append(_table(metrics.columns, metrics.itertuples(index=False, name=None)))
    parts.append(
        "Precision, recall and F1 use class 1 and return zero for a zero denominator. "
        "A dash marks an unavailable metric."
    )
    if any(m["uses_scores"] for m in models):
        parts.append(
            "High-confidence errors count mistakes among predictions with at least 80% "
            "probability assigned to the chosen class. Calibration error uses ten equal-width bins."
        )
    parts.extend(
        [
            "## Where the errors occur",
            "Groups can overlap. Lift divides the group error rate by the model’s overall error rate. "
            "Small groups can change sharply with a single example. Verify patterns on independent data.",
        ]
    )
    if result.changes:
        parts.append("### Largest changes in error rate")
        parts.append(
            "Positive values mean more errors for the second model. Changes are in percentage points."
        )
        parts.append(
            _table(
                ["Group", "Rows", "A errors", "B errors", "Change"],
                [
                    (
                        _cell(s["rule"]),
                        s["support"],
                        s["errors_a"],
                        s["errors_b"],
                        f"{100 * s['delta']:+.1f} pp",
                    )
                    for s in result.changes[:8]
                ],
            )
        )
    for model in models:
        parts.append("### " + model["name"])
        groups = [s for s in model["slices"] if s["error_count"]]
        if groups:
            parts.append(generate_slices_section(pd.DataFrame(groups), 5).split("\n\n", 1)[1])
        else:
            parts.append("No errors in groups meeting the minimum size.")
        if model["clusters"]:
            parts.append(
                "K-means groups of misclassified rows. FP means false positive and FN means false negative."
            )
            parts.append(generate_clusters_section(model["clusters"]).split("\n\n", 1)[1])
    return "\n\n".join(parts) + "\n"


def json_report(result: Audit):
    return json.dumps(result.summary(), allow_nan=False, indent=2, ensure_ascii=False) + "\n"


def generate_results_index(run_id, output_dir, artifacts):
    directory = Path(output_dir)
    files = {}
    for name, value in artifacts.items():
        if value and Path(value).is_file():
            path = Path(value)
            relative = path.relative_to(directory) if path.is_relative_to(directory) else path
            files[name] = {"path": str(relative), "filename": path.name, "size_bytes": path.stat().st_size}
    return {"run_id": run_id, "generated_at": datetime.now(timezone.utc).isoformat(), "artifacts": files}


def write_bundle(result: Audit, output_dir: Path, fmt="both", run_id=None):
    """Index only the artifacts produced by this invocation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    if fmt in ("both", "markdown"):
        files["report"] = output_dir / "report.md"
        files["report"].write_text(markdown(result), encoding="utf-8")
    if fmt in ("both", "json"):
        files["metrics"] = output_dir / "report.json"
        files["metrics"].write_text(json_report(result), encoding="utf-8")
    index = generate_results_index(run_id or uuid4().hex, output_dir, files)
    (output_dir / "results_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return files


# Preserve the original Python report API for callers with precomputed summaries.
def generate_executive_summary(metrics, error_rate, total_samples):
    rows = [
        (_cell(key), f"{value:.3f}") for key, value in metrics.items() if isinstance(value, (int, float))
    ]
    return f"## Executive Summary\n\n{total_samples:,} rows · {error_rate:.1%} error rate\n\n" + _table(
        ["Metric", "Value"], rows
    )


def generate_attribution_section(global_importance, delta):
    rows = [
        (_cell(row.feature), f"{row.importance_mean:.4f}")
        for row in global_importance.head(10).itertuples()
    ]
    return "## Feature Attribution\n\n" + _table(["Feature", "Surrogate permutation importance"], rows)


def generate_recommendations(slices_df, divergence_df, profiles):
    if slices_df.empty:
        return "## Recommendations\n\nNo significant failure slices detected by the configured filters."
    return (
        "## Recommendations\n\nReview examples in "
        + _cell(slices_df.iloc[0]["rule"])
        + " and verify the pattern on an independent sample."
    )


def generate_report(
    run_id,
    metrics,
    slices_df=None,
    profiles=None,
    global_importance=None,
    delta=None,
    divergence_df=None,
    total_samples=0,
    error_count=0,
):
    parts = [
        "# Model Autopsy Report",
        f"Run {_cell(run_id)}",
        generate_executive_summary(
            metrics, error_count / total_samples if total_samples else 0, total_samples
        ),
    ]
    if slices_df is not None:
        parts.append(generate_slices_section(slices_df))
    if profiles is not None:
        parts.append(generate_clusters_section(profiles))
    if global_importance is not None:
        parts.append(generate_attribution_section(global_importance, delta))
    parts.append(
        generate_recommendations(
            slices_df if slices_df is not None else pd.DataFrame(), divergence_df, profiles
        )
    )
    return "\n\n".join(parts)


def save_report(report, results_index, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"report": output_dir / "report.md", "index": output_dir / "results_index.json"}
    paths["report"].write_text(report, encoding="utf-8")
    paths["index"].write_text(json.dumps(results_index, indent=2), encoding="utf-8")
    return paths
