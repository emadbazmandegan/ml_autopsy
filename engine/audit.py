"""One set of predictions drives metrics, cohorts, row inspection and exports."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.ingest import Inputs
from engine.metrics import compute_all_metrics
from engine.slicing import generate_all_slices, rank_slices

OUTCOMES = ("Fixed", "Regressed", "Both wrong", "Both correct")


@dataclass
class Audit:
    inputs: Inputs
    threshold: float
    min_support: int
    tables: list[pd.DataFrame]
    models: list[dict]
    rows: pd.DataFrame
    changes: list[dict]
    projections: list[pd.DataFrame]

    @property
    def counts(self) -> dict[str, int]:
        if len(self.tables) == 1:
            return {}
        return {key: int((self.rows["Outcome"] == key).sum()) for key in OUTCOMES}

    def summary(self) -> dict:
        report = {
            "rows": len(self.rows),
            "alignment": self.inputs.alignment,
            "threshold": self.threshold if any("y_score" in t for t in self.tables) else None,
            "minimum_group_size": self.min_support,
            "models": self.models,
        }
        if self.inputs.demo:
            report["source"] = "Adult sample, five shared stratified folds, out-of-fold scores"
        if self.counts:
            report["outcomes"] = self.counts
            report["slice_changes"] = self.changes
        return report


def audit(inputs: Inputs, threshold: float = 0.5, min_support: int = 10, n_clusters: int = 3) -> Audit:
    if min_support < 1 or n_clusters < 1:
        raise ValueError("Group size and cluster count must be positive.")
    tables, models, projections = [], [], []
    rows = pd.DataFrame({"Row": inputs.data.index + 1, "Actual": inputs.data["y_true"]})
    for i, name in enumerate(inputs.names):
        table = inputs.canonical(i, threshold)
        tables.append(table)
        tag = "AB"[i]
        rows[f"{tag} prediction"] = table["y_pred"]
        scores = table.get("y_score")
        if scores is not None:
            rows[f"{tag} score"] = scores
        rows[f"{tag} result"] = table["error_type"]
        metrics = compute_all_metrics(table["y_true"], table["y_pred"], scores)
        groups = generate_all_slices(table, inputs.features)
        slices = rank_slices(groups, min_support=min_support, min_support_pct=0)
        profiles = []
        projection = pd.DataFrame()
        if inputs.features and table["is_error"].sum() >= 2:
            from engine.clustering import run_error_clustering

            errors, profiles, xy = run_error_clustering(table, inputs.features, n_clusters=n_clusters)
            projection = pd.DataFrame(xy, columns=["PC 1", "PC 2"], index=errors.index)
            projection["Cluster"] = errors["cluster"].astype(str)
        projections.append(projection)
        models.append(
            {
                "name": name,
                "uses_scores": scores is not None,
                "metrics": metrics,
                "errors": int(table["is_error"].sum()),
                "slices": slices,
                "clusters": profiles,
            }
        )

    changes = []
    if len(models) == 2:
        a, b = (t["is_error"] for t in tables)
        rows["Outcome"] = np.select([a & ~b, ~a & b, a & b], OUTCOMES[:3], default=OUTCOMES[-1])
        lookup = {(s["feature"], s["value"]): s for s in models[1]["slices"]}
        for group in models[0]["slices"]:
            other = lookup[group["feature"], group["value"]]
            changes.append(
                {
                    "rule": group["rule"],
                    "support": group["support"],
                    "errors_a": group["error_count"],
                    "errors_b": other["error_count"],
                    "delta": other["error_rate"] - group["error_rate"],
                }
            )
        changes.sort(key=lambda row: abs(row["delta"]), reverse=True)
    return Audit(inputs, threshold, min_support, tables, models, rows, changes, projections)
