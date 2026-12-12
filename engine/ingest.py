"""Read binary predictions without guessing a target from feature values."""

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from engine.canonical import compute_error_columns
from engine.validate import ValidationError, apply_threshold, validate_row_alignment

Source = BinaryIO | Path | bytes
IDS = ("row_id", "sample_id", "id", "imageid", "image_id", "uuid")
TRUTH = ("y_true", "ground_truth", "groundtruth", "true_label", "target", "actual", "class", "y", "outcome")
PRED = ("y_pred", "prediction", "predicted", "pred", "y_hat", "predicted_label", "pred_label", "output")
SCORE = ("y_score", "score", "probability", "prob", "proba", "positive_probability")
RESERVED = {"y_true", "y_pred", "y_score", "is_error", "error_type", "cluster", "fold"}


def read_uploaded_csv(file_obj: Source, filename: str = "file") -> pd.DataFrame:
    """Preserve identifiers such as 0012 and reject ambiguous headers."""
    try:
        if isinstance(file_obj, Path):
            data = file_obj.read_bytes()
        elif isinstance(file_obj, bytes):
            data = file_obj
        else:
            file_obj.seek(0)
            data = file_obj.read()
        text = data.decode("utf-8-sig") if isinstance(data, bytes) else data
        reader = csv.reader(StringIO(text), strict=True)
        headers = next(reader, [])
        names = [name.strip().lower() for name in headers]
        if not names:
            raise ValidationError(f"The {filename} file is empty.")
        if "" in names or len(names) != len(set(names)):
            raise ValidationError(f"Use unique, non-empty column names in {filename}.")
        if any(len(row) != len(names) for row in reader):
            raise ValidationError(f"A row in {filename} does not match the header width.")
        ids = {col: "string" for col, name in zip(headers, names) if name in IDS or name.endswith("_id")}
        df = pd.read_csv(StringIO(text), dtype=ids, skip_blank_lines=False)
        if df.empty:
            raise ValidationError(f"The {filename} file needs a header and at least one data row.")
        df.columns = df.columns.str.strip()
        return df
    except (OSError, ValueError, csv.Error) as exc:
        raise ValidationError(f"Could not read {filename} as a UTF-8 CSV.") from exc


def detect_column(df, candidates, required=False, filename="file"):
    names = {name.lower().strip(): name for name in df}
    for candidate in candidates:
        if candidate.lower().strip() in names:
            return names[candidate.lower().strip()]
    if required:
        raise ValidationError(f"Could not find required column in {filename}. Expected {candidates}.")
    return None


def auto_detect_feature_columns(df, exclude_columns):
    exclude = {col.lower() for col in exclude_columns if col} | RESERVED | set(IDS)
    exclude.update({"index", "idx", "key", "_id", "guid"})
    return [
        col
        for col in df
        if col.lower() not in exclude
        and not col.lower().endswith("_id")
        and not col.lower().startswith("unnamed:")
    ]


def _validate_order(files: dict[str, pd.DataFrame]) -> str:
    """Validate shared keys before combining files. Never silently sort or join."""
    validate_row_alignment(files)
    columns = [{c.lower(): c for c in df} for df in files.values()]
    common = set.intersection(*(set(names) for names in columns))
    possible = [*IDS, *sorted(c for c in common if c.endswith("_id") and c not in IDS)]
    verified = []
    for key in possible:
        values = [frame[names[key]] for names, frame in zip(columns, files.values()) if key in names]
        if len(values) < 2:
            continue
        if any(s.isna().any() or s.str.strip().eq("").any() or not s.is_unique for s in values):
            raise ValidationError(f"Use unique, non-empty values for {key} in every file.")
        if any(not values[0].equals(s) for s in values[1:]):
            raise ValidationError(f"Mismatched {key} values or row order. Align files before comparing.")
        if key in common:
            verified.append(key)
    return verified[0] if verified else "row order"


def _binary(series: pd.Series, role: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if not numeric.isin([0, 1]).all():
        raise ValidationError(f"{role} must contain only 0 and 1, without missing values.")
    return numeric.astype(int)


@dataclass
class Inputs:
    """Aligned inputs, immutable by convention so thresholds can be replayed."""

    data: pd.DataFrame
    features: list[str]
    models: list[pd.DataFrame]
    columns: dict
    alignment: str
    demo: bool = False

    @property
    def names(self):
        names = ["Logistic regression", "Random forest"] if self.demo else ["Model A", "Model B"]
        return names[: len(self.models)]

    def canonical(self, index: int, threshold: float) -> pd.DataFrame:
        if not 0 <= threshold <= 1:
            raise ValidationError("The threshold must be between 0 and 1.")
        table = self.data.copy()
        model = self.models[index]
        if "y_score" in model:
            table["y_score"] = model["y_score"]
            table["y_pred"] = apply_threshold(model["y_score"], threshold)
        else:
            table["y_pred"] = model["y_pred"]
        return compute_error_columns(table)


def load_inputs(
    dataset: Source,
    predictions: Source,
    labels: Source | None = None,
    challenger: Source | None = None,
    *,
    y_true_column=None,
    y_pred_column=None,
    y_score_column=None,
) -> Inputs:
    sources = {"dataset": dataset, "labels": labels, "predictions": predictions, "challenger": challenger}
    files = {key: read_uploaded_csv(src, key) for key, src in sources.items() if src is not None}
    alignment = _validate_order(files)
    truths = []
    models = []
    mapping = {}
    for role, df in files.items():
        is_model = role in ("predictions", "challenger")
        true = detect_column(df, [y_true_column] if y_true_column else TRUTH)
        label = detect_column(df, ["label"])
        pred = score = None
        if is_model:
            pred = detect_column(df, [y_pred_column] if y_pred_column else PRED, bool(y_pred_column), role)
            score = detect_column(
                df, [y_score_column] if y_score_column else SCORE, bool(y_score_column), role
            )
            # Legacy ground_truth,label files use label for the predicted class.
            if not pred and label and label != true and (true or (truths and not score)):
                pred = label
            if not (pred or score):
                raise ValidationError(f"Missing predictions in {role}. Supply y_score or y_pred.")
            if pred and pred == score:
                raise ValidationError("Use distinct prediction and probability columns.")
            model = pd.DataFrame(index=df.index)
            if pred:
                model["y_pred"] = _binary(df[pred], f"{role} predictions")
            if score:
                numeric = pd.to_numeric(df[score], errors="coerce")
                if not numeric.between(0, 1).all():
                    raise ValidationError(f"{role} scores must be finite probabilities between 0 and 1.")
                model["y_score"] = numeric.astype(float)
            models.append(model)
            if role == "predictions":
                mapping.update(y_pred=pred, y_score=score)
        if not true and not y_true_column and label and label != pred:
            true = label
        if true:
            if true in (pred, score):
                raise ValidationError("Labels and predictions must use distinct columns.")
            truths.append(_binary(df[true], f"{role} labels"))
            mapping.setdefault("y_true", true)
        elif role == "labels":
            raise ValidationError("Missing y_true in the labels file.")
        if role == "dataset":
            features = auto_detect_feature_columns(df, [true, *PRED, *SCORE])
            if df[features].isin([float("inf"), float("-inf")]).any().any():
                raise ValidationError("Replace infinite feature values before analysis.")
            data = df.drop(columns=[c for c in df if c == true or c.lower() in RESERVED])
    if not truths:
        raise ValidationError("Missing ground truth labels. Supply y_true in one of the files.")
    if any(not truths[0].equals(t) for t in truths[1:]):
        raise ValidationError("Ground truth labels disagree across files. Check row order and targets.")
    data["y_true"] = truths[0]
    return Inputs(data, features, models, mapping, alignment)


def demo_inputs() -> Inputs:
    from examples.demo import __file__ as demo_file

    folder = Path(demo_file).parent
    inputs = load_inputs(
        folder / "adult_features.csv",
        folder / "adult_predictions.csv",
        challenger=folder / "adult_predictions_rf.csv",
    )
    inputs.demo = True
    return inputs


def ingest_uploaded_files(
    dataset_file,
    predictions_file,
    labels_file=None,
    threshold=0.5,
    y_true_column=None,
    y_pred_column=None,
    y_score_column=None,
):
    """Compatibility entry point for the original single-model Python API."""
    inputs = load_inputs(
        dataset_file,
        predictions_file,
        labels_file,
        y_true_column=y_true_column,
        y_pred_column=y_pred_column,
        y_score_column=y_score_column,
    )
    config = {
        **{f"{key}_column": value for key, value in inputs.columns.items()},
        "threshold": threshold,
        "task_type": "binary",
        "n_rows": len(inputs.data),
        "n_features": len(inputs.features),
        "has_labels_file": labels_file is not None,
        "detected_columns": inputs.columns,
        "alignment": inputs.alignment,
    }
    return inputs.canonical(0, threshold), config, inputs.features
