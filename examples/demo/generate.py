"""Regenerate the offline example from the bundled Adult sample."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 42
NUMERIC = ["age", "hours_per_week", "capital_gain", "capital_loss"]
CATEGORICAL = ["workclass", "education", "occupation", "marital_status"]


def generate(output: Path = HERE) -> None:
    """Fit every transform inside the training fold and restore input order."""
    raw = pd.read_csv(HERE / "adult_dataset.csv")
    y = raw["income"].map({"<=50K": 0, ">50K": 1}).astype(int)
    features = raw[NUMERIC + CATEGORICAL].replace("?", "Unknown")
    ids = np.arange(1, len(y) + 1)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(features, y))
    output.mkdir(exist_ok=True, parents=True)
    features.assign(row_id=ids).to_csv(output / "adult_features.csv", index=False)
    models = {
        "adult_predictions.csv": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "adult_predictions_rf.csv": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, random_state=SEED
        ),
    }
    for filename, classifier in models.items():
        transform = ColumnTransformer(
            [
                ("scale", StandardScaler(), NUMERIC),
                ("encode", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ]
        )
        model = make_pipeline(transform, classifier)
        scores = np.full(len(y), np.nan)
        folds = np.zeros(len(y), dtype=int)
        for fold, (train, held_out) in enumerate(splits, start=1):
            model.fit(features.iloc[train], y.iloc[train])
            scores[held_out] = model.predict_proba(features.iloc[held_out])[:, 1]
            folds[held_out] = fold
        scores = scores.round(8)
        pd.DataFrame(
            {
                "row_id": ids,
                "fold": folds,
                "y_true": y,
                "y_pred": (scores >= 0.5).astype(int),
                "y_score": scores,
            }
        ).to_csv(output / filename, index=False)


if __name__ == "__main__":
    generate()
