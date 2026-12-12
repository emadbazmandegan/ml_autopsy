# Model Autopsy

[![CI](https://github.com/emadbazmandegan/ml_autopsy/actions/workflows/ci.yml/badge.svg)](https://github.com/emadbazmandegan/ml_autopsy/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-31577c)](pyproject.toml)
[![Example report](https://img.shields.io/badge/Report-View%20example-08755f)](docs/example-report.md)

**What did the new classifier get wrong that the old one got right?** Model Autopsy compares binary predictions on the same labeled rows. Inspect changed decisions, find groups with higher error rates and export a report without loading either model.

[Read the example report](docs/example-report.md) · [Explore the offline demo](#try-it-without-python) · [See how the scores were generated](docs/methods.md)

![At a 0.50 cutoff, the random forest fixes ten errors and introduces nine. Accuracy increases 1.1 percentage points while recall falls 36 points. Each square is an input row.](docs/assets/overview.svg)

## One more correct prediction, nine more missed positives

The bundled example compares logistic regression with a random forest on 95 rows from an Adult income sample. Both models use the same five held-out folds. A positive label means income above $50K.

| At a 0.50 cutoff | Logistic regression | Random forest |
| --- | ---: | ---: |
| Correct predictions | 80 / 95 | 81 / 95 |
| False positives | 11 | 1 |
| False negatives | 4 | 13 |
| Recall | 84% | 48% |

All ten fixes removed false positives. All nine regressions missed actual positives. If missed positives cost more than false alarms, the extra correct prediction can be a poor trade.

In **Cases**, select **Regressed** to inspect the nine rows. Move the cutoff to **0.70** and compare the new counts. **Groups** shows where error rates changed, and **Diagnostics** breaks down calibration, confident mistakes and clusters. **Export** uses the current settings.

The sample illustrates how to review a change. It is too small to establish which model will perform better on new data.

## Try it without Python

Open [the standalone demo file](docs/demo.html) on GitHub, click **Download raw file** and open the saved file in a browser. The file contains all 95 pairs of scores. Move the threshold and filter the rows to see which predictions changed. It works offline with no account or network access.

The [Streamlit app](https://mlautopsy-grsr9d7hpt3vbetkgbs75j.streamlit.app/) also supports uploads, group analysis and exports. The hosted instance can take time to wake up. For a full local session, follow the steps below.

## Run locally

Use Python 3.11 or later. The example ships with the package and works offline after installation.

```bash
git clone https://github.com/emadbazmandegan/ml_autopsy.git
cd ml_autopsy
python -m venv .venv
source .venv/bin/activate
python -m pip install .
ml-autopsy serve
```

Open [localhost:8501](http://127.0.0.1:8501). For a terminal-only walkthrough, run `ml-autopsy demo`. It writes `report.md`, `report.json` and `results_index.json` to `demo_report/`.

## Audit your own predictions

Choose **Load CSVs** in the dashboard, or use the same inputs on the command line.

| File | Contents |
| --- | --- |
| Features | One row per example, with the fields you want to investigate. |
| Predictions A | `y_score` for the probability of class 1, `y_pred` for a hard label, or both. |
| Predictions B | Optional second model with the same layout and row order. |
| Labels | Optional when `y_true` is already in the features or predictions. Labels must be 0 or 1. |

Include a unique `row_id` in every file for an order check. Otherwise the tool can only verify row counts and matching labels where available. Scores take precedence over hard labels. A score equal to the cutoff predicts 1.

```bash
ml-autopsy audit \
  --dataset examples/demo/adult_features.csv \
  --predictions examples/demo/adult_predictions.csv \
  --challenger examples/demo/adult_predictions_rf.csv \
  --threshold 0.50 --min-support 10 --format both \
  --output-dir autopsy_report
```

Omit `--challenger` for one model. Use `ml-autopsy validate` with the same input flags to check a dataset first. The [usage guide](docs/usage.md) covers the CSV schema, local HTTP API and report formats.

**Private data** should stay on a machine you control. The hosted demo sends uploaded files to the Streamlit server. Reports can include feature names and group values.

## Architecture

![Streamlit, the CLI and FastAPI share validation, thresholding and error analysis. Outputs include row-level charts, Markdown and JSON.](docs/assets/architecture.svg)

[Input checks](engine/ingest.py) build one aligned dataset. The [audit engine](engine/audit.py) derives predictions at the selected cutoff, measures each model and records the paired outcome of every row. The [report writer](engine/report.py) and [dashboard](ui/app.py) consume the same result. The dashboard runs without an API server.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m pytest -q
```

[CI](.github/workflows/ci.yml) tests Python 3.11, 3.12 and 3.13. It checks the rendered example against the audit, exercises Streamlit and FastAPI, and runs the installed CLI in a clean directory.

The [example](examples/demo/) adapts the [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) by Barry Becker and Ronny Kohavi. See [methodology and limitations](docs/methods.md) for preprocessing, evaluation and reproduction steps.
