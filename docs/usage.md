# Using Model Autopsy

[Overview](../README.md) · [Example report](example-report.md) · [Methods](methods.md)

## Input contract

Use UTF-8 CSVs with unique headers, identical row counts and the same row order. Keep the feature table free of post-outcome variables, original target columns and unrelated identifiers. Model Autopsy compares existing binary predictions. You do not need to upload model weights.

A minimal feature file could look like this.

```csv
row_id,region,orders,y_true
001,north,3,1
002,south,4,0
003,north,7,1
```

The corresponding predictions file contains the class 1 probabilities.

```csv
row_id,y_score
001,0.85
002,0.51
003,0.35
```

At the default cutoff of 0.50, row 002 is a false positive and row 003 is a false negative. A second predictions file can contain hard labels instead.

```csv
row_id,y_pred
001,1
002,0
003,0
```

The second model fixes row 002. Row 003 remains wrong for both models.

- Supply ground truth once, or repeat identical labels. The tool checks repeated truth values. `ground_truth` and `target` are accepted aliases for `y_true`. Prefer canonical headers when different files contain several label-like fields.
- Scores must be finite numbers from 0 through 1. Supply class 1 probabilities, even when the predicted class is 0. Convert logits or scores for a different class before uploading.
- Hard labels and truth must be 0 or 1. A hard-label-only model keeps its decisions when the cutoff changes. When both fields exist, the audit uses `y_score >= threshold`.
- Use `row_id` in every CSV. Shared identifiers must be unique, non-empty and in the same order. The tool rejects a mismatch without reordering rows. With no shared identifier, matching is positional and equal-length permutations can go undetected.
- The UI and API accept up to 10 MiB per file. All processing is in memory. Use a representative subset when analyzing very wide tables.

## Command line

These commands exercise the separate labels file and the single-model workflow.

```bash
ml-autopsy validate -d examples/fixtures/binary_small.csv \
  -p examples/fixtures/binary_preds.csv -l examples/fixtures/binary_labels.csv

ml-autopsy audit -d examples/fixtures/binary_small.csv \
  -p examples/fixtures/binary_preds.csv -l examples/fixtures/binary_labels.csv \
  -o autopsy_report --format both
```

Use `--challenger` to compare a second model, `--min-support` to set the minimum rows per group, and `--n-clusters` to control the number of error clusters. Choose `--format markdown`, `json` or `both`. The Markdown report summarizes the largest changes. JSON contains all eligible groups and calibration bins. `results_index.json` lists the artifacts written by the current run. Use a separate output directory for each run to keep a history.

## Local API

Start a loopback-only server from the installed environment.

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Visit [the API docs](http://127.0.0.1:8000/docs) or submit the same files from a second terminal.

```bash
curl -fsS http://127.0.0.1:8000/runs/ \
  -F dataset=@examples/demo/adult_features.csv \
  -F predictions=@examples/demo/adult_predictions.csv \
  -F challenger=@examples/demo/adult_predictions_rf.csv \
  -F threshold=0.50 -F min_support=10
```

Use the returned `run_id` in place of `RUN_ID` below. Read the report once the status is `completed`.

```bash
curl -fsS http://127.0.0.1:8000/runs/RUN_ID/status
curl -fsS http://127.0.0.1:8000/runs/RUN_ID/report
curl -fsS 'http://127.0.0.1:8000/runs/RUN_ID/report?format=markdown'
```

The API validates uploads before queuing work in the server process. Status moves from `pending` through `processing` to `completed` or `failed`. A server restart can interrupt a run. Submit it again if that happens.

The server stores reports and status under `runs/<run_id>/`. It does not archive raw uploads. Reports can include feature values and error row numbers. The local API has no authentication, durable queue or automatic cleanup. Keep it on the loopback interface.
