# How the example works

[Model Autopsy](../README.md) · [Example report](example-report.md) · [Generator](../examples/demo/generate.py)

## Data and evaluation

The repository includes a [95-row sample](../examples/demo/adult_dataset.csv) adapted from [Adult](https://archive.ics.uci.edu/dataset/2/adult), Barry Becker and Ronny Kohavi, UCI Machine Learning Repository, 1996. It contains 25 positive labels (income above $50K) and 70 negative labels. The original sampling procedure is unknown. The numbers describe these rows only.

1. Map the income column to 0 and 1. Save a separate [feature file](../examples/demo/adult_features.csv) with a one-based row ID. The label, ID and fold number never enter model fitting, grouping or clustering.
2. Split the rows into five shuffled, stratified folds with seed 42. Each fold holds out 19 examples, including five positives. Both classifiers use the same split.
3. Within each training fold, standardize age, hours per week, capital gain and capital loss. One-hot encode work class, education, occupation and marital status. Treat `?` as unknown and ignore categories unseen during training.
4. Train class-balanced logistic regression and a 200-tree random forest with a minimum of two samples per leaf. Write each model’s class 1 probability only for the held-out rows. Restore the original row order and record the fold in each predictions file.
5. Pool the held-out predictions and use a shared cutoff. The summary measures all 95 rows together. The models differ in both algorithm and class weighting, so the comparison cannot isolate the effect of either choice.

The dashboard reads the stored scores. Moving the slider changes the decisions without fitting either model. A threshold chosen by inspecting these rows needs separate validation on fresh data. In particular, the balanced logistic regression scores may need calibration before use as probability estimates.

## What to look for

At 0.50, the models disagree on 19 rows. The [report](example-report.md) shows a 1.1 percentage point gain in accuracy and a 36 percentage point fall in recall. **Row 8** is a concrete example. Its true label is 1. Logistic regression scores it around 0.70, while the forest scores it around 0.48. The forest therefore misses it at 0.50.

For this sample, the change in error cost is `9 × cost of a false negative − 10 × cost of a false positive`. A false negative costing twice as much as a false positive would make the forest eight cost units more expensive.

## Reading the diagnostics

- **Groups** use individual feature values or up to ten quantile bins. Intervals such as `(34, 38]` exclude 34 and include 38. The ten most frequent categories are kept separately. Remaining values share an OTHER group, and missing values have a separate group. The default minimum is ten rows. Different features can describe the same cases, so avoid summing group counts.
- **Lift** divides a group’s error rate by the overall rate for that model. The comparison reports the second model’s error rate minus the first in percentage points. Groups are exploratory, with no correction for multiple comparisons.
- **Confidence** is the probability assigned to the selected class. With a 0.10 cutoff, a score of 0.15 predicts 1 but has only 15% confidence in that choice. High confidence starts at 80%. Calibration error is the sample-weighted mean absolute gap between scores and observed positive rates in ten equal-width bins.
- **Clusters** use K-means on misclassified rows with standardized numeric features and one-hot categorical features. The plot uses two principal components. Cluster numbers are local to each fit. The optional error model uses logistic regression to predict whether a decision was wrong. Its in-sample permutation importance is descriptive and cannot identify causes.

This historical sample includes sensitive variables and proxies. The example is for software evaluation. It provides no evidence of fairness or suitability for decisions about people.

## Reproduce the figures

From a development checkout, run the following commands in order.

```bash
python -m examples.demo.generate
python -m examples.demo.render
python -m pytest -q tests/test_workflows.py
```

The first command rewrites the derived features and scores. The second creates the README chart and example report, then refreshes the scores in the offline HTML demo. The tests check which rows reached each training and prediction call, compare scores with the committed files, and verify that the chart and report match the audit.

The committed files were generated with Python 3.12 and scikit-learn 1.10.0. Exact floating-point results and K-means cluster labels may vary across library versions.
