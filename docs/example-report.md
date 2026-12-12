# Model Autopsy Report

## Executive Summary

**Adult income sample** · Five shared stratified folds. Each score comes from a model trained on the other four folds. Positive means income above $50K. This small example illustrates a workflow and cannot establish model superiority.

**95 rows** · Alignment by row_id · Minimum group size of 10

Moving from Logistic regression to Random forest fixed **10** errors and introduced **9**. Both were wrong on 5 rows and correct on 71.

**Logistic regression** uses class 1 when `y_score ≥ 0.5`.

**Random forest** uses class 1 when `y_score ≥ 0.5`.

| Metric | Logistic regression | Random forest |
| --- | ---: | ---: |
| Accuracy | 84.2% | 85.3% |
| Precision | 65.6% | 92.3% |
| Recall | 84.0% | 48.0% |
| F1 | 0.737 | 0.632 |
| Errors | 15 | 14 |
| False positives | 11 | 1 |
| False negatives | 4 | 13 |
| True positives | 21 | 12 |
| True negatives | 59 | 69 |
| ROC AUC | 0.898 | 0.883 |
| Average precision | 0.751 | 0.810 |
| Calibration error | 0.115 | 0.095 |
| High-confidence errors | 4 / 57 | 3 / 44 |

Precision, recall and F1 use class 1 and return zero for a zero denominator. A dash marks an unavailable metric.

High-confidence errors count mistakes among predictions with at least 80% probability assigned to the chosen class. Calibration error uses ten equal-width bins.

## Where the errors occur

Groups can overlap. Lift divides the group error rate by the model’s overall error rate. Small groups can change sharply with a single example. Verify patterns on independent data.

### Largest changes in error rate

Positive values mean more errors for the second model. Changes are in percentage points.

| Group | Rows | A errors | B errors | Change |
| --- | ---: | ---: | ---: | ---: |
| occupation = Craft-repair | 10 | 3 | 1 | -20.0 pp |
| hours_per_week = (42.4, 45.6\] | 10 | 1 | 3 | +20.0 pp |
| hours_per_week = (39.6, 40.0\] | 47 | 12 | 6 | -12.8 pp |
| education = Some-college | 16 | 0 | 2 | +12.5 pp |
| age = (34.0, 38.0\] | 10 | 1 | 2 | +10.0 pp |
| occupation = Other-service | 10 | 1 | 0 | -10.0 pp |
| marital_status = Divorced | 10 | 3 | 2 | -10.0 pp |
| age = (26.0, 31.0\] | 11 | 1 | 2 | +9.1 pp |

### Logistic regression

| Rank | Slice | Support | Error Rate | Lift |
| --- | ---: | ---: | ---: | ---: |
| 1 | occupation = Exec-managerial | 15 | 33.3% | 2.11× |
| 2 | occupation = Craft-repair | 10 | 30.0% | 1.90× |
| 3 | marital_status = Divorced | 10 | 30.0% | 1.90× |
| 4 | hours_per_week = (39.6, 40.0\] | 47 | 25.5% | 1.62× |
| 5 | marital_status = Married-civ-spouse | 50 | 22.0% | 1.39× |

K-means groups of misclassified rows. FP means false positive and FN means false negative.

| Group | Errors | Share of errors | Most common error |
| --- | ---: | ---: | ---: |
| Cluster 0 | 9 | 60.0% | FP |
| Cluster 1 | 5 | 33.3% | FP |
| Cluster 2 | 1 | 6.7% | FP |

### Random forest

| Rank | Slice | Support | Error Rate | Lift |
| --- | ---: | ---: | ---: | ---: |
| 1 | occupation = Exec-managerial | 15 | 40.0% | 2.71× |
| 2 | hours_per_week = (42.4, 45.6\] | 10 | 30.0% | 2.04× |
| 3 | education = Bachelors | 23 | 21.7% | 1.48× |
| 4 | age = (34.0, 38.0\] | 10 | 20.0% | 1.36× |
| 5 | marital_status = Divorced | 10 | 20.0% | 1.36× |

K-means groups of misclassified rows. FP means false positive and FN means false negative.

| Group | Errors | Share of errors | Most common error |
| --- | ---: | ---: | ---: |
| Cluster 0 | 8 | 57.1% | FN |
| Cluster 1 | 5 | 35.7% | FN |
| Cluster 2 | 1 | 7.1% | FN |
