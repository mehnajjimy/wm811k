# Classifiers

On 25,939 held-out test wafers from unseen batches, a small convolutional neural network (CNN) missed fewer than half as many recorded defects as a 24-feature random forest (141 versus 323 of 3,832 defective wafers called clean). The paired 95% confidence interval for the overall macro-F1 difference included zero. Back to [README](../README.md#classifiers).

## What was measured

Both classifiers predict one of nine labels for each wafer map: the eight defect patterns or clean (`none`). Because 85.2% of the 25,939 test wafers are labeled clean, overall accuracy is misleading.

I tracked two headline scores: macro-F1 (which averages precision-recall F1 equally across all nine labels) and the share of wafers with a recorded defect that a model called clean.

## Method

Every production batch stayed intact in one split (about 70% training, 15% validation, 15% testing), and batches sharing any of 187 exact-copy defect maps across 93 copy groups stayed on the same side of the split ([run_split.py](../scripts/run_split.py)). All model settings were chosen on validation batches.

- Random forest ([run_rf.py](../scripts/run_rf.py)): trained on 24 engineered map features ([features.py](../src/wm811k/features.py)), including failed-chip share and counts of touching failed-chip clusters.
- Small CNN ([run_cnn.py](../scripts/run_cnn.py)): 0.58 million weights reading wafer map images directly, trained in 47 minutes on an Apple M5, with three training seeds checked.

Confidence intervals come from 500 batch-level bootstrap resamples that draw whole batches with replacement.

## Results

The table below compares both models on all 25,939 held-out test wafers.

| Model | Macro-F1 (95% CI) | Recorded defects called clean | Count of defects called clean (of 3,832) |
|---|---:|---:|---:|
| Random forest (24 features) | 0.867 (0.846 to 0.880) | 8.4% | 323 |
| Small CNN (0.58M weights) | 0.877 (0.855 to 0.893) | 3.7% | 141 |

Across three training seeds, CNN macro-F1 ranged from 0.877 to 0.884. The CNN led the random forest by 0.010 macro-F1, with a paired 95% interval from -0.008 to +0.029, leaving the overall ranking uncertain.

The biggest gains showed up on two patterns.

- Scratches (179 test wafers): the random forest called 49 clean (27%), while the CNN called 20 clean (11%). The CNN still mistook 23 scratches for localized patches, and correctly named 130 of 179 versus 109 for the forest, a gain of 12 percentage points (paired 95% interval 3 to 20 points).
- Localized patches (540 test wafers): the share called clean dropped from 20% with the forest to 8% with the CNN, and the CNN named 18 more patches per 100 (paired 95% interval 14 to 22 more).

![CNN predictions by recorded defect pattern. The last column shows the share of each pattern classified as clean.](../figures/cnn_confusion.png)

## What this does not show

Both models were tested only on held-out batches from WM-811K. Performance on a new product line or at another factory is untested.

Sources: results/cnn_summary.csv, results/cnn_seed_spread.csv, results/cnn_minus_rf.csv, results/missed_as_none_rf_vs_cnn.csv, results/cnn_val_tuning.csv, figures/cnn_confusion.png, figures/rf_confusion.png, scripts/run_rf.py, scripts/run_cnn.py
