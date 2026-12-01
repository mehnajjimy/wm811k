# Review gate

With missed defects held near 5%, the small convolutional neural network (CNN) sent about half as many clean-labeled wafers to human inspection as the random forest (10.3 versus 19.0 per 1,000 clean wafers). Under a separate confidence rule that sends the least sure 10% of wafers to an engineer, the CNN reached 0.986 macro-F1 on the 90% it decided automatically. Back to [README](../README.md#review-gate).

## What was measured

Standard classification assigns whichever label has the highest score. In practice, a yield engineer can instead require a high clean score before clearing a wafer automatically, sending uncertain wafers to manual review.

Two tradeoffs were evaluated on the 25,939 held-out test wafers (3,832 with recorded defects and 22,107 labeled clean): how many clean-labeled wafers get sent for review when missed defects stay near 5%, and how macro-F1 changes as an engineer takes over the least confident wafers.

## Method

For the clean-score gate ([run_abstain.py](../scripts/run_abstain.py)), I picked the threshold on validation batches that minimized clean-labeled wafers sent to review while passing at most 5% of recorded defect wafers as clean. I then froze those validation thresholds (0.31 for the CNN and 0.57 for the random forest) and measured both rates on the held-out test batches.

For the confidence-coverage curve, I ranked all 25,939 test wafers by the CNN's top predicted score, handed the least confident fraction to an engineer regardless of predicted label, and scored macro-F1 on the remaining automatic calls.

## Results

The table below copies exact values from `results/abstain_operating_points.csv` for both models on the held-out test set.

| `model` | `threshold_from_val` | `default_missed_defect_share` | `default_clean_flagged_per_1000` | `test_missed_defect_share` | `test_clean_flagged_per_1000` |
|---|---:|---:|---:|---:|---:|
| `rf` | 0.57 | 0.08429018789144051 | 9.092142760211699 | 0.050626304801670144 | 19.043741801239424 |
| `cnn` | 0.31 | 0.03679540709812108 | 15.51544759578414 | 0.04801670146137787 | 10.268240828696793 |

Under its validation-selected threshold, the CNN cleared 4.8% of recorded defects while flagging 10.3 clean-labeled wafers per 1,000, down from 15.5 per 1,000 at default settings. Under its own validation-selected threshold, the random forest cleared 5.1% of recorded defects and flagged 19.0 clean-labeled wafers per 1,000.

Under the separate confidence rule, the CNN scored 0.986 macro-F1 on the 90% of test wafers it was most confident about (compared with 0.877 across all 25,939 wafers), sending the least certain 10% to an engineer.

![Left, missed defects versus clean wafers flagged. Right, model score as an engineer takes over more of the least certain cases.](../figures/abstain_tradeoff.png)

## What this does not show

The 0.986 macro-F1 figure covers only the 90% of wafers kept for automatic classification and cannot be compared directly to the full-set 0.877 score, because the least confident 10% are excluded. Review thresholds were chosen on validation batches from WM-811K and would need recalibration if class mix or map appearance shifted in another factory.

Sources: results/abstain_operating_points.csv, results/abstain_coverage_test_cnn.csv, figures/abstain_tradeoff.png, scripts/run_abstain.py
