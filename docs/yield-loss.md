# Yield loss by pattern

Two defect patterns at the wafer edge accounted for 47% of positive excess chip loss in WM-811K, about 838,000 more failed chips than clean-wafer baselines predicted. Together with densely scattered failures, three patterns explained 69% of the extra chip loss. Back to [README](../README.md#yield-loss-by-pattern).

## What was measured

Each wafer map in WM-811K records which chips (called dies in the dataset files) passed or failed electrical testing. Yield is the share of tested chips on a wafer that passed.

Only 172,950 of the 811,457 maps carry a wafer-level label: eight defect patterns plus a ninth clean label (`none`). Even a wafer labeled clean can have individual failed chips without a recognizable pattern.

## Method

For each map dimension, I took the median yield of wafers labeled clean as the expected baseline yield ([run_yield.py](../scripts/run_yield.py)). Because the dataset omits product identifiers, map size is the closest available proxy for product.

For map sizes with fewer than 30 clean examples, I fell back to the overall clean-wafer median yield of 90.2%. Excess chip loss counts how many more chips failed on each wafer than its baseline predicted, summed by pattern across all 172,950 labeled maps.

## Results

The table below copies exact values from `results/yield_by_class.csv`, pairing each literal CSV label with a plain description.

| Dataset label | Plain description | `maps` | `yield_median` | `excess_dies_per_1000_wafers` | `share_of_excess_loss` |
|---|---|---:|---:|---:|---:|
| `Edge-Ring` | Outer ring, failures around the full edge | 9680 | 0.8596837944664032 | 2565.9638864434655 | 0.2504486326080856 |
| `Edge-Loc` | Failures concentrated along one edge | 5189 | 0.8442776735459663 | 2276.7441716230574 | 0.2222195984884865 |
| `Random` | Densely scattered failures | 866 | 0.5232187020043092 | 2196.5497001794415 | 0.21439228812691322 |
| `Center` | Failures near the center | 4294 | 0.7495145631067961 | 1378.0955115499908 | 0.13450779190404621 |
| `Donut` | Ring partway from center to edge | 555 | 0.7424381301558203 | 850.889290880917 | 0.08305029565219661 |
| `Near-full` | Near-total wafer failure | 149 | 0.12209302325581395 | 548.5108787897997 | 0.05353691853939947 |
| `Loc` | Localized patches | 3593 | 0.8575293056807936 | 428.71629906774916 | 0.04184447468087252 |
| `Scratch` | Line or arc across chips | 1193 | 0.9083333333333333 | -342.14111606707905 | 0.0 |
| `none` | Labeled clean (no pattern) | 147431 | 0.9017132551848512 | 2272.3151013527277 | not included |

The 9,680 wafers with an outer ring lost about 444,000 more chips than expected, giving 2,566 extra failed chips per 1,000 labeled wafers. Adding failures concentrated along one edge (2,277 per 1,000 labeled wafers) brings the two edge patterns to 47% of positive excess loss, about 838,000 chips.

Only 149 maps showed near-total failure, with a 12% median yield, so they accounted for 5.3% of positive excess loss. Across all 1,193 scratched wafers, slightly fewer chips failed than their clean baselines predicted, putting scratches below zero at -342 chips per 1,000 labeled wafers.

![Extra chips lost per 1,000 labeled wafers by defect pattern. The two edge categories rank highest.](../figures/yield_pareto.png)

## What this does not show

Different products can share the same map dimensions, so matching by size only approximates a product match. Labeled wafers also had a lower median yield (89.4%) than unlabeled wafers (94.8%), so a rate per 1,000 labeled wafers is not a factory-wide rate.

Sources: results/yield_by_class.csv, figures/yield_pareto.png, scripts/run_yield.py, DECISIONS.md
