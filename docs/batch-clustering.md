# Batch clustering

All eight defect patterns clustered inside production batches far more than in any of 200 shuffles, while matches in consecutive numbered slots mostly reflected each batch's overall mix of patterns. Across 7,025 batches with at least ten labeled wafers, 502 batches had one defect pattern on at least half of their labeled wafers. Back to [README](../README.md#lot-clustering).

## What was measured

WM-811K groups wafers into production batches (called lots in the dataset files) and gives each wafer a numbered position (slot) from 1 to 25 inside its batch. I tested 165,591 labeled wafers across 7,025 batches that each held at least ten labeled wafers.

Two questions were tested separately: whether wafers with the same defect pattern share a batch more often than chance, and whether adjacent numbered slots repeat the same pattern more often than expected given that batch's pattern mix.

## Method

For batch clustering ([run_lots.py](../scripts/run_lots.py)), I counted how many other wafers in the same batch shared each wafer's label, then shuffled labels across batches 200 times while keeping each batch's labeled count and each pattern's overall total fixed. A permutation test repeats the count on shuffled labels to see how often chance reaches the real result.

For consecutive slots, I counted pairs of adjacent numbered slots that were both labeled and checked how often the second slot matched the first. I then shuffled labels within each batch 200 times, keeping each batch's pattern mix fixed.

I also flagged excursion batches where a single defect pattern appeared on at least half of the labeled wafers in the batch.

## Results

The table below copies exact values from `results/lots_clustering.csv`, `results/lots_slot_order.csv`, and `results/lots_excursions_by_class.csv`.

| Dataset label | Plain description | `observed_partners` | `expected_partners` | `ratio` (batch) | `observed_next_same` | `expected_next_same` | `excursion_lots` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Edge-Ring` | Outer ring | 21.457958633093526 | 1.2306013938848914 | 17.436969224740427 | 0.9358943577430973 | 0.9321239662522034 | 361 |
| `Center` | Center failures | 7.226697353279632 | 0.24375143843498287 | 29.6478141818525 | 0.45433436532507737 | 0.42827294299905455 | 76 |
| `Edge-Loc` | Failures concentrated along one edge | 2.340577552843108 | 0.46403691574873485 | 5.043946878809263 | 0.1074489123269611 | 0.10473822206557097 | 19 |
| `Donut` | Mid-radius ring | 6.430939226519337 | 0.05071823204419889 | 126.79738562091505 | 0.3686274509803922 | 0.3559348100994439 | 16 |
| `Random` | Densely scattered failures | 8.68904593639576 | 0.07816254416961155 | 111.16636528028899 | 0.4583333333333333 | 0.4237138030197191 | 16 |
| `Loc` | Localized patches | 1.8293289146644574 | 0.3330323115161559 | 5.4929472348682715 | 0.10607476635514018 | 0.08304128960388799 | 12 |
| `Scratch` | Line or arc scratch | 0.5353535353535354 | 0.11084595959595944 | 4.82970725595171 | 0.04172461752433936 | 0.03843236824406904 | 2 |
| `Near-full` | Near-total failure | 0.23129251700680273 | 0.021972789115646253 | 10.526315789473687 | 0.03007518796992481 | 0.009526567774088607 | 0 |

Every defect pattern beat all 200 cross-batch shuffles (permutation p ≈ 0.005 for each pattern). For densely scattered failures, the average number of same-label batch mates was 8.69 versus 0.08 after shuffling (111 times the shuffled average). Mid-radius rings reached 127 times the shuffled average and outer rings reached 17 times.

In the next-slot test, outer rings repeated in the next labeled slot 93.6% of the time, yet shuffling slots within each batch still gave 93.2%. Sharing a batch already accounted for nearly all of those consecutive outer-ring matches. Localized patches repeated in the next slot 10.6% of the time versus 8.3% after within-batch shuffling.

![Left, the average number of other wafers with the same pattern in a batch. Right, the rate of matches in the next numbered slot. Both are shown relative to their shuffled averages.](../figures/lots_clustering.png)

## What this does not show

The dataset does not record which machine processed which wafer first or how much time passed between slots 7 and 8. It also does not record how reviewers assigned labels. If a reviewer labeled a whole batch in one sitting, that workflow could inflate apparent agreement inside batches.

Sources: results/lots_clustering.csv, results/lots_slot_order.csv, results/lots_excursions.csv, results/lots_excursions_by_class.csv, figures/lots_clustering.png, scripts/run_lots.py
