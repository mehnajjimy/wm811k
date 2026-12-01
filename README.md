<a name="wm811k"></a>
<a name="wm-811k-wafer-map-yield-analysis"></a>

# Wafer defects and yield loss in WM-811K

<p align="center"><a href="#key-results">Key results</a> · <a href="#overview">Overview</a> · <a href="#data">Data</a> · <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#limits">Limits</a> · <a href="#usage">Usage</a> · <a href="#references">References</a> · <a href="#terms">Terms</a> · <a href="#license">License</a></p>

A wafer map shows which chips on a disk of silicon failed electrical testing before the wafer is cut. I analyzed 811,457 public wafer maps from WM-811K to measure which defect patterns cost the most chips, test how patterns cluster inside production batches, and compare trained classifiers against Claude and GPT.

## Key results

- Chip loss at the edge: among defect patterns with more failed chips than expected, the two edge patterns accounted for [47% of excess chip loss](#yield-loss-by-pattern), about 838,000 chips.
- Missed defects: of 3,832 held-out test wafers with a recorded defect pattern, my neural network called 141 clean (3.7%), while a random forest called 323 clean (8.4%).
- Vision-language comparison: on 180 balanced test maps, my neural network (trained in 47 minutes on 121,072 maps) reached 0.916 macro-F1, ahead of zero-shot Claude Fable 5.2 at 0.786.
- Simulated training data: a random forest trained on 27,000 maps from my [simulator](docs/simulator.md) flagged 51% of real clean-labeled wafers as defective, mistaking about one in five (21%) for scratches.

<a name="example-maps"></a>

![Eight correctly classified wafers. Blue squares mark failed chips in the upper row. Darker orange below marks a stronger contribution to the CNN's prediction.](figures/gradcam_examples.png)

The top row shows electrical test results, where each blue square is a failed chip. The bottom row shows the neural network's response to the same wafers, with darker orange marking regions that contributed more to its prediction.

## Overview

Only 172,950 of the 811,457 production wafer maps in WM-811K carry a wafer-level label, about one in five. Even an unlabeled map records which chips passed electrical testing, so what's missing is the pattern judgment for the wafer as a whole.

[Engineering case study](https://mehnajjimy.com/projects/wm811k-yield-analysis/) · [Analysis decisions](DECISIONS.md) · [Result files](results/)

## Data

Eight WM-811K labels describe defect patterns, and the ninth (`none`) means no defect pattern was recorded (referred to here as labeled clean). Individual chips can still fail on a clean-labeled wafer without forming a recognizable pattern.

- I assigned each production batch (called a lot in the dataset files) to training, validation, or testing as a unit, so every test wafer came from an unseen batch.
- Across batches, 187 defect maps formed 93 groups with identical chip-by-chip results, and I kept batches linked by a copy together so no copy appeared in both training and testing.
- Of the 172,950 labeled maps, about 70% went to training (121,072 maps), 15% to validation to pick model settings, and 15% to testing (25,939 maps) to score those settings on unseen batches.

Sources: results/audit_facts.csv, results/split_class_counts.csv, DECISIONS.md

## Method

> [!NOTE]
> <sub>F1: combines how often a model finds a label with how often that prediction is right · macro-F1: averages F1 equally across all nine labels · recall: share of wafers with a given label that the model identifies correctly</sub>

1. [Audit the maps](scripts/run_audit.py) for class counts, map sizes, and exact copies.
2. [Assign whole batches](scripts/run_split.py) to training, validation, and test sets.
3. [Estimate excess chip loss](scripts/run_yield.py) for each defect pattern.
4. [Count repeated patterns](scripts/run_lots.py) within each batch and in consecutive numbered slots.
5. [Train a random forest](scripts/run_rf.py) on 24 features measured from each map.
6. [Train a convolutional neural network (CNN)](scripts/run_cnn.py) on the map images.
7. [Set review thresholds](scripts/run_abstain.py) and count wafers sent to an engineer.
8. [Make heat maps](scripts/run_gradcam.py) for the CNN's correct predictions.
9. [Identify disputed labels](scripts/run_label_audit.py), review the maps by hand, and [rescore the models](scripts/run_label_rescore.py).
10. [Train a forest on simulated wafers](scripts/run_synthetic.py) and test it on real ones.
11. [Give the same wafer images to Claude and GPT](scripts/run_vlm.py) with three written prompts.
12. [Draft incident reports](scripts/run_assistant.py) and check every detail against the supplied facts.

> [!IMPORTANT]
> A model that calls every test wafer clean would be 85.2% accurate, yet it would miss every recorded defect.

For 95% confidence intervals, I resampled whole batches 500 times, keeping wafers from the same batch together. I picked forest and CNN settings on validation batches, and an early GPT test led me to [revise the written description of a clean wafer](#vision-language-models).

## Results

<a name="yield-loss-by-pattern"></a>

### Yield loss by pattern

> [!NOTE]
> <sub>chip (die): one chip on a wafer · yield: share of tested chips that pass · excess chip loss: failed chips above the clean-wafer baseline</sub>

Among defect patterns that lost more chips than their clean baselines predicted, three patterns accounted for 69% of the extra failures. The two edge patterns alone made up 47%, about 838,000 chips.

For each map size, I used the median yield of clean-labeled wafers as the baseline. When a map size had fewer than 30 clean examples, I used the overall clean median of 90.2% instead.

- 25.0% from outer rings, failures around the full edge (9,680 wafers, about 444,000 extra failed chips, or 2,566 per 1,000 labeled wafers)
- 22.2% from failures concentrated along one edge (2,277 per 1,000 labeled wafers)
- 21.4% from failures scattered densely across the wafer

![Extra chips lost per 1,000 labeled wafers by defect pattern. The two edge categories rank highest.](figures/yield_pareto.png)

Only 149 maps showed near-total failure (12% median yield), accounting for just 5.3% of positive excess loss. Across all scratched wafers, slightly fewer chips failed than their baselines predicted, placing scratches below zero.

[Full analysis](docs/yield-loss.md)

Sources: results/yield_by_class.csv, figures/yield_pareto.png, DECISIONS.md

<a name="lot-clustering"></a>

### Batch clustering

> [!NOTE]
> <sub>batch (lot): group of wafers processed together · permutation test: shuffles labels to see how often chance matches the real count · slot: numbered wafer position inside a batch</sub>

All eight defect patterns clustered inside production batches. Across 165,591 labeled wafers in 7,025 batches with at least ten labels each, the real count of same-label batch mates was higher than in all 200 cross-batch shuffles for every pattern (permutation p ≈ 0.005).

For densely scattered failures, a wafer averaged 8.69 same-label batch mates, against 0.08 after shuffling (111 times the shuffled average). Mid-radius rings reached 127 times their shuffled average and outer rings 17 times.

![Left, the average number of other wafers with the same pattern in a batch. Right, the rate of matches in the next numbered slot. Both are shown relative to their shuffled averages.](figures/lots_clustering.png)

In consecutive numbered slots, an outer ring was followed by another outer ring 93.6% of the time. Shuffling slots inside each batch still gave 93.2%, so sharing a batch explained nearly all of those back-to-back matches. Localized patches repeated in the next slot 10.6% of the time, against 8.3% after within-batch shuffling.

I flagged [502 of the 7,025 batches](results/lots_excursions.csv) where a single defect pattern appeared on at least half of the labeled wafers.

> [!WARNING]
> The dataset does not record processing order, elapsed time between slots, or how labels were assigned. If a reviewer labeled an entire batch in one sitting, that workflow could inflate apparent clustering inside batches.

[Full analysis](docs/batch-clustering.md)

Sources: results/lots_clustering.csv, results/lots_slot_order.csv, results/lots_excursions.csv, results/lots_excursions_by_class.csv, figures/lots_clustering.png

<a name="root-causes"></a>
<a name="equipment-id-check-first"></a>

### Equipment checks

I'd start equipment follow-up with the 361 outer-ring batches on the list of 502. Spin coating can leave a bead of material around the rim, so if equipment records pointed to a shared coater, I'd compare that bead width against the width of the failed chip band.

> [!WARNING]
> The maps carry no tool, chamber, or recipe history. The [table of possible causes](docs/root_causes.md) gives proposed checks and supporting evidence, and most entries remain engineering hypotheses.

Sources: results/lots_excursions_by_class.csv, docs/root_causes.md

<a name="classifiers"></a>

### Classifiers

> [!NOTE]
> <sub>random forest: combines decisions from many trees on engineered features · CNN: convolutional neural network that reads the map image directly</sub>

On all 25,939 held-out test wafers, the small CNN called fewer than half as many recorded defects clean as the random forest (3.7% against 8.4%), with a slightly higher macro-F1.

The forest uses [24 engineered measurements](src/wm811k/features.py) from each map, including the share of failed chips and the number of clusters of touching failed chips. The CNN reads the wafer image directly.

![CNN predictions by recorded defect pattern. The last column shows the share of each pattern classified as clean.](figures/cnn_confusion.png)

- Random forest: 0.867 macro-F1 (95% interval 0.846 to 0.880), calling 8.4% of recorded defect wafers clean.
- Small CNN (0.58 million weights): 0.877 macro-F1 (0.855 to 0.893), calling 3.7% of recorded defect wafers clean, with three training seeds spanning 0.877 to 0.884.

> [!IMPORTANT]
> The CNN led by 0.010 macro-F1, and the paired 95% interval ran from -0.008 to +0.029, leaving the overall macro-F1 ranking uncertain.

The clearest gains were on scratches and localized patches. Of 179 scratched test wafers, the forest called 27% clean and the CNN 11%, and the CNN's recall on scratches was 12 percentage points higher. Of 540 localized patches, the share called clean fell from 20% with the forest to 8% with the CNN, and the CNN correctly named 18 more per 100.

[Full analysis](docs/classifiers.md)

Sources: results/cnn_summary.csv, results/cnn_seed_spread.csv, results/cnn_val_tuning.csv, results/cnn_minus_rf.csv, results/missed_as_none_rf_vs_cnn.csv, figures/cnn_confusion.png, figures/rf_confusion.png

<a name="review-gate"></a>

### Review gate

> [!NOTE]
> <sub>review threshold: minimum clean score required to clear a wafer without inspection · miss: defective wafer cleared without inspection</sub>

Holding missed defects near 5% on validation batches, the CNN sent 10.3 clean-labeled wafers per 1,000 to human review on the test set versus 19.0 per 1,000 for the random forest. On those same test batches, the CNN cleared 4.8% of recorded defects as clean and the forest cleared 5.1%.

![Left, missed defects versus clean wafers flagged. Right, model score as an engineer takes over more of the least certain cases.](figures/abstain_tradeoff.png)

Under a separate confidence rule that sends the least sure 10% of test wafers to an engineer regardless of predicted label, the CNN reached 0.986 macro-F1 on the 90% it classified automatically.

[Full analysis](docs/review-gate.md)

Sources: results/abstain_operating_points.csv, results/abstain_coverage_test_cnn.csv, figures/abstain_tradeoff.png

<a name="grad-cam"></a>

### Image heat maps

> [!NOTE]
> <sub>Grad-CAM: gradient-weighted class activation mapping, a heat map of image regions contributing to a CNN prediction (starting here as an 8-by-8 grid)</sub>

For seven of the eight patterns, the background outside the wafer carried far less of the Grad-CAM heat map than its share of the image area. I checked up to 300 correct test predictions per defect class.

For center defects, the background took up 22% of the image area but carried only 3% of the heat map signal (medians across wafers). For near-total failures the two shares were close, 20% of the signal against 21% of the area.

In the [fourth example map](#example-maps), the CNN correctly identified an outer ring, and its strongest response sat slightly inward from the failed chips. At 8-by-8 grid resolution I cannot tell whether it picked out individual chips.

[Full analysis](docs/gradcam.md)

Sources: docs/gradcam.md, results/gradcam_summary.csv, figures/gradcam_examples.png

<a name="label-audit"></a>

### Label audit

> [!NOTE]
> <sub>blind review: recording my own call before seeing either model's prediction or my earlier verdict</sub>

Of 24 test wafers where both models agreed with at least 80% confidence against the recorded label, I judged 17 labels wrong when I already knew the models' answers, versus 10 wrong in a later blind review. In only 4 of those 10 cases did my blind reading match the models' proposed correction.

Rescoring with the blind review (setting aside one mixed-pattern wafer) moved macro-F1 only slightly, from 0.867 to 0.870 for the forest and from 0.877 to 0.879 for the CNN. All headline results keep the original dataset labels.

[Full analysis](docs/label-audit.md)

Sources: docs/label-audit.md, results/label_audit_candidates.csv, results/label_rescore_summary.csv

<a name="training-on-simulated-wafers"></a>

### Simulated training data

> [!NOTE]
> <sub>simulator: generates synthetic wafer maps from settings for faults like edge thinning, particle clouds, and scratches</sub>

A random forest trained solely on 27,000 [simulated maps](figures/simulator_examples.png) cleared only 0.4% of real recorded defects as clean, yet it flagged 51% of real clean-labeled wafers as defective. It called 21% of real clean-labeled wafers scratches and 18% outer rings.

![Predictions on real wafers by a forest trained on simulated maps. In the clean row, 18% were called outer rings and 21% scratches.](figures/synthetic_rf_confusion.png)

My simulator scattered background failures independently chip by chip, leaving out the faint lines and rings that appear on real wafers labeled clean.

[Simulator](docs/simulator.md) · [Test on real wafers](docs/synthetic-training.md)

Sources: docs/simulator.md, docs/synthetic-training.md, results/synthetic_rf_test_per_class.csv, figures/simulator_examples.png, figures/synthetic_rf_confusion.png

<a name="vision-language-models"></a>

### Vision-language models

> [!NOTE]
> <sub>vision-language model: AI model reading images and text · zero-shot: image plus written instructions, with no labeled training examples</sub>

Zero-shot vision-language models trailed both trained classifiers on a balanced 180-wafer sample (20 test maps per label). There the CNN led Claude Fable 5.2 by 0.130 macro-F1 (paired 95% interval 0.068 to 0.198). On scratches, though, Fable and GPT-6 Luna recognized all 20 and Claude Opus 5.5 recognized 19, against 15 for the CNN.

- Small CNN: 0.916 macro-F1 (0.877 on the full 25,939-wafer test set)
- Random forest: 0.866
- Claude Fable 5.2: 0.786
- Claude Opus 5.5: 0.718
- GPT-6 Luna: 0.612

An early Luna test exposed a flaw in my prompt. I had described a clean wafer as having "only a few fails", but one chip in ten failed on a typical clean training wafer. Under that rule all three models flagged all 20 clean wafers.

Given the label names alone, Fable recognized 12 of 20 clean wafers. I revised the description and checked it on validation maps, and all three prompts were set before either Claude model ran. The corrected prompt brought Fable's false alarms down to 6, and it flagged every defective wafer, though it mistook 11 of 20 localized patches for edge defects.

[Prompts, scores, and study comparison](docs/vlm.md)

Sources: docs/vlm.md, results/vlm_summary.csv, results/vlm_pairs.csv, results/vlm_paper_style.csv

<a name="triage-assistant"></a>

### Incident reports

> [!NOTE]
> <sub>8D report: Eight Disciplines manufacturing problem-solving format covering problem description, containment, and cause investigation</sub>

I tested two prompts for GPT-6 Luna on the same 54 wafer cases plus 6 extra questions, for 60 responses per prompt. Each case supplied the CNN prediction, wafer yield, and batch summary, and one extra question asked for a machine ID the records never supplied.

An automated checker accepted 60 of 60 drafts when Luna was limited to one [root-cause table row](docs/root_causes.md) and the case facts. It accepted 2 of 60 when Luna drew on its own engineering knowledge.

For wafer 776670, Luna wrote "None implicated by the available data" in the field for suspected process steps. The checker rejected it because that phrase did not appear in the supplied table entry. Passing the check shows that the drafts stuck to the supplied facts, and it says nothing about whether the root-cause table is physically right.

[Questions and scoring rules](docs/triage-assistant.md)

Sources: docs/triage-assistant.md, docs/root_causes.md, results/assistant_summary.csv, results/assistant_checks.csv

## Limits

- Map dimensions are the only way to approximate product when estimating a clean-wafer baseline. Different products can have the same dimensions.
- Labeled wafers had a median yield of 89.4%, compared with 94.8% for unlabeled wafers. Loss per 1,000 labeled wafers therefore cannot be read as a factory-wide rate.
- If the maps were labeled one batch at a time, that could increase the apparent agreement within a batch. The dataset does not record how the labels were assigned.
- The models were tested on held-out batches from this dataset. Performance on another product or at another factory is unknown.
- The report checker tests pattern names, process steps, sources, numbers, and equipment identifiers against the allowed details. A report can pass every check and still give poor advice about what to investigate.

## Usage

### Setup

Use Python 3.12 or later. Download `LSWMD.pkl` from the [WM-811K Kaggle page](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) and put the extracted file (about 2.1 GB) in the folder containing `config.yaml`. From that folder, install the project and run its tests.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### Run order

Run the scripts in order from the same folder, because later scripts read the tables in `results/` produced by earlier ones, and plots go in `figures/`. For the local analysis, run through `run_synthetic.py`. On my Apple M5, each of the four CNN training runs took 30 to 50 minutes, and the script falls back to the CPU when an Apple GPU is unavailable.

<a name="optional-model-benchmarks-and-triage"></a>

The remaining commands run the external model comparisons and incident reports. For Luna and the incident reports, sign in to the Codex CLI, and for Opus and Fable, sign in to the Claude Code CLI with `claude auth login`. I used the CLIs with the ChatGPT and Claude desktop apps and their subscription sign-ins.

```bash
python scripts/run_audit.py
python scripts/run_split.py
python scripts/run_yield.py
python scripts/run_lots.py
python scripts/run_rf.py
python scripts/run_cnn.py
python scripts/run_abstain.py
python scripts/run_gradcam.py
python scripts/run_label_audit.py
python scripts/run_label_rescore.py
python scripts/run_synthetic.py
python scripts/run_vlm.py
python scripts/run_vlm.py --backend opus --prompts raw rules rules_v2
python scripts/run_vlm.py --backend fable --prompts raw rules rules_v2
python scripts/run_assistant.py
```

### Code layout

- [src/wm811k/](src/wm811k/) contains the data loader, analysis, models, simulator, and report checks.
- [scripts/](scripts/) contains one entry point per analysis.
- [tests/](tests/) contains 179 checks, including yield calculations, separation of batches, feature behavior on simulated maps, and unsupported details in reports.
- [config.yaml](config.yaml) holds seeds and thresholds.

## References

- [Engineering case study](https://mehnajjimy.com/projects/wm811k-yield-analysis/)
- M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, "Wafer map failure pattern recognition and similarity ranking for large-scale data sets," *IEEE Transactions on Semiconductor Manufacturing*, 2015.
- [WM-811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), the copy used here.
- Cao and Tao, arXiv 2610.35080, 2026. The [vision-model analysis](docs/vlm.md) compares their GPT-4o results with these tests.
- [Decision log](DECISIONS.md) for analysis choices and alternatives.
- [Root-cause table](docs/root_causes.md) for mechanisms, proposed checks, and sources.

## Terms

- 8D report: Eight Disciplines manufacturing problem-solving report, where steps D2 to D4 describe the problem, contain it, and investigate its cause.
- 95% CI: 95% confidence interval, with endpoints here coming from resampling whole test batches.
- Batch (lot): production batch of wafers processed together.
- Batch bootstrap: drawing whole batches with replacement and recalculating the statistic on each sample.
- Chip (die): one chip on a wafer, where yield is the share of tested chips that pass.
- CNN: convolutional neural network that learns spatial features directly from the wafer image.
- Confusion matrix: grid showing the recorded class in each row and the model's prediction in each column.
- Excess chip loss: failed chips above the estimate from clean-wafer yield, matched by map size where possible.
- Excursion batch: batch in which at least half of the labeled wafers share one defect pattern.
- Grad-CAM: gradient-weighted class activation mapping heat map showing which image regions contributed to a CNN prediction.
- Macro-F1: average of per-class F1 scores across all nine classes with equal weight.
- Permutation test: reassigning labels by chance to see how often shuffled results reach the observed count.
- Random forest: collection of decision trees voting on features measured from each map.
- Recall: share of wafers with a given label that a model identifies correctly.
- Review gate: clean-score threshold below which a wafer gets flagged for human inspection.
- Vision-language model: AI model that takes both images and text as input.
- Zero-shot: model receives task instructions with no worked training examples.

## License

MIT
