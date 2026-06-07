# Experiment Scripts

This folder contains two experiment scripts.

## experiment.m

Use this script for standard single-label datasets.

- Use it when `gnd` is already a single class-label vector.
- It reads the algorithm list from `experiment.json`.
- It runs feature selection for each dataset and saves the results.

## multilabel_ovr_experiment.m

Use this script for multi-label text datasets such as Enron, Medical, and Langlog.

- It converts each label into a binary one-vs-rest single-label task.
- Samples with the target label are treated as the positive class, and all other samples are treated as the negative class.
- Highly imbalanced labels are skipped.
- It reads the algorithm list from `experiment.json`.
- Results are saved in the `results_ml/` folder.

In short, `experiment.m` is for original single-label datasets, while `multilabel_ovr_experiment.m` is for converting multi-label datasets into binary single-label tasks before running the experiments.

# Aggregation Scripts

## aggregate_singlelabel_results.m

Use this script to aggregate results from standard single-label experiments.

- It reads experiment outputs from `results_sl/`.
- It uses the original datasets in `sl_data/` when needed.
- It saves the summary as `results_sl_summary.json`.

## aggregate_multilabel_ovr_results.m

Use this script to aggregate results from multi-label one-vs-rest experiments.

- It reads binary label-task outputs from `results_ml/`.
- It merges label-level tasks back into their original dataset names.
- It saves the summary as `results_ml_summary.json`.

