# dig-image-project

Country-level image geolocation worldwide, on a sample of
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (OSV-5M, street-level images
from Mapillary, ~220 countries). The method is the classification part of
[GeoSEAN](https://arxiv.org/abs/2607.12284), adapted from
[0xRafie/geosean](https://github.com/0xRafie/geosean):

1. A frozen CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) turns each image into a 1024-d feature
   (pooled output of the vision tower).
2. Three classifiers on those features: CLIP zero-shot (5 prompt templates), LightGBM and an MLP
   probe (32-candidate grid). Each grid picks the best validation accuracy.
3. Test top-1 and top-5 accuracy and weighted precision, recall and F1, a per-country report and a confusion
   matrix.

## Setup

```bash
uv sync
```

A CUDA GPU is used when available. CLIP weights (~1.7 GB) download from Hugging Face on first use.

## Data

```bash
uv run prepare-data --config config.yaml
```

Samples `num_images` images (100,000 by default) from every country in OSV-5M and writes
`data/osv5m/metadata.csv` (`file_name`, `country_code`, `country_name`, `label`, `sequence`,
`split`) and `data/osv5m/images/<COUNTRY_CODE>/<id>.jpg`:

- **Split** 70/10/20 (`train_size`, `val_size`). Train and val come from OSV-5M's `train.csv`,
  test from its `test.csv`; the two share no Mapillary sequence. Val takes whole sequences, so
  neighbouring frames never land in both train and val.
- **Per country**, each part takes up to the same number of images, at random: small countries
  keep all theirs, large ones are cut to that cap (at 100,000: 455 for train+val, 116 for test).
  Countries found only in `test.csv` (KY, TO, TV) are left out.
- **Download**: only the sampled images (~50 KB each, ~5 GB for 100,000), read straight out of
  OSV-5M's zips; the metadata CSVs (~3 GB) are cached by Hugging Face. Images already on disk are
  skipped, so a rerun resumes, and a larger `num_images` keeps the earlier sample and adds to it.

## Train

```bash
uv run train --config config.yaml
```
OR
```bash
uv run train
```

All settings are in [`config.yaml`](config.yaml). `heads` picks the classifier heads to run: any of
`zero_shot`, `lightgbm`, `mlp`. LightGBM grows one tree per class per round, so its grid is cut to
one candidate. Outputs in `outputs/osv5m/`:

| File | Content |
| --- | --- |
| `split_{train,val,test}.csv` | the split |
| `results.csv` | test top-1 and top-5 accuracy, precision, recall, F1 per head |
| `<head>_classification_report.txt`, `<head>_test_predictions.csv` | each head per country and per image |
| `<head>_confusion_matrix.csv` | image counts, rows = true country, columns = predicted |
| `lightgbm_grid_search.csv`, `mlp_grid_search.csv` | validation scores of every candidate |
| `clip_vitl14_mlp_probe.pt`, `lightgbm_head.pkl` | the trained heads |
| `feature_cache/` | CLIP features, reused by later runs (recomputed when the sample changes) |

## Evaluate

`train` already evaluates once it has fit the heads. To score the saved heads again without
retraining:

```bash
uv run evaluate --config config.yaml
```
OR
```bash
uv run evaluate
```

It reads the split from `metadata.csv`, loads the heads in `heads` from `output_dir` and rewrites
`results.csv` and the per-head report, confusion matrix and predictions.

If a config cannot be loaded (missing file, bad YAML, missing or unknown keys, unknown heads),
`prepare-data`, `train` and `evaluate` log the reason and exit with code 1.

## Tests

```bash
uv run python tests/test_data.py
```

## Formatting

CI runs `ruff check` and `ruff format --check`. Fix what ruff can before pushing:

```bash
uvx ruff check --fix && uvx ruff format
```

## Layout

```
config.yaml                     settings
src/dig_image_project/
  __init__.py                   predict code, kept for later (no script yet)
  config.py                     Config, loaded from config.yaml
  data/osv5m.py                 OSV-5M sampling, split and download (prepare-data)
  data/dataset.py               metadata.csv, its split and CLIP features (train and evaluate)
  model/encoder.py              CLIP features (cached) and the zero-shot baseline
  model/probes.py               MLP probe, LightGBM, grid search, saved head files
  training/train.py             training pipeline (ends with an evaluation)
  evaluation/evaluate.py        evaluation of the saved heads on the test split
  scripts/run_prepare.py        `uv run prepare-data`
  scripts/run_train.py          `uv run train`
  scripts/run_eval.py           `uv run evaluate`
tests/test_data.py              sampling and val split checks
```

## Credits

Method and model settings from GeoSEAN by Muhamad Syukron, Danish Rafie Ekaputra and Tintrim Dwi
Ary Widhianingsih ([code](https://github.com/0xRafie/geosean), MIT License, Copyright (c) 2026
GeoSEAN authors). Data from OpenStreetView-5M by Astruc et al. (CVPR 2024), CC BY-SA 4.0; images
from Mapillary.
