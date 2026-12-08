# dig-image-project

Country-level image geolocation worldwide, on a sample of
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (OSV-5M, street-level images
from Mapillary, ~220 countries). The method is the classification part of
[GeoSEAN](https://arxiv.org/abs/2607.12284), adapted from
[0xRafie/geosean](https://github.com/0xRafie/geosean):

1. A frozen CLIP encoder turns each image into a 1024-d feature (pooled output of the vision
   tower). The default is [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP)
   (`geolocal/StreetCLIP`): CLIP ViT-L/14 at 336 px, further trained on street-level images for
   geolocation. GeoSEAN's `openai/clip-vit-large-patch14` (224 px) also works: set `clip_model`.
2. Three classifiers on those features: CLIP zero-shot (5 prompt templates), LightGBM and an MLP
   probe. LightGBM and the MLP are tuned by grid search; each picks the best validation balanced
   accuracy (mean recall per country).
3. Test top-1 and top-5 accuracy, weighted precision, recall and F1, balanced accuracy and macro F1,
   a per-country report and a confusion matrix.

## Setup

```bash
uv sync
```

A CUDA GPU is used when available. CLIP weights (~1.7 GB) download from Hugging Face on first use.

## Data

```bash
uv run prepare-data --config config.yaml
```

Samples `num_images` images (300,000 in `config.yaml`) from every country in OSV-5M and writes
`data/osv5m/metadata.csv` (`file_name`, `country_code`, `country_name`, `label`, `sequence`,
`split`) and `data/osv5m/images/<COUNTRY_CODE>/<id>.jpg`:

- **Split** 70/15/15 (`train_size`, `val_size`). Train and val come from OSV-5M's `train.csv`,
  test from its `test.csv`; the two share no Mapillary sequence. Val takes whole sequences, so
  neighbouring frames never land in both train and val.
- **Per country**, each part takes up to the same number of images, at random: small countries
  keep all theirs, large ones are cut to that cap (at 300,000: 1,718 for train+val, 337 for test; 222 countries).
  Countries found only in `test.csv` (KY, TO, TV) are left out.
- **Download**: only the sampled images (~50 KB each, ~15 GB for 300,000), read straight out of
  OSV-5M's zips; the metadata CSVs (~3 GB) are cached by Hugging Face. Images already on disk are
  skipped, so a rerun resumes, and a larger `num_images` keeps the earlier sample and adds to it.

For a quick run on a CPU, [`config.small.yaml`](config.small.yaml) is the same settings with
5,000 images in `data/osv5m_small` and `outputs/osv5m_small`.

## Preprocessing

```bash
uv run preprocess clahe sharpen denoise segment --config config.small.yaml
```

Writes a processed copy of `data_dir` per method to `<data_dir>_<method>/` (same file names, same
`metadata.csv`) with a `config.yaml` that has its own `output_dir` and `cache_dir`, then prints the
`train` command for it. The own cache matters: features are cached by file name, which every
variant shares.

| Method | What it does |
| --- | --- |
| `clahe` | contrast-limited adaptive histogram equalisation of lightness (LAB), for signs and markings in shade or haze |
| `sharpen` | unsharp mask (sigma 2, amount 0.5), for crisper text and edges |
| `denoise` | OpenCV non-local means, removes noise and JPEG blocking but keeps edges |
| `segment` | SegFormer-B0 (Cityscapes) keeps road, sidewalk, building, wall, fence, pole, traffic light/sign, vegetation, terrain; sky, people and vehicles become CLIP's mean colour |

Images already written are skipped, so delete a variant's folder after changing its method.

## Train

```bash
uv run train --config config.yaml
```
OR
```bash
uv run train
```

All settings are in [`config.yaml`](config.yaml). `heads` picks the classifier heads to run: any of
`zero_shot`, `lightgbm`, `mlp` (`[zero_shot, mlp]` in `config.yaml`).

- **MLP**: 1 candidate per τ (`hidden_dim` 512, 2 layers, SiLU, dropout 0.2, lr 5e-4), AdamW, up to 120 epochs.
  `ReduceLROnPlateau` lowers the learning rate when validation loss stalls; early stopping ends a
  candidate after 30 epochs without a better validation balanced accuracy, keeping its best epoch.
  `mlp_optimizer` and `mlp_scheduler` take any class in `torch.optim` and
  `torch.optim.lr_scheduler`.
- **`mlp_logit_adjust_tau`**: the MLP trains with logit-adjusted cross-entropy
  ([Menon et al.](https://arxiv.org/abs/2007.07314)): logits + τ·log(share of each country in
  train) in the loss, plain logits at prediction, so rare countries are predicted more often.
  `0` is plain cross-entropy, `1` the paper's default. Each listed value is its own MLP head,
  `mlp_tau<τ>`: `[0, 1]` in `config.yaml` trains `mlp_tau0` and `mlp_tau1`, each with its own
  grid search and saved probe, side by side in `results.csv`.
- **LightGBM** grows one tree per class per round, so its grid is cut to one candidate. It runs on
  the GPU through OpenCL; set `device_type: [cpu]` without an OpenCL driver.
- **`augment_views`** adds that many random views of each train image (random crop, brightness and
  contrast, blur; never a horizontal flip, which swaps the side of the road). Each view is one more
  CLIP pass over train, cached in its own file; val and test always use the clean images.
- **Changing `clip_model`** computes new features (cached per encoder) and needs a new `train`:
  `evaluate` refuses heads saved with another encoder.

Outputs in `outputs/osv5m/`:

| File | Content |
| --- | --- |
| `split_{train,val,test}.csv` | the split |
| `results.csv` | test top-1 and top-5 accuracy, weighted precision, recall, F1, balanced accuracy and macro F1 per head (the last two only over the countries in test) |
| `<head>_classification_report.txt`, `<head>_test_predictions.csv` | each head per country and per image |
| `<head>_confusion_matrix.csv` | image counts, rows = true country, columns = predicted |
| `lightgbm_grid_search.csv`, `mlp_tau<τ>_grid_search.csv` | validation scores of every candidate |
| `clip_vitl14_mlp_tau<τ>_probe.pt`, `lightgbm_head.pkl` | the trained heads (file name after GeoSEAN's `clip_vitl14_mlp_probe.pt`, whatever the encoder) |
| `feature_cache/geolocal__StreetCLIP.npz` | CLIP features, one file per encoder (`/` in `clip_model` becomes `__`), reused by later runs (recomputed when the sample changes) |
| `feature_cache/geolocal__StreetCLIP__aug<n>.npz` | features of augmented train view n (delete them after changing the augmentation) |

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
uv run python tests/test_preprocess.py
```

## Formatting

CI runs `ruff check` and `ruff format --check`. Fix what ruff can before pushing:

```bash
uvx ruff check --fix && uvx ruff format
```

## Layout

```
config.yaml                     settings
config.small.yaml               the same with 5,000 images, for quick runs
src/dig_image_project/
  __init__.py                   predict code, kept for later (no script yet)
  config.py                     Config, loaded from config.yaml
  data/osv5m.py                 OSV-5M sampling, split and download (prepare-data)
  data/dataset.py               metadata.csv, its split and CLIP features (train and evaluate)
  data/preprocess.py            CLAHE, sharpen, denoise, segment variants (preprocess)
  model/encoder.py              CLIP features (cached) and the zero-shot baseline
  model/probes.py               MLP probe, LightGBM, grid search, saved head files
  training/train.py             training pipeline (ends with an evaluation)
  evaluation/evaluate.py        evaluation of the saved heads on the test split
  scripts/run_prepare.py        `uv run prepare-data`
  scripts/run_train.py          `uv run train`
  scripts/run_eval.py           `uv run evaluate`
  scripts/run_preprocess.py     `uv run preprocess`
tests/test_data.py              sampling and val split checks
tests/test_preprocess.py        filter and variant folder checks
```

## Credits

Method and model settings from GeoSEAN by Muhamad Syukron, Danish Rafie Ekaputra and Tintrim Dwi
Ary Widhianingsih ([code](https://github.com/0xRafie/geosean), MIT License, Copyright (c) 2026
GeoSEAN authors). Default encoder StreetCLIP by Haas, Alberti and Skreta
([arXiv:2302.00275](https://arxiv.org/abs/2302.00275)), CC BY-NC 4.0 (non-commercial). Data from OpenStreetView-5M by Astruc et al. (CVPR 2024), CC BY-SA 4.0; images
from Mapillary.
