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
2. Classifiers on those features: CLIP zero-shot (5 prompt templates), a linear probe and an MLP
   probe. The probes are tuned by grid search; each picks the best validation balanced accuracy
   (mean recall per country).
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

## Train

```bash
uv run train --config config.yaml
```
OR
```bash
uv run train
```

All settings are in [`config.yaml`](config.yaml). `heads` picks the classifier heads to run: any of
`zero_shot`, `linear_probe`, `mlp`, `mlp_seg`, `mlp_seg_cnn`
(`[linear_probe, mlp, mlp_seg, mlp_seg_cnn]` in `config.yaml`).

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
- **`linear_probe`** is the MLP without hidden layers: LayerNorm, then one linear layer from the
  1024-d CLIP features to the countries (softmax regression), with the same loss, τ, optimizer and
  epochs. Of `mlp_grid` it uses only `lr`. Beside `mlp` it shows what the hidden layers add over
  the features alone. Its heads are `linear_probe_tau<τ>`.
- **`mlp_seg`** is the MLP on the CLIP features plus 150 more: the share of each image's pixels in
  each ADE20K class (road, sky, tree, ...), from the frozen `seg_model` (SegFormer-b0). Its heads are
  `mlp_seg_tau<τ>`, beside `mlp_tau<τ>` in `results.csv`. The shares are computed once per image and
  per augmented view (from the augmented image, as CLIP sees it) and cached, and standardized with one std for
  all of them (a per-class std would blow up classes rare in train); the first run takes about 1.5 h
  for 500,000 images.
- **`mlp_seg_cnn`** gives the MLP, beside the CLIP features, a MobileNetV3-Small's 576-d reading of the
  SegFormer map itself (64 × 64, each pixel's class as a learned 16-d vector), so it sees the
  layout of the scene, not only class shares. The MobileNet is trained from scratch together with the
  MLP (same τ, optimizer and epochs, the MobileNet in bf16); an augmented view has the map of its
  augmented image. Its heads are
  `mlp_seg_cnn_tau<τ>`; `predict` does not support them yet. The maps need their own SegFormer pass
  (about 1.5 h, 2 GB cached). Time per epoch is not yet measured with the MobileNet (the ResNet-18
  it replaced took about 100 s, up to 3.4 h per τ at 120 epochs).
- **`augment_views`** adds that many random views of each train image (brightness and contrast,
  blur; never a horizontal flip, which swaps the side of the road). A view's random draws are
  seeded by the file name and view number, so every pass sees the same augmented image: CLIP
  and SegFormer, whose seg inputs then describe that image, not the clean one. Each view is
  one more CLIP pass over train (and SegFormer pass, for a seg head), cached in its own file; val
  and test always use the clean images.
- **Speed**: the CLIP vision tower runs in fp16, compiled (`torch.compile`, about a minute's warm-up
  per pass), about 43 images/s on an RTX 5060 Laptop on battery; the GPU, not image loading, is the
  limit. Features are cached in float16 and the MLP trains on them in fp16 on the GPU, to fit in
  14 GB of RAM and 8 GB of GPU memory.
- **Changing `clip_model`** computes new features (cached per encoder) and needs a new `train`:
  `evaluate` refuses heads saved with another encoder.

Outputs in `outputs/osv5m/`:

| File | Content |
| --- | --- |
| `split_{train,val,test}.csv` | the split |
| `results.csv` | test top-1 and top-5 accuracy, weighted precision, recall, F1, balanced accuracy and macro F1 per head (the last two only over the countries in test) |
| `<head>_classification_report.txt`, `<head>_test_predictions.csv` | each head per country and per image |
| `<head>_confusion_matrix.csv` | image counts, rows = true country, columns = predicted |
| `<head>_tau<τ>_grid_search.csv` | validation scores of every candidate |
| `clip_vitl14_linear_probe_tau<τ>_probe.pt`, `clip_vitl14_mlp_tau<τ>_probe.pt`, `clip_vitl14_mlp_seg_tau<τ>_probe.pt`, `clip_vitl14_mlp_seg_cnn_tau<τ>_probe.pt` | the trained heads (file name after GeoSEAN's `clip_vitl14_mlp_probe.pt`, whatever the encoder) |
| `feature_cache/geolocal__StreetCLIP.npz` | CLIP features, one file per encoder (`/` in `clip_model` becomes `__`), reused by later runs (recomputed when the sample changes) |
| `feature_cache/nvidia__segformer-b0-finetuned-ade-512-512.npz` | class shares of `seg_model`, for `mlp_seg` |
| `feature_cache/nvidia__segformer-b0-finetuned-ade-512-512__map64.npz` | class maps of `seg_model`, 64 × 64 uint8, for `mlp_seg_cnn` |
| `feature_cache/<any file above>__view<n>.npz` | the same for augmented train view n, CLIP's and SegFormer's (delete them after changing `AUGMENT` in `encoder.py`) |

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
  model/segmentation.py         class shares and maps of a frozen SegFormer (cached), for mlp_seg*
  model/probes.py               MLP and linear probes, grid search, saved head files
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
GeoSEAN authors). Default encoder StreetCLIP by Haas, Alberti and Skreta
([arXiv:2302.00275](https://arxiv.org/abs/2302.00275)), CC BY-NC 4.0 (non-commercial). Data from OpenStreetView-5M by Astruc et al. (CVPR 2024), CC BY-SA 4.0; images
from Mapillary.
