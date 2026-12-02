# dig-image-project

Country-level image geolocation for the 11 ASEAN countries (BN, ID, KH, LA, MM, MY, PH, SG, TH,
TL, VN). This is the classification part of
[GeoSEAN: Explainable Country-Level Image Geolocation for ASEAN Regions](https://arxiv.org/abs/2607.12284),
adapted from [0xRafie/geosean](https://github.com/0xRafie/geosean):

1. A frozen CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) turns each image into a 1024-d feature
   (pooled output of the vision tower).
2. Three classifiers on those features: CLIP zero-shot (5 prompt templates), LightGBM (8-candidate
   grid) and an MLP probe (32-candidate grid). Each grid picks the best validation accuracy.
3. Test accuracy and weighted precision, recall and F1, plus a confusion matrix for the MLP.

Paper results on the 972 test images:

| Classifier | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| CLIP zero-shot | 62.45 | 65.69 | 62.45 | 61.27 |
| LightGBM | 82.82 | 83.18 | 82.82 | 82.83 |
| MLP | 85.91 | 86.14 | 85.91 | 85.91 |

## Setup

```bash
uv sync
```

A CUDA GPU is used when available. CLIP weights (~1.7 GB) download from Hugging Face on first use.

## Data

Both copies have `metadata.csv` (`file_name`, `country_code`, `country_name`, `label`) and
`images/<COUNTRY_CODE>/`.

- **Kaggle copy, reproduces the paper split** (`split_strategy: source_sequence_aware`, 3,392 / 486 /
  972 images). Its file names keep the source and sequence number (`images/TH/TH_geoguessr_0060.jpg`),
  which the split uses so that neighbouring frames never land in different splits. Needs a Kaggle
  API token:
  ```bash
  kaggle datasets download danzarchive/asean-geolocation -p data/asean-geolocation --unzip
  ```
- **Hugging Face copy**, same images with neutral names. Set `data_dir: data/geosean-hf` and
  `split_strategy: stratified` in `config.yaml`:
  ```bash
  uv run hf download 0xRafie/geosean --repo-type dataset --local-dir data/geosean-hf
  ```

## Train and evaluate

```bash
uv run dig-image-project train --config config.yaml
```

All settings are in [`config.yaml`](config.yaml) (values of the paper run). Outputs in `outputs/`:

| File | Content |
| --- | --- |
| `split_{train,val,test}.csv` | the split |
| `lightgbm_grid_search.csv`, `mlp_grid_search.csv` | validation scores of every candidate |
| `results.csv` | test accuracy, precision, recall, F1 per classifier |
| `classification_report.txt`, `confusion_matrix.png`, `test_predictions.csv` | MLP per country and per image |
| `clip_vitl14_mlp_probe.pt` | the MLP probe, in the format of GeoSEAN's released probe |
| `feature_cache/` | CLIP features, reused by later runs |

## Predict

```bash
uv run dig-image-project predict photo1.jpg photo2.jpg --top-k 3
```

`--probe` defaults to `outputs/clip_vitl14_mlp_probe.pt`. The paper's released probe works too:

```bash
uv run hf download 0xRafie/geosean --local-dir data/weights
uv run dig-image-project predict photo.jpg --probe data/weights/clip_vitl14_mlp_probe.pt
```

## Layout

```
config.yaml                     settings
src/dig_image_project/
  __init__.py                   CLI: train, predict
  config.py                     Config, loaded from config.yaml
  data.py                       metadata.csv and the 70/10/20 split
  encoder.py                    CLIP features (cached) and the zero-shot baseline
  probes.py                     MLP probe, LightGBM, grid search
  train.py                      the training and evaluation pipeline
tests/                          uv run pytest
```

Not included from the paper: the explainability part (attention rollout, YOLO26 object detection,
EBPG overlap metrics).

## Credits

Method, settings and split from GeoSEAN by Muhamad Syukron, Danish Rafie Ekaputra and Tintrim Dwi
Ary Widhianingsih ([code](https://github.com/0xRafie/geosean), MIT License, Copyright (c) 2026
GeoSEAN authors). `tests/fixtures/paper_test_files.txt` comes from that repository. The dataset
and released probe have their own terms; see their Hugging Face cards.
