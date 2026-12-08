"""Image-processed copies of the data folder, for `preprocess`.

Each method reads every image in <data_dir>/metadata.csv and writes the processed image, under the
same file name, to <data_dir>_<method>/, with a copy of metadata.csv and a config.yaml for train and
evaluate. That config gets its own output_dir and cache_dir: the CLIP feature cache is keyed by file
name, which every variant shares, so a shared cache would hand one variant another's features.

Methods (OpenCV, on the full-size BGR image):
- clahe: contrast-limited adaptive histogram equalisation of the lightness channel (LAB), so signs
  and road markings in shade or haze stand out without shifting colours.
- sharpen: unsharp mask, for crisper text, road markings and edges.
- denoise: non-local means, which removes sensor noise and JPEG blocking but keeps edges.
- segment: SegFormer (trained on Cityscapes) labels every pixel; the static scene (road, sidewalk,
  building, wall, fence, pole, traffic light and sign, vegetation, terrain) is kept, and sky,
  people and vehicles are filled with CLIP's mean colour, so the encoder sees only the scene.
"""

import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from dig_image_project.config import Config
from dig_image_project.data.dataset import load_metadata
from dig_image_project.model.encoder import DEVICE

# b0: the smallest SegFormer, so it runs on a CPU.
SEG_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
KEEP = {
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
}
# CLIP's normalisation mean (RGB 0.481, 0.458, 0.408) in BGR: a filled pixel becomes ~0 for CLIP.
FILL = np.array([104, 117, 123], np.uint8)


def clahe(img: np.ndarray) -> np.ndarray:
    light, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)


def sharpen(img: np.ndarray) -> np.ndarray:
    # Unsharp mask: add back half of what a Gaussian blur (sigma 2) takes away.
    return cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 2), -0.5, 0)


def denoise(img: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5)


FILTERS = {"clahe": clahe, "sharpen": sharpen, "denoise": denoise}


def segmenter():
    """Load SegFormer; return segment(img), the image with every pixel outside KEEP set to FILL."""
    processor = AutoImageProcessor.from_pretrained(SEG_MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL).eval()
    model.to(DEVICE)
    keep = [i for i, name in model.config.id2label.items() if name in KEEP]
    assert len(keep) == len(KEEP), f"labels not in {SEG_MODEL}: {model.config.id2label}"

    @torch.no_grad()
    def segment(img: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(DEVICE)
        labels = processor.post_process_semantic_segmentation(
            model(**inputs), target_sizes=[img.shape[:2]]
        )[0]
        return np.where(np.isin(labels.cpu().numpy(), keep)[..., None], img, FILL)

    return segment


def preprocess(cfg: Config, method: str) -> Path:
    """Write <data_dir>_<method>/ (images, metadata.csv, config.yaml). Returns its config.yaml."""
    df = load_metadata(cfg.data_dir)  # also checks that every image is on disk
    out_dir = f"{cfg.data_dir}_{method}"  # not str(Path): keeps the config's slashes
    out = Path(out_dir)
    process = FILTERS[method] if method in FILTERS else segmenter()
    # shortcut: images already written are skipped (a rerun resumes); delete the folder after changing a method.
    todo = [
        (src, out / f)
        for src, f in zip(df["image_path"], df["file_name"])
        if not (out / f).exists()
    ]

    def run(job: tuple[str, Path]) -> None:
        src, dest = job
        # imdecode, not imread: imread cannot open non-ASCII paths on Windows.
        img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot decode {src}")
        _, jpg = cv2.imencode(".jpg", process(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        jpg.tofile(part)
        part.replace(dest)  # never a half-written .jpg, which a rerun would skip

    # OpenCV releases the GIL, so the filters run on threads; the model uses torch's own threads.
    with ThreadPoolExecutor(1 if method == "segment" else 8) as pool:
        list(tqdm(pool.map(run, todo), total=len(todo), desc=method))
    shutil.copy(Path(cfg.data_dir) / "metadata.csv", out / "metadata.csv")

    variant = asdict(cfg) | {
        "data_dir": out_dir,
        "output_dir": f"{cfg.output_dir}_{method}",
        "cache_dir": f"{cfg.output_dir}_{method}/feature_cache",
    }
    path = out / "config.yaml"
    path.write_text(yaml.safe_dump(variant, sort_keys=False))
    return path
