"""Train-image augmentations, before and after, at the 336 px input StreetCLIP sees. Each column
uses an end of the range set in model/encoder.py AUGMENTATIONS, so the figure follows the code.
Usage: uv run --with matplotlib python scripts/plot_osv5m_augmentation.py OUTPUT_DIR IMAGE ...
(images under images/<COUNTRY_CODE>/). Writes OUTPUT_DIR/osv5m_augmentation_examples.{png,svg}.
asset/ was drawn with data/osv5m_small/images/{IN/1231063497461633,ZA/1238498646607826,
JP/1474437129601668}.jpg."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from dig_image_project.data.osv5m import country_name
from dig_image_project.model.encoder import AUGMENTATIONS

SIZE = 336  # StreetCLIP's input: shortest side resized to 336, then a centre crop
outdir, images = Path(sys.argv[1]), sys.argv[2:]

jitter, blur = AUGMENTATIONS["color_jitter"](SIZE), AUGMENTATIONS["gaussian_blur"](SIZE)
(b_lo, b_hi), (c_lo, c_hi) = jitter.brightness, jitter.contrast
k, s_hi = blur.kernel_size, blur.sigma[1]


def jittered(im, b, c):
    return F.adjust_contrast(F.adjust_brightness(im, b), c)


def blurred(im):
    return F.gaussian_blur(im, k, [s_hi, s_hi])


columns = {
    "Original\n\n": lambda im: im,
    f"Color jitter, low end\nbrightness ×{b_lo:g}\ncontrast ×{c_lo:g}": lambda im: (
        jittered(im, b_lo, c_lo)
    ),
    f"Color jitter, high end\nbrightness ×{b_hi:g}\ncontrast ×{c_hi:g}": lambda im: (
        jittered(im, b_hi, c_hi)
    ),
    f"Gaussian blur, high end\nσ = {s_hi:g}\n{k[0]}×{k[1]} kernel": blurred,
    "Jitter + blur\nhigh-end jitter,\nthen blur": lambda im: blurred(
        jittered(im, b_hi, c_hi)
    ),
}
seen = v2.Compose(
    [v2.Resize(SIZE, interpolation=v2.InterpolationMode.BICUBIC), v2.CenterCrop(SIZE)]
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 9,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)
fig, axes = plt.subplots(
    len(images), len(columns), figsize=(1.6 * len(columns), 1.6 * len(images) + 0.3)
)
for r, path in enumerate(images):
    image = Image.open(path).convert("RGB")
    for c, (title, augment) in enumerate(columns.items()):
        ax = axes[r, c]
        # Augmented at full size, as in training; the resize comes after, as in the processor.
        ax.imshow(seen(augment(image)))
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=8)
        if c == 0:
            ax.set_ylabel(country_name(Path(path).parent.name), fontsize=8)
fig.subplots_adjust(wspace=0.04, hspace=0.04)
outdir.mkdir(parents=True, exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(outdir / f"osv5m_augmentation_examples.{ext}", dpi=200)
print("Wrote", outdir / "osv5m_augmentation_examples.{png,svg}")
