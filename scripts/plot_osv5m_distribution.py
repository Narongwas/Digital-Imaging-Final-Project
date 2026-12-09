"""OSV-5M images per country, sorted, before the per-country cap (paper style).
Usage: uv run --with matplotlib python scripts/plot_osv5m_distribution.py \
    scripts/osv5m_train_counts.json asset [scripts/osv5m_test_counts.json]
Run from the project root (reads config.yaml). Draws train.csv (train + val), or with the test
counts test.csv, into OUTPUT_DIR/osv5m_country_distribution.* or osv5m_test_country_distribution.*."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.ticker import FuncFormatter, LogLocator

src, outdir = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as f:
    counts = train_counts = json.load(f)["counts"]
test = len(sys.argv) > 3
if test:
    with open(sys.argv[3], encoding="utf-8") as f:
        counts = json.load(f)["counts"]
prefix = "osv5m_test_" if test else "osv5m_"
items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
codes = [k for k, _ in items]
vals = [v for _, v in items]
n = len(vals)


def cap_for(counts, t):
    lo, hi = 0, max(counts)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(x, mid) for x in counts) <= t:
            lo = mid
        else:
            hi = mid - 1
    return lo


with open("config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
# Sized and filtered as prepare-data does: train + val take num_images * (train_size + val_size)
# from train.csv; test takes the rest from test.csv, minus the countries train.csv lacks.
pool_size = round(cfg["num_images"] * (cfg["train_size"] + cfg["val_size"]))
if test:
    kept = {k: v for k, v in counts.items() if k in train_counts}
    cap = cap_for(list(kept.values()), cfg["num_images"] - pool_size)
else:
    kept, cap = counts, cap_for(list(counts.values()), pool_size)

names = {
    "US": "United States",
    "DE": "Germany",
    "FR": "France",
    "RU": "Russia",
    "JP": "Japan",
    "PF": "French Polynesia",
    "SX": "Sint Maarten",
    "AW": "Aruba",
    "BQ": "Caribbean Netherlands",
    "ER": "Eritrea",
    "AU": "Australia",
    "BR": "Brazil",
    "CA": "Canada",
    "MF": "Saint Martin",
    "AI": "Anguilla",
    "VA": "Vatican City",
    "SY": "Syria",
}
top, bottom = list(range(5)), list(range(n - 5, n))

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif"],  # same metrics as Times
        "font.size": 8,
        "axes.linewidth": 0.6,
        "ytick.direction": "out",  # out: ticks stay off the bars
        "ytick.right": True,
        "ytick.major.width": 0.6,
        "ytick.minor.width": 0.4,
        "ytick.major.size": 3,
        "ytick.minor.size": 1.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)
fig, ax = plt.subplots(figsize=(7.16, 2.7))
ax.bar(
    range(n),
    vals,
    width=0.78,
    linewidth=0,
    color=["black" if i in top or i in bottom else "#a6a6a6" for i in range(n)],
)
ax.set_yscale("log")
ax.set_ylim(0.7, 3e6)
ax.set_xlim(-1, n)
ax.yaxis.set_major_locator(LogLocator(base=10))
ax.yaxis.set_major_formatter(
    FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else "")
)
ax.set_xticks([])
ax.set_ylabel("Number of images")
ax.set_xlabel(f"{n} countries")

ax.axhline(cap, color="black", lw=0.8, ls=(0, (4, 2)))
ax.text(
    n - 3, cap / 1.35, f"per-country cap = {cap:,}", ha="right", va="top", fontsize=7
)


def block(x0, title, idx, width=0.235, y0=0.965, step=0.062):
    ax.text(
        x0, y0, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="top"
    )
    for r, i in enumerate(idx, 1):
        y = y0 - r * step
        ax.text(
            x0,
            y,
            names.get(codes[i], codes[i]),
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )
        ax.text(
            x0 + width,
            y,
            f"{vals[i]:,}",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
            ha="right",
        )


block(0.47, "Most images", top)
block(0.745, "Fewest images", bottom)
fig.savefig(f"{outdir}/{prefix}country_distribution.png", dpi=300)
plt.rcParams["svg.fonttype"] = "none"  # keep text as editable text, not outlines
fig.savefig(f"{outdir}/{prefix}country_distribution.svg")
print("bottom", [(codes[i], vals[i]) for i in range(n - 7, n)])
