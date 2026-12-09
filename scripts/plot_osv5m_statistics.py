"""OSV-5M statistics before and after the per-country cap, drawn as a paper-style (booktabs) table.
Usage: uv run --with matplotlib python scripts/plot_osv5m_statistics.py \
    scripts/osv5m_train_counts.json asset [scripts/osv5m_test_counts.json]
Run from the project root (reads config.yaml). Writes OUTPUT_DIR/osv5m_statistics_table.{png,svg}
for train + val (train.csv), or with the test counts OUTPUT_DIR/osv5m_test_statistics_table.*."""

import json
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

src, outdir = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as f:
    counts = train_counts = json.load(f)["counts"]
test = len(sys.argv) > 3
if test:
    with open(sys.argv[3], encoding="utf-8") as f:
        counts = json.load(f)["counts"]
prefix = "osv5m_test_" if test else "osv5m_"


def cap_for(values, total):
    """Largest per-country cap whose capped counts sum to at most total (same as the repo)."""
    lo, hi = 0, max(values)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(x, mid) for x in values) <= total:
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
capped = {k: min(v, cap) for k, v in kept.items()}


def stats(c):
    v = sorted(c.values(), reverse=True)
    n, total = len(v), sum(v)
    mean, sd = total / n, st.pstdev(v)
    return {
        "total": total,
        "n": n,
        "max": v[0],
        "nmax": sum(x == v[0] for x in v),
        "min": v[-1],
        "nmin": sum(x == v[-1] for x in v),
        "median": st.median(v),
        "mean": mean,
        "sd": sd,
        "top5": 100 * sum(v[:5]) / total,
    }


b, a = stats(counts), stats(capped)


def g(x):
    return f"{x:,.0f}"


rows = [
    ("Size", None, None),
    ("Images", g(b["total"]), g(a["total"])),
    ("Countries", g(b["n"]), g(a["n"])),
    ("Images per country", None, None),
    (
        "Max. images per country",
        f"{g(b['max'])} (United States)",
        f"{g(a['max'])} ({a['nmax']} {'country' if a['nmax'] == 1 else 'countries'})",
    ),
    (
        "Min. images per country",
        f"{g(b['min'])} ({b['nmin']} {'country' if b['nmin'] == 1 else 'countries'})",
        f"{g(a['min'])} ({a['nmin']} {'country' if a['nmin'] == 1 else 'countries'})",
    ),
    ("Median images per country", f"{b['median']:,.1f}", f"{a['median']:,.1f}"),
    (
        "Mean ± SD per country",
        f"{g(b['mean'])} ± {g(b['sd'])}",
        f"{g(a['mean'])} ± {g(a['sd'])}",
    ),
    ("Imbalance", None, None),
    (
        "Max / min ratio",
        f"{g(b['max'] / b['min'])} : 1",
        f"{g(a['max'] / a['min'])} : 1",
    ),
    (
        "Coefficient of variation",
        f"{b['sd'] / b['mean']:.2f}",
        f"{a['sd'] / a['mean']:.2f}",
    ),
    ("Share of top-5 countries", f"{b['top5']:.2f}%", f"{a['top5']:.2f}%"),
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif"],  # same metrics as Times
        "font.size": 9,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)
# IEEE-style table as in GeoSEAN: caption above, top/header/bottom rules, centred value columns,
# a thin rule between groups instead of group headings.
W, lh = 4.8, 0.19
xl, xr = 0.05, W - 0.05  # rule ends
cb, ca = 2.62, 4.02  # centres of the Before cap and After cap columns
fig = plt.figure(figsize=(W, 4))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")


def rule(y, lw):
    ax.plot([xl, xr], [y, y], color="black", lw=lw, solid_capstyle="butt")


y = 0.05
rule(y, 0.9)
for x, text, ha in (
    (xl + 0.04, "Statistic", "left"),
    (cb, "Before cap", "center"),
    (ca, "After cap", "center"),
):
    ax.text(x, y + 0.15, text, ha=ha, va="center", fontweight="bold")
y += 0.3
rule(y, 0.5)
y += 0.03
for i, (label, before, after) in enumerate(rows):
    if before is None:  # group boundary
        if i:
            y += 0.04
            ax.plot([xl, xr], [y, y], color="#8c8c8c", lw=0.35)
            y += 0.03
        continue
    y += lh
    ax.text(xl + 0.04, y - lh / 2, label, va="center")
    ax.text(cb, y - lh / 2, before, va="center", ha="center")
    ax.text(ca, y - lh / 2, after, va="center", ha="center")
y += 0.06
rule(y, 0.9)
fig.set_size_inches(W, y + 0.05)
ax.set_xlim(0, W)
ax.set_ylim(y + 0.05, 0)

fig.savefig(f"{outdir}/{prefix}statistics_table.png", dpi=300)
fig.savefig(f"{outdir}/{prefix}statistics_table.svg")
print("cap", cap, "rows", len(rows))
