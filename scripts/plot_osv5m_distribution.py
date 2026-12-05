"""OSV-5M train split: images per country, sorted, before the per-country cap (paper style).
Usage: python scripts/plot_osv5m_distribution.py asset/osv5m_train_counts.json asset"""
import sys, json, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter

src, outdir = sys.argv[1], sys.argv[2]
d = json.load(open(src, encoding="utf-8"))
items = sorted(d["counts"].items(), key=lambda x: (-x[1], x[0]))
codes = [k for k, _ in items]; vals = [v for _, v in items]
total, n = sum(vals), len(vals)

def cap_for(counts, t):
    lo, hi = 0, max(counts)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(x, mid) for x in counts) <= t: lo = mid
        else: hi = mid - 1
    return lo
cap = cap_for(vals, round(400000 * 0.85))
mid = sorted(vals); median = (mid[n // 2 - 1] + mid[n // 2]) / 2

with open(f"{outdir}/osv5m_train_country_counts.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["rank", "country_code", "images", "share_percent", "sequences"])
    for i, (k, v) in enumerate(items, 1):
        w.writerow([i, k, v, round(100 * v / total, 4), d["sequences"][k]])

names = {"US": "United States", "DE": "Germany", "FR": "France", "RU": "Russia", "JP": "Japan",
         "PF": "French Polynesia", "SX": "Sint Maarten", "AW": "Aruba",
         "BQ": "Caribbean Netherlands", "ER": "Eritrea"}
top, bottom = list(range(5)), list(range(n - 5, n))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 8,
    "axes.linewidth": 0.6, "ytick.direction": "in", "ytick.right": True,
    "ytick.major.width": 0.6, "ytick.minor.width": 0.4, "ytick.major.size": 3,
    "ytick.minor.size": 1.5, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
fig, ax = plt.subplots(figsize=(7.16, 2.7))
ax.bar(range(n), vals, width=0.78, linewidth=0,
       color=["black" if i in top or i in bottom else "#a6a6a6" for i in range(n)])
ax.set_yscale("log"); ax.set_ylim(0.7, 3e6); ax.set_xlim(-1, n)
ax.yaxis.set_major_locator(LogLocator(base=10))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else ""))
ax.set_xticks([])
ax.set_ylabel("Images (log scale)")
ax.set_xlabel(f"{n} countries, sorted by number of images (most \u2192 fewest)")

ax.axhline(cap, color="black", lw=0.8, ls=(0, (4, 2)))
ax.text(n - 3, cap / 1.35, f"per-country cap = {cap:,} (400k sample, train+val)",
        ha="right", va="top", fontsize=7)

def block(x0, title, idx, width=0.235, y0=0.965, step=0.062):
    ax.text(x0, y0, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="top")
    for r, i in enumerate(idx, 1):
        y = y0 - r * step
        ax.text(x0, y, names[codes[i]], transform=ax.transAxes, fontsize=7, va="top")
        ax.text(x0 + width, y, f"{vals[i]:,}", transform=ax.transAxes, fontsize=7, va="top", ha="right")
block(0.47, "Most images", top)
block(0.745, "Fewest images", bottom)
ax.text(0.03, 0.965, f"{total:,} images  |  {n} countries\nmedian {median:,.0f} images per country",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5, linespacing=1.4)
fig.savefig(f"{outdir}/osv5m_country_distribution.pdf")
fig.savefig(f"{outdir}/osv5m_country_distribution.png", dpi=300)
plt.rcParams["svg.fonttype"] = "none"  # keep text as editable text, not outlines
fig.savefig(f"{outdir}/osv5m_country_distribution.svg")
print("bottom", [(codes[i], vals[i]) for i in range(n - 7, n)])
