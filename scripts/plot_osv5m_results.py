"""Test results per head, drawn as a paper-style (booktabs) table like the statistics table.
Usage: python scripts/plot_osv5m_results.py asset
Writes OUTPUT_DIR/osv5m_results_table.{png,svg}. Values from outputs/osv5m/results.csv."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

outdir = sys.argv[1]

# results.csv: top1, top5, weighted precision / recall / f1, balanced accuracy, macro f1
results = [
    ("CLIP zero-shot", [0.3829, 0.7136, 0.4575, 0.3829, 0.3849, 0.3622, 0.3066]),
    (
        "MLP, cross-entropy (τ = 0)",
        [0.6979, 0.8983, 0.7223, 0.6979, 0.6900, 0.6460, 0.6036],
    ),
    (
        "MLP, logit adjusted (τ = 1)",
        [0.7077, 0.9079, 0.7267, 0.7077, 0.7069, 0.6799, 0.6229],
    ),
]
columns = ["Top-1", "Top-5", "Precision", "Recall", "F1", "Bal. acc.", "Macro F1"]
groups = [("Accuracy", 0, 1), ("Weighted", 2, 4), ("Per-country mean", 5, 6)]
best = [max(r[1][j] for r in results) for j in range(len(columns))]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 9,
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)
x_method, x0, dx = 0.09, 2.38, 0.66  # method column, first value-column centre, step
xs = [x0 + j * dx for j in range(len(columns))]
W = xs[-1] + 0.45
xl, xr = 0.05, W - 0.05
lh = 0.21
fig = plt.figure(figsize=(W, 2))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")


def rule(y, lw, a=xl, b=xr):
    ax.plot([a, b], [y, y], color="black", lw=lw, solid_capstyle="butt")


y = 0.05
rule(y, 0.9)
# group headers with short rules underneath (booktabs \cmidrule)
for name, a, b in groups:
    ax.text((xs[a] + xs[b]) / 2, y + 0.14, name, ha="center", va="center")
    rule(y + 0.27, 0.45, xs[a] - dx / 2 + 0.05, xs[b] + dx / 2 - 0.05)
ax.text(x_method, y + 0.3, "Method", ha="left", va="center", fontweight="bold")
for x, c in zip(xs, columns, strict=True):
    ax.text(x, y + 0.42, c, ha="center", va="center", fontweight="bold")
y += 0.54
rule(y, 0.5)
y += 0.03
for name, vals in results:
    y += lh
    ax.text(x_method, y - lh / 2, name, va="center")
    for j, (x, v) in enumerate(zip(xs, vals, strict=True)):
        weight = "bold" if v == best[j] else "normal"
        ax.text(
            x, y - lh / 2, f"{100 * v:.2f}", ha="center", va="center", fontweight=weight
        )
y += 0.03
rule(y, 0.9)
fig.set_size_inches(W, y + 0.05)
ax.set_xlim(0, W)
ax.set_ylim(y + 0.05, 0)

fig.savefig(f"{outdir}/osv5m_results_table.png", dpi=300)
fig.savefig(f"{outdir}/osv5m_results_table.svg")
print("wrote", outdir)
