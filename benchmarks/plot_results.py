import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "results/benchmark.csv").open() as f:
    rows = list(csv.DictReader(f))
for metric, ylabel in [("speedup", "Naive / tiled time"), ("tiled_gflops", "Tiled GFLOP/s")]:
    fig, ax = plt.subplots()
    for tile in sorted({int(r["tile"]) for r in rows}):
        subset = sorted((r for r in rows if int(r["tile"]) == tile), key=lambda r: int(r["n"]))
        ax.plot([int(r["n"]) for r in subset], [float(r[metric]) for r in subset], marker="o", label=f"Tile {tile}")
    if metric == "speedup":
        ax.axhline(1, linestyle="--", color="gray")
    ax.set(xlabel="Matrix dimension N", ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "results" / f"{metric}.png", dpi=180)
    plt.close(fig)
