"""Plot archived native solver benchmarks without rerunning simulations."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader((Path(__file__).with_name("coupled_runge_kutta.csv")).open()))
groups = defaultdict(list)
for row in rows:
    groups[row["model"], row["solver"], row["rtol"], row["atol"]].append(row)
plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(8, 5.8), layout="constrained")
fig.get_layout_engine().set(wspace=.10, hspace=.055)
for row, model in enumerate(("CaRT", "CaRT+")):
    for col, metric in enumerate(("q_max_error_mm", "jac_relative_l2")):
        ax = axes[row, col]
        for solver, label, marker, color in [("rk2", "RK2", "o", "#1f77b4"), ("rk23", "RK23", "s", "#ff7f0e"), ("dop853", "DOP853", "^", "#2ca02c")]:
            points = []
            for (m, method, rtol, atol), records in groups.items():
                if m != model or method != solver or len(records) != 6 or any(r["status"] != "ok" for r in records):
                    continue
                error = max(float(r[metric]) for r in records)
                if error > 0:
                    points.append((np.median([float(r["qj_seconds"]) for r in records]), error))
            points.sort()
            if points:
                x, y = zip(*points)
                ax.loglog(x, y, marker=marker, color=color, label=label, lw=1.5, ms=5)
        ax.grid(alpha=.22)
        ax.set_ylabel("Maximum error (mm)" if col == 0 else "Relative Frobenius error")
        if row == 1:
            ax.set_xlabel("Median elapsed time (s)")
        if row == 0:
            ax.set_title("Discharge" if col == 0 else "Jacobian", fontsize=12)
        model_label = r"$\mathtt{CaRT}_{\rm o}$" if row == 0 else r"$\mathtt{CaRT}^{+}_{\rm o}$"
        ax.text(.97, .97, f"({chr(97+2*row+col)}) " + model_label, transform=ax.transAxes, ha="right", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.0))
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1,2,5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
axes[0,0].legend(frameon=False, loc="lower left")
out = ROOT / "papers/cart_numerics/Figures/rk_runtime_accuracy.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=180)
plt.close(fig)
print(out)
