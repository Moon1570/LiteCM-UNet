"""Figure 1: IoU on the ISIC 2018 test split against #Params and #GMac.

Reads results/table1_run_means.csv (means over three training runs) and
writes figures/sota_comparison.pdf. Run from the repository root:

    python notebooks/06_figures/fig1_sota_comparison.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = pd.read_csv("results/table1_run_means.csv").set_index("model")

STYLE = {  # label, marker, color, size
    "UltraLight VM-UNet": ("UltraLight VM-UNet", "v", "#8fbcd4", 55),
    "MK-UNet":            ("MK-UNet", "D", "#5c7bb0", 48),
    "LightM-UNet":        ("LightM-UNet", "^", "#f5a623", 55),
    "LiteCM-UNet":        ("LiteCM-UNet (Ours)", "*", "#d62728", 190),
    "CMUNeXt-S":          ("CMUNeXt-S", "s", "#7e57c2", 48),
    "UNeXt":              ("UNeXt", "o", "#8fd46b", 55),
    "Rolling-UNet-S":     ("Rolling-UNet-S", "<", "#26a69a", 55),
    "Swin-UNet":          ("Swin-UNet", ">", "#ec407a", 55),
    "U-Net":              ("U-Net", "p", "#1f77b4", 60),
    "Attention U-Net":    ("Attention U-Net", "h", "#ff7f0e", 60),
}

plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75))
handles = {}
for ax, col, xlabel, tag in [(axs[0], "params", "#Params (M, log scale)", "(a)"),
                             (axs[1], "gmac", "#GMac (log scale)", "(b)")]:
    for m, (label, marker, color, size) in STYLE.items():
        ours = m == "LiteCM-UNet"
        x = t.loc[m, col] / (1e6 if col == "params" else 1)
        handles[m] = ax.scatter(x, 100 * t.loc[m, "isic2018_iou"], marker=marker, s=size, c=color,
                                edgecolors="black" if ours else "none", linewidths=0.9 if ours else 0,
                                zorder=4 if ours else 3, label=label)
    ax.set_xscale("log")
    ax.set_ylim(73.0, 81.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("IoU (%) on ISIC 2018 test")
    ax.grid(True, which="major", alpha=0.35, lw=0.6)
    ax.grid(True, which="minor", alpha=0.15, lw=0.4)
    ax.text(0.02, 0.96, tag, transform=ax.transAxes, fontweight="bold", va="top")
fig.legend([handles[m] for m in STYLE], [STYLE[m][0] for m in STYLE], loc="lower center", ncol=5,
           fontsize=7.5, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.5)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/sota_comparison.pdf")
print("wrote figures/sota_comparison.pdf")
