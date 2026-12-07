"""Vector scientific figures for the completed supplemental offline experiments."""
import csv

from common import OUT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    output = OUT / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 8.5, "axes.titlesize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.7, "pdf.fonttype": 42, "ps.fonttype": 42})
    rows = list(csv.DictReader((OUT / "offline_sensitivity/sensitivity_surfaces.csv").open()))
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.7), sharex=True, sharey=True, layout="constrained")
    for ax, budget in zip(axes.flat, (512, 1024, 2048, 4096)):
        for split, color, style in (("validation", "#A86F3D", "--"), ("test", "#365E86", "-")):
            r = sorted([r for r in rows if int(r["budget"]) == budget and r["k"] == "50" and r["split"] == split], key=lambda r: float(r["lambda"]))
            x = [float(v["lambda"]) for v in r]
            y, lo, hi = [np.array([float(v["interaction_er_" + key]) * 100 for v in r]) for key in ("mean_difference", "ci95_lower", "ci95_upper")]
            ax.plot(x, y, color=color, ls=style, lw=1.5, label=split.capitalize())
            ax.fill_between(x, lo, hi, color=color, alpha=.1, linewidth=0)
        ax.axhline(0, color="#7C8389", lw=.7)
        ax.axvline(.75, color="#A6ADB4", lw=.7, ls=":")
        ax.set_title(f"{budget:,}-token payload budget", loc="left")
        ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1])
        ax.grid(axis="y", color="#E6E9EC", lw=.5)
    axes[0, 0].legend(frameon=False, loc="upper right")
    for ax in axes[-1, :]: ax.set_xlabel(r"Packing weight $\lambda$")
    for ax in axes[:, 0]: ax.set_ylabel("ER interaction (percentage points)")
    fig.savefig(output / "lambda_budget.pdf"); fig.savefig(output / "lambda_budget.png", dpi=180); plt.close(fig)

    rows = list(csv.DictReader((OUT / "true_depth/results.csv").open()))
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.7), sharex=True, sharey=True)
    for ax, budget in zip(axes.flat, (512, 1024, 2048, 4096)):
        r = sorted([r for r in rows if r["split"] == "test" and int(r["budget"]) == budget], key=lambda r: int(r["k"]))
        for rep, color, label in (("fixed", "#A86F3D", "Fixed"), ("sciunit", "#365E86", "SciUnit")):
            for metric, style, suffix in (("candidate_er", "--", "candidate"), ("coverage_er", "-", "packed")):
                ax.plot([int(v["k"]) for v in r], [float(v[rep + "_" + metric]) * 100 for v in r],
                        color=color, ls=style, lw=1.4, marker="o" if style == "-" else None,
                        markersize=2.5, label=label + ": " + suffix)
        ax.axvline(50, color="#A6ADB4", lw=.7, ls=":")
        ax.set_title(f"{budget:,}-token payload budget", loc="left")
        ax.set_xlim(0, 205); ax.set_xticks([5, 50, 100, 200])
        ax.grid(axis="y", color="#E6E9EC", lw=.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.53, 1.0), handlelength=1.5, columnspacing=.9)
    for ax in axes[-1, :]: ax.set_xlabel("Actual hybrid retrieval depth K")
    for ax in axes[:, 0]: ax.set_ylabel("Evidence recall (%)")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(output / "true_depth_budget.pdf"); fig.savefig(output / "true_depth_budget.png", dpi=180); plt.close(fig)
    print("Wrote two vector PDFs and PNG previews from completed offline data.")


if __name__ == "__main__":
    main()
