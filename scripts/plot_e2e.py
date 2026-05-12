#!/usr/bin/env python3
"""Stacked bar plot: end-to-end MoE forward, per-stage timing breakdown.

Two columns per T (naive vs optimized dispatch).
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGES = ["gating_ms", "dispatch_ms", "gemm1_ms", "silu_ms",
          "gemm2_ms", "combine_ms"]
STAGE_LABELS = ["Gating", "Dispatch", "GEMM W1", "SiLU", "GEMM W2", "Combine"]
COLORS = ["#5B9BD5", "#ED7D31", "#A5A5A5", "#FFC000", "#70AD47", "#264478"]


def main(in_csv, out_pdf):
    rows = []
    with open(in_csv) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    Ts = sorted({int(r["T"]) for r in rows})
    bars_per_T = 2  # naive, opt
    x = np.arange(len(Ts) * bars_per_T)
    width = 0.8

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bottoms = np.zeros(len(x))

    for stage, label, color in zip(STAGES, STAGE_LABELS, COLORS):
        vals = []
        for T in Ts:
            for kind in ("naive", "opt"):
                r = next(r for r in rows
                         if int(r["T"]) == T and r["dispatch_kind"] == kind)
                vals.append(float(r[stage]))
        ax.bar(x, vals, width, bottom=bottoms, label=label, color=color,
               edgecolor="black", linewidth=0.3)
        bottoms += np.array(vals)

    # x-axis: pair of bars per T
    ax.set_xticks(x)
    labels = []
    for T in Ts:
        labels.append(f"naive\nT={T}")
        labels.append(f"opt\nT={T}")
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("MoE forward: per-stage latency  "
                 "(H=4096, I=14336, E=8, K=2)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    in_csv = sys.argv[1] if len(sys.argv) > 1 else "results/e2e.csv"
    out_pdf = sys.argv[2] if len(sys.argv) > 2 else "results/figs/e2e.pdf"
    main(in_csv, out_pdf)
