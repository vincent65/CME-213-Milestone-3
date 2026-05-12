#!/usr/bin/env python3
"""Plot naive vs optimized dispatch latency as a function of token count."""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(in_csv, out_pdf):
    T, n_med, n_p10, n_p90 = [], [], [], []
    o_med, o_p10, o_p90 = [], [], []
    with open(in_csv) as f:
        rd = csv.DictReader(f)
        for row in rd:
            T.append(int(row["T"]))
            n_med.append(float(row["naive_median_ms"]))
            n_p10.append(float(row["naive_p10_ms"]))
            n_p90.append(float(row["naive_p90_ms"]))
            o_med.append(float(row["opt_median_ms"]))
            o_p10.append(float(row["opt_p10_ms"]))
            o_p90.append(float(row["opt_p90_ms"]))

    T = np.array(T)
    n_med = np.array(n_med)
    o_med = np.array(o_med)
    n_err = np.array([n_med - np.array(n_p10), np.array(n_p90) - n_med])
    o_err = np.array([o_med - np.array(o_p10), np.array(o_p90) - o_med])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.2))

    ax1.errorbar(T, n_med, yerr=n_err, label="naive",
                 marker="o", color="C3", capsize=3)
    ax1.errorbar(T, o_med, yerr=o_err, label="optimized",
                 marker="s", color="C0", capsize=3)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Tokens per batch $T$")
    ax1.set_ylabel("Dispatch latency (ms)")
    ax1.set_title("Dispatch latency vs batch size")
    ax1.grid(True, which="both", linestyle=":", linewidth=0.5)
    ax1.legend(loc="upper left", frameon=False)

    speedup = n_med / o_med
    ax2.bar(np.arange(len(T)), speedup, color="C2")
    for i, s in enumerate(speedup):
        ax2.text(i, s, f"{s:.1f}×",
                 ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(np.arange(len(T)))
    ax2.set_xticklabels([str(t) for t in T])
    ax2.set_xlabel("Tokens per batch $T$")
    ax2.set_ylabel("Speedup (naive / optimized)")
    ax2.set_title("Optimized dispatch speedup")
    ax2.set_ylim(0, max(speedup) * 1.2)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    in_csv = sys.argv[1] if len(sys.argv) > 1 else "results/dispatch.csv"
    out_pdf = sys.argv[2] if len(sys.argv) > 2 else "results/figs/dispatch.pdf"
    main(in_csv, out_pdf)
