#!/usr/bin/env python3
"""Bar plot: GEMM tile-size sweep TFLOPS at M=N=K=4096, with cuBLAS reference."""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(in_csv, out_pdf):
    rows = []
    with open(in_csv) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    cublas = next(r for r in rows if r["kernel"] == "cublas_sgemm")
    tiled = [r for r in rows if r["kernel"].startswith("tiled_")]
    tile_sizes = [int(r["kernel"].split("_")[1]) for r in tiled]
    tflops = [float(r["tflops"]) for r in tiled]
    cublas_tflops = float(cublas["tflops"])

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.bar(np.arange(len(tile_sizes)), tflops,
                  color="C0", edgecolor="black", width=0.6)
    for i, (b, t) in enumerate(zip(bars, tflops)):
        ax.text(i, t, f"{t:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(cublas_tflops, color="C3", linestyle="--",
               label=f"cuBLAS sgemm ({cublas_tflops:.2f} TFLOPS)")
    # Peak FP32 of Quadro RTX 6000
    peak = 16.3
    ax.axhline(peak, color="gray", linestyle=":",
               label=f"RTX 6000 peak ({peak:.1f} TFLOPS)")
    ax.set_xticks(np.arange(len(tile_sizes)))
    ax.set_xticklabels([f"{s}×{s}" for s in tile_sizes])
    ax.set_xlabel("Output tile size (BM × BN, BK=16)")
    ax.set_ylabel("Throughput (TFLOPS)")
    ax.set_title("Custom tiled FP32 GEMM, M=N=K=4096")
    ax.set_ylim(0, peak * 1.05)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    in_csv = sys.argv[1] if len(sys.argv) > 1 else "results/gemm.csv"
    out_pdf = sys.argv[2] if len(sys.argv) > 2 else "results/figs/gemm.pdf"
    main(in_csv, out_pdf)
