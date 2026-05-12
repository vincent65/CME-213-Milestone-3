# CME 213 Milestone 3 — Single-GPU MoE Forward Pass

A from-scratch CUDA implementation of the Mixture-of-Experts forward pass
(gating → dispatch → batched expert MLP → combine), with a CPU reference
for correctness and three preliminary benchmark figures.

## Layout

```
.
├── Makefile                 # nvc++ + sm_75 build
├── common.h moe_config.h timing.h device_buffer.h
├── src/
│   ├── cpu_reference.{h,cpp}   # Armadillo ground truth (FP32)
│   ├── gating.{h,cu}           # fused router + softmax + top-K
│   ├── dispatch.{h,cu}         # naive + sorted-coalesced kernels
│   ├── gemm.{h,cu}             # cuBLAS strided-batched + custom tiled
│   ├── combine.{h,cu}          # gather + SiLU
│   └── moe_forward.{h,cu}      # end-to-end driver
├── tests/test_all.cpp          # 5 gtest cases
├── bench/
│   ├── bench_dispatch.cpp      # naive vs opt sweep over T
│   ├── bench_gemm.cpp          # tile size sweep
│   └── bench_e2e.cpp           # per-stage e2e timing
├── scripts/plot_*.py           # matplotlib → PDF figures
├── results/                    # generated CSVs and figures
└── report/m3_report.tex        # 2-page LaTeX progress report
```

## Build

```
ml course/cme213/nvhpc/24.1
make -j4
```

## Run

On a GPU node (interactive: `srun -p gpu-turing --gres=gpu:1 --pty bash`):

```
./test_all              # 5 gtest cases against the CPU reference
./bench_dispatch        # writes results/dispatch.csv
./bench_gemm            # writes results/gemm.csv
./bench_e2e             # writes results/e2e.csv
```

## Figures

On any node with Python:

```
python3 scripts/plot_dispatch.py
python3 scripts/plot_gemm.py
python3 scripts/plot_e2e.py
```

## Report

`report/m3_report.tex` is plain LaTeX; compile with `pdflatex` (Overleaf
works). The figure paths use `../results/figs/*.pdf` relative to the report
directory.

## Headline numbers (RTX 6000, Mixtral-scale: H=4096, I=14336, E=8, K=2)

* **Dispatch** — optimized vs naive: 10.5×/4.1×/3.8×/**43.0×**
  at T = 512 / 2048 / 8192 / 32768.
* **GEMM tile sweep** (M=N=K=4096): 1.34 → 2.87 TFLOPS (16×16 → 128×128);
  cuBLAS reference 13.3 TFLOPS (82 % of FP32 peak).
* **End-to-end** at T=8192: 437 ms total, 97 % of which is GEMM. Dispatch
  is 0.3 % (optimized) or 1.3 % (naive).

## Tests pass

```
[==========] 5 tests from 4 test suites ran. (438 ms total)
[  PASSED  ] 5 tests.
```
