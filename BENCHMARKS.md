# Benchmarks

Training throughput of the original NNDigitKit code versus every backend of
the `fast/` engine. All runs use the same seed and therefore the same initial
weights and sample order (the engine reproduces the original `rand()` stream
exactly). Speed-ups are relative to the original code on the same machine.

## Machine

| | |
|---|---|
| CPU | Intel Xeon (Sapphire Rapids), 4 vCPUs @ 2.3 GHz, KVM guest. AVX-512, AVX-512 BF16, AMX |
| Compiler | GCC 13.3, `-O3`; OpenBLAS 0.3.26 |
| GPU | none. The CUDA backend was verified on a CPU emulator, not timed |
| Mac | none. NEON was verified under qemu-aarch64, not timed |

It's a shared cloud VM, so individual numbers vary by about ±10–15% between
runs. Small differences in the tables below are noise.

## How it was measured

* **original**: `build/baseline`, the unmodified `multilayer_perceptron.c` /
  `linalg/` / `util/`, compiled with `-O2 -mavx2 -mfma` (the Release MSVC
  build's settings: full optimisation, AVX2 for its `matrix_vector_multiply`).
  `sgd()` is timed per epoch, and the time of its built-in evaluation pass is
  subtracted.
* **fast engine**: `build/nnbench`, mean training time per epoch. Evaluation
  (the full 10k test set) is timed separately.
* Reproduce with `make && bench/run_benchmarks.sh --with-original`.

Configurations:

| | layers | mini-batch | lr | note |
|---|---|---:|---:|---|
| A | 784-30-10 | 10 | 3.0 | the GUI defaults |
| B | 784-100-10 | 10 | 3.0 | |
| C | 784-256-128-10 | 32 | 0.5 | |
| D | 784-1000-1000-10 | 100 | 1.0 | the GUI's maximum layer size. Throughput only: with the original Irwin-Hall init in [-1, 1], 1000-wide sigmoid layers saturate and nothing learns, in the original code and here alike |

Accuracy columns are after the stated number of epochs. The fast engine ran
more epochs than the original, so compare accuracy within a table only between
rows with equal epoch counts. Equivalence is checked more strictly by `make test`:
every fp32 backend ends up with the same weights as the original `sgd()` to
about 1e-5.

## Results

### A: 784,30,10, mini-batch 10

| backend | threads | train s/epoch | speed-up | eval s (10k) | eval speed-up | accuracy (epochs) |
|---|---:|---:|---:|---:|---:|---:|
| **original** | 1 | 2.832 | 1.0x | 0.0260 | 1.0x | 93.22% (2) |
| scalar | 1 | 1.350 | 2.1x | 0.1400 | 0.2x | 94.59% (5) |
| autovec | 1 | 0.232 | 12.2x | 0.0289 | 0.9x | 94.90% (5) |
| avx2 | 4 | 0.147 | 19.3x | 0.0139 | 1.9x | 94.59% (5) |
| avx2 | 1 | 0.129 | 21.9x | 0.0118 | 2.2x | 94.59% (5) |
| blas | 4 | 0.126 | 22.4x | 0.0135 | 1.9x | 94.65% (5) |
| blas | 1 | 0.104 | 27.2x | 0.0169 | 1.5x | 94.65% (5) |
| avx512 | 4 | 0.099 | 28.8x | 0.0256 | 1.0x | 94.94% (5) |
| amx | 4 | 0.097 | 29.1x | 0.0074 | 3.5x | 94.49% (5) |
| amx | 1 | 0.095 | 29.9x | 0.0059 | 4.4x | 94.49% (5) |
| avx512 | 1 | 0.094 | 30.1x | 0.0101 | 2.6x | 94.94% (5) |

### B: 784,100,10, mini-batch 10

| backend | threads | train s/epoch | speed-up | eval s (10k) | eval speed-up | accuracy (epochs) |
|---|---:|---:|---:|---:|---:|---:|
| **original** | 1 | 9.397 | 1.0x | 0.0683 | 1.0x | 92.48% (1) |
| scalar | 1 | 4.025 | 2.3x | 0.4482 | 0.2x | 95.14% (3) |
| autovec | 1 | 0.755 | 12.4x | 0.0835 | 0.8x | 95.32% (3) |
| avx2 | 4 | 0.415 | 22.6x | 0.0231 | 3.0x | 94.86% (3) |
| avx2 | 1 | 0.314 | 29.9x | 0.0255 | 2.7x | 94.86% (3) |
| avx512 | 4 | 0.266 | 35.4x | 0.0132 | 5.2x | 94.88% (3) |
| amx | 4 | 0.235 | 40.1x | 0.0111 | 6.2x | 94.99% (3) |
| blas | 1 | 0.234 | 40.1x | 0.0229 | 3.0x | 95.11% (3) |
| amx | 1 | 0.231 | 40.7x | 0.0079 | 8.6x | 94.99% (3) |
| avx512 | 1 | 0.222 | 42.3x | 0.0190 | 3.6x | 94.88% (3) |
| blas | 4 | 0.208 | 45.2x | 0.0200 | 3.4x | 95.11% (3) |

### C: 784,256,128,10, mini-batch 32

| backend | threads | train s/epoch | speed-up | eval s (10k) | eval speed-up | accuracy (epochs) |
|---|---:|---:|---:|---:|---:|---:|
| **original** | 1 | 28.538 | 1.0x | 0.2179 | 1.0x | 85.44% (1) |
| scalar | 1 | 12.878 | 2.2x | 1.3261 | 0.2x | 89.25% (2) |
| autovec | 1 | 2.868 | 10.0x | 0.2486 | 0.9x | 89.25% (2) |
| blas | 1 | 0.989 | 28.8x | 0.0689 | 3.2x | 89.25% (2) |
| avx2 | 1 | 0.856 | 33.3x | 0.0631 | 3.5x | 89.25% (2) |
| avx512 | 1 | 0.687 | 41.6x | 0.0590 | 3.7x | 89.25% (2) |
| blas | 4 | 0.682 | 41.9x | 0.0339 | 6.4x | 89.25% (2) |
| avx2 | 4 | 0.438 | 65.2x | 0.0348 | 6.3x | 89.25% (2) |
| amx | 1 | 0.332 | 86.1x | 0.0161 | 13.5x | 89.31% (2) |
| avx512 | 4 | 0.321 | 88.9x | 0.0350 | 6.2x | 89.25% (2) |
| amx | 4 | 0.308 | 92.6x | 0.0195 | 11.2x | 89.31% (2) |

### D: 784,1000,1000,10, mini-batch 100

| backend | threads | train s/epoch | speed-up | eval s (10k) | eval speed-up | accuracy (epochs) |
|---|---:|---:|---:|---:|---:|---:|
| **original** | 1 | 261.434 | 1.0x | 3.5254 | 1.0x | 9.80% (1) |
| scalar | 1 | 129.839 | 2.0x | 13.2446 | 0.3x | 9.80% (1) |
| autovec | 1 | 36.481 | 7.2x | 3.2249 | 1.1x | 9.80% (1) |
| avx2 | 1 | 7.534 | 34.7x | 0.4621 | 7.6x | 9.80% (1) |
| blas | 1 | 5.215 | 50.1x | 0.4801 | 7.3x | 9.80% (1) |
| avx512 | 1 | 5.070 | 51.6x | 0.3221 | 10.9x | 9.80% (1) |
| blas | 4 | 2.887 | 90.6x | 0.2443 | 14.4x | 9.80% (1) |
| avx2 | 4 | 2.803 | 93.3x | 0.2050 | 17.2x | 9.80% (1) |
| avx512 | 4 | 2.169 | 120.5x | 0.2223 | 15.9x | 9.80% (1) |
| amx | 1 | 1.396 | 187.2x | 0.0591 | 59.7x | 9.80% (2) |
| amx | 4 | 0.958 | 272.8x | 0.0415 | 84.9x | 9.80% (2) |

## What made the difference

1. **Data layout and batching (`scalar`, 2×).** The original allocates and
   frees every intermediate vector and matrix for every sample, transposes the
   weight matrix per sample, and stores matrices as arrays of row pointers. The
   rewrite uses contiguous, 64-byte aligned, zero-padded matrices allocated once,
   turns a mini-batch into three matrix-matrix products per layer, and applies
   `W -= lr/B · Dᵀ A` directly instead of materialising and summing per-sample
   gradients. That alone halves the time, with vectorisation disabled.
   (Scalar *evaluation* is slower than the original, because the original's
   matrix-vector product already uses AVX2.)
2. **Vectorisation (`autovec`, 7–12×).** The same C, compiled with
   `-march=native` and reassociation allowed, so GCC vectorises the reductions.
3. **Hand-written SIMD (`avx2`, `avx512`, 22–52× single core).** One
   register-blocked GEMM template (`fast/kernels_simd.inc`) instantiated for
   AVX2, AVX-512 and NEON. 4×6 / 4×4 / 6×4 tiles of accumulators stay in
   registers for the whole K loop. The cache-blocked loop order keeps a panel of
   W in L2. A transpose-and-add reduction produces 4 dot products at once, and
   sigmoid is vectorised with a polynomial `exp`. It runs at 105–120 GFLOP/s
   per core, close to this VM's AVX-512 FMA peak, and edges out single-threaded
   OpenBLAS on these shapes.
4. **Threads.** Splitting across 4 cores helps the bigger networks (C 89×,
   D 120×). It *hurts* the GUI default: a 784-30-10 batch of 10 is about 14 µs
   of work, less than starting a thread team and moving W between cores costs.
   Kernels only go parallel above ~1M multiply-adds per call, so small configs
   run single-threaded even with `--threads 4`.
5. **AMX (`amx`, up to ~270× on D).** Sapphire Rapids' tile unit does a
   16×16×32 bf16 multiply-accumulate per instruction. The AMX GEMM core runs at
   about **890 GFLOP/s on one core**, roughly 7× AVX-512. The hard part is that
   W changes every batch and AMX wants it in two different packed bf16 layouts
   (W for backprop, Wᵀ for the forward pass). Re-packing from fp32 every batch
   cost more than the GEMMs, so the update kernel now writes both packed copies
   in the same pass that writes the new fp32 W. It works one 32×32 block at a
   time through a 4 KB L1 buffer, and the next forward/backward pass reuses the
   copies. That took D from 2.5 s to 1.3 s per epoch on one core. AMX rounds
   GEMM inputs to bf16 (weights and accumulation stay fp32), so it's tested on
   reaching the same accuracy as the original rather than on matching weights.
   On the small configs it is no faster than AVX-512, because a batch of 10
   fills less than a single 16-row tile.

## Not measured here

* **CUDA** (`fast/cuda_backend.cu`): no GPU on this machine. The backend
  compiles with nvcc 12.0 for sm_70–sm_90 with no register spills. With
  `make CUDA_EMU=1` its kernels and host code (including CUDA-graph replay) run
  on a CPU emulator in `nntest` and match the original `sgd()` to 1.8e-6. Build
  with `make CUDA=1 BUILD=build-cuda` on a CUDA machine and run
  `bench/run_benchmarks.sh`; it picks up `build-cuda/nnbench` automatically.
* **Apple Silicon** (`neon` and Accelerate-backed `blas`): `make CROSS=aarch64`
  plus `qemu-aarch64 build-aarch64/nntest` passes, and a full epoch under qemu
  trains to the expected accuracy, but qemu timings mean nothing. Run
  `make && bench/run_benchmarks.sh` on a Mac to fill this in.

## Next steps

* AMX: run the forward GEMM's epilogue (bias + sigmoid) straight out of the
  tiles as the update does, and keep activations in bf16 between layers.
* Fuse the forward and update passes for tiny networks so the GUI default
  config can use more than one core.
