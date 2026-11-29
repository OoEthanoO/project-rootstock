# Milestone 4, part 2: a hand-written Metal matrix multiply (2026-11-29)

Bare Metal Bard took a CUDA matrix multiply from 1.2% to 95% of cuBLAS, NVIDIA's tuned library. This is the same exercise on Apple's GPU: matrix multiplication written by hand in Metal (`metal/matmul.py`, run through MLX's custom-kernel API) and measured against `mx.matmul`, which Apple tunes for its own chips. float32, square matrices, M2 Pro (19-core GPU). Every version was checked against MLX's answer (relative error around 1e-6) before timing; each timing is the median of 10 runs after a warm-up.

## Results at N = 4096 (the size where fixed overheads stop mattering)

| Version | What changed | GFLOP/s | Share of MLX |
|---|---|---|---|
| MLX `mx.matmul` | (the yardstick) | about 4,000-4,400 | 100% |
| v1 naive | one thread per output, reads from device memory | 670-715 | 16% |
| v2 tiled | 16x16 tiles staged in threadgroup memory | 630-675 | 15% |
| v3 register | 64x64 tiles, each thread a 4x4 patch from registers | 1,550-1,680 | 38% |
| v4 simdgroup | Apple's 8x8 simdgroup matrix instructions, reading device memory | 230-250 | 6% |
| v5 simdgroup + threadgroup | v4 fed from tiles staged on chip and shared by 4 simdgroups | 565 | 13% |
| **v6 unrolled** | **v5 with its fixed inner loops fully unrolled** | **2,880-3,200** | **66-81%** |

The range is across two full runs: the GPU is shared with everything else on the Mac. At N = 2048, v6 reached 80-88% of MLX. At N = 1024 v3 and v6 sometimes beat MLX, but MLX's time there is mostly a fixed per-call cost, so that is not a real win. Raw numbers: `results/metal-matmul.json`.

## What this shows

1. **Apple's GPU punishes different things from NVIDIA's.** Tiling through shared memory, the first big step on a CUDA GPU, did nothing here (v2 ≈ v1): Apple's large caches already served the naive kernel's repeated reads, and the barriers around each tile cost as much as they saved.
2. **The matrix hardware only helps when it's fed.** v4 used Apple's 8x8 matrix instructions but read every piece straight from device memory with no sharing, and was the slowest of all (6%). Staging tiles on chip first (v5) more than doubled it: memory, not arithmetic, was the bottleneck, as in Bare Metal Bard and as milestone 1 found for whole models.
3. **The biggest single step was in the compiler, not the algorithm.** Fully unrolling v5's small fixed loops took it from 13% to 66-81% of MLX. Without unrolling, the 16 accumulator matrices each simdgroup keeps were indexed at run time and spilled out of registers. The same unrolling made v3 slower (its 16 accumulators plus the unrolled loads ran out of registers), so the right choice depends on the kernel.
4. **The same lesson as the CUDA register story in Bare Metal Bard:** how many registers each thread needs decides how fast it runs, on Apple silicon as on NVIDIA.

## What's left between v6 and MLX

MLX's own kernels add vectorised (float4) loads into threadgroup memory, double buffering (loading the next tile while computing this one), and tile sizes tuned per chip and per matrix shape. Each is a next step; the 66-81% here comes from the two that matter most: feeding the matrix hardware from on-chip memory, and keeping its accumulators in registers.
