"""Milestone 4b: matrix multiplication written by hand in Metal, against MLX's own.

Bare Metal Bard measured its CUDA kernels against cuBLAS (NVIDIA's tuned library);
here the yardstick is mx.matmul, which Apple tunes for its own GPUs. Each version
fixes the previous one's bottleneck:

  v1 naive         one thread per output, every operand read from device memory
  v2 tiled         16x16 tiles staged in threadgroup (on-chip) memory, each value
                   loaded once per tile instead of once per thread
  v3 register      64x64 tiles; each thread computes a 4x4 patch from registers,
                   so each loaded value is used four times
  v4 simdgroup     Apple's 8x8 simdgroup matrix instructions (the GPU's matrix
                   hardware); each simdgroup computes a 32x32 block, reading
                   straight from device memory
  v5 simdgroup+tg  v4 fed from threadgroup memory: tiles staged on chip once and
                   shared by the 4 simdgroups (what MLX's own kernels do)
  v6 unrolled      v5 with its fixed inner loops fully unrolled, so the 16
                   accumulator matrices stay in registers (the step that mattered most)

    .venv/bin/python metal/matmul.py            # check correctness, then benchmark
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent

V1 = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    float acc = 0.0f;
    for (uint k = 0; k < N; k++) {
        acc += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
"""

V2 = """
    constexpr uint T = 16;
    threadgroup float As[T][T];
    threadgroup float Bs[T][T];
    uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
    uint row = threadgroup_position_in_grid.y * T + ty;
    uint col = threadgroup_position_in_grid.x * T + tx;
    float acc = 0.0f;
    for (uint t = 0; t < N; t += T) {
        As[ty][tx] = A[row * N + t + tx];
        Bs[ty][tx] = B[(t + ty) * N + col];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    C[row * N + col] = acc;
"""

V3 = """
    // 64x64 output tile per threadgroup of 16x16 threads; each thread owns a 4x4 patch.
    constexpr uint BM = 64, BN = 64, BK = 16, R = 4;
    threadgroup float As[BK][BM];   // stored transposed: As[k][m]
    threadgroup float Bs[BK][BN];
    uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
    uint tid = ty * 16 + tx;
    uint row0 = threadgroup_position_in_grid.y * BM;
    uint col0 = threadgroup_position_in_grid.x * BN;
    float acc[R][R] = {{0.0f}};
    for (uint t = 0; t < N; t += BK) {
        // 256 threads load 64x16 of A and 16x64 of B: four values each.
        for (uint i = 0; i < 4; i++) {
            uint idx = tid + i * 256;
            uint am = idx / BK, ak = idx % BK;
            As[ak][am] = A[(row0 + am) * N + t + ak];
            uint bk = idx / BN, bn = idx % BN;
            Bs[bk][bn] = B[(t + bk) * N + col0 + bn];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < BK; k++) {
            float a[R], b[R];
            for (uint i = 0; i < R; i++) a[i] = As[k][ty * R + i];
            for (uint j = 0; j < R; j++) b[j] = Bs[k][tx * R + j];
            for (uint i = 0; i < R; i++)
                for (uint j = 0; j < R; j++) acc[i][j] += a[i] * b[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < R; i++)
        for (uint j = 0; j < R; j++)
            C[(row0 + ty * R + i) * N + col0 + tx * R + j] = acc[i][j];
"""

V4_HEADER = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
V4 = """
    // A threadgroup of 4 simdgroups (2x2) covers a 64x64 output tile; each simdgroup
    // keeps a 32x32 block as 4x4 accumulators of 8x8 and reads A and B straight
    // from device memory with simdgroup_load.
    uint sg = thread_index_in_threadgroup / 32;
    uint row0 = threadgroup_position_in_grid.y * 64 + (sg / 2) * 32;
    uint col0 = threadgroup_position_in_grid.x * 64 + (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < N; k += 8) {
        simdgroup_float8x8 a[4], b[4];
        for (uint i = 0; i < 4; i++) simdgroup_load(a[i], A + (row0 + i * 8) * N + k, N);
        for (uint j = 0; j < 4; j++) simdgroup_load(b[j], B + k * N + col0 + j * 8, N);
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (row0 + i * 8) * N + col0 + j * 8, N);
"""

V5 = """
    // v4's matrix instructions, fed from threadgroup memory: the 128 threads stage a
    // 64x16 tile of A and a 16x64 tile of B on chip once, then each of the 4
    // simdgroups reads its 8x8 pieces from there. Rows are padded by 4 floats so
    // neighbouring rows don't land on the same memory bank.
    constexpr uint BM = 64, BN = 64, BK = 16, PA = BK + 4, PB = BN + 4;
    threadgroup float As[BM * PA];
    threadgroup float Bs[BK * PB];
    uint tid = thread_index_in_threadgroup;
    uint sg = tid / 32;
    uint row0 = threadgroup_position_in_grid.y * BM, col0 = threadgroup_position_in_grid.x * BN;
    uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint t = 0; t < N; t += BK) {
        for (uint i = 0; i < 8; i++) {
            uint idx = tid + i * 128;
            uint am = idx / BK, ak = idx % BK;
            As[am * PA + ak] = A[(row0 + am) * N + t + ak];
            uint bk = idx / BN, bn = idx % BN;
            Bs[bk * PB + bn] = B[(t + bk) * N + col0 + bn];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], As + (sr + i * 8) * PA + kk, PA);
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], Bs + kk * PB + sc + j * 8, PB);
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (row0 + sr + i * 8) * N + col0 + sc + j * 8, N);
"""

V6 = """
    // v5 with every fixed inner loop fully unrolled, so the 16 accumulator matrices
    // stay in registers instead of spilling to memory.
    // v4's matrix instructions, fed from threadgroup memory: the 128 threads stage a
    // 64x16 tile of A and a 16x64 tile of B on chip once, then each of the 4
    // simdgroups reads its 8x8 pieces from there. Rows are padded by 4 floats so
    // neighbouring rows don't land on the same memory bank.
    constexpr uint BM = 64, BN = 64, BK = 16, PA = BK + 4, PB = BN + 4;
    threadgroup float As[BM * PA];
    threadgroup float Bs[BK * PB];
    uint tid = thread_index_in_threadgroup;
    uint sg = tid / 32;
    uint row0 = threadgroup_position_in_grid.y * BM, col0 = threadgroup_position_in_grid.x * BN;
    uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; i++)
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint t = 0; t < N; t += BK) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 8; i++) {
            uint idx = tid + i * 128;
            uint am = idx / BK, ak = idx % BK;
            As[am * PA + ak] = A[(row0 + am) * N + t + ak];
            uint bk = idx / BN, bn = idx % BN;
            Bs[bk * PB + bn] = B[(t + bk) * N + col0 + bn];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], As + (sr + i * 8) * PA + kk, PA);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], Bs + kk * PB + sc + j * 8, PB);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4; i++)
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; i++)
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (row0 + sr + i * 8) * N + col0 + sc + j * 8, N);
"""

KERNELS = {
    "v1 naive": (mx.fast.metal_kernel("mm_v1", ["A", "B"], ["C"], V1), lambda n: ((n, n, 1), (16, 16, 1))),
    "v2 tiled": (mx.fast.metal_kernel("mm_v2", ["A", "B"], ["C"], V2), lambda n: ((n, n, 1), (16, 16, 1))),
    "v3 register": (mx.fast.metal_kernel("mm_v3", ["A", "B"], ["C"], V3), lambda n: ((n // 4, n // 4, 1), (16, 16, 1))),
    "v4 simdgroup": (mx.fast.metal_kernel("mm_v4", ["A", "B"], ["C"], V4, header=V4_HEADER),
                     lambda n: ((n // 64 * 128, n // 64, 1), (128, 1, 1))),
    "v5 simdgroup+tg": (mx.fast.metal_kernel("mm_v5", ["A", "B"], ["C"], V5, header=V4_HEADER),
                        lambda n: ((n // 64 * 128, n // 64, 1), (128, 1, 1))),
    "v6 unrolled": (mx.fast.metal_kernel("mm_v6", ["A", "B"], ["C"], V6, header=V4_HEADER),
                    lambda n: ((n // 64 * 128, n // 64, 1), (128, 1, 1))),
}


def run(name: str, a: mx.array, b: mx.array) -> mx.array:
    kernel, shape = KERNELS[name]
    n = a.shape[0]
    grid, group = shape(n)
    return kernel(inputs=[a, b], template=[("N", n)], grid=grid, threadgroup=group,
                  output_shapes=[(n, n)], output_dtypes=[mx.float32])[0]


def seconds(fn, repeats: int) -> float:
    mx.eval(fn())  # warm-up (and compile)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        mx.eval(fn())
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main() -> None:
    mx.random.seed(0)
    results = {"device": "Apple M2 Pro (19-core GPU)", "mlx": mx.__version__, "dtype": "float32", "sizes": {}}
    for n in (1024, 2048, 4096):
        a = mx.random.normal((n, n))
        b = mx.random.normal((n, n))
        ref = a @ b
        mx.eval(ref)
        row = {}
        flops = 2 * n ** 3
        t = seconds(lambda: a @ b, 10)
        row["mlx matmul"] = {"ms": round(t * 1e3, 3), "gflops": round(flops / t / 1e9)}
        for name in KERNELS:
            out = run(name, a, b)
            err = float(mx.max(mx.abs(out - ref)) / mx.max(mx.abs(ref)))
            if err > 1e-3:
                print(f"{name} at {n}: WRONG (relative error {err:.2e})")
                row[name] = {"error": err}
                continue
            reps = 3 if name == "v1 naive" and n == 4096 else 10
            t = seconds(lambda: run(name, a, b), reps)
            row[name] = {"ms": round(t * 1e3, 3), "gflops": round(flops / t / 1e9), "relative_error": float(f"{err:.2e}")}
        base = row["mlx matmul"]["gflops"]
        for name, r in row.items():
            if "gflops" in r:
                r["share_of_mlx"] = round(r["gflops"] / base, 3)
        results["sizes"][str(n)] = row
        print(f"\nN = {n}")
        for name, r in row.items():
            if "gflops" in r:
                print(f"  {name:16s} {r['ms']:9.2f} ms  {r['gflops']:6d} GFLOP/s  {100 * r['share_of_mlx']:6.1f}% of MLX")
    (ROOT / "results/metal-matmul.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
