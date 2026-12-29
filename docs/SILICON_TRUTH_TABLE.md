# Multi-Chip Silicon Truth Table (Empirical Field Reference)

> **Provenance & Neutrality Pledge**: Every number below comes from real on-silicon runs (cold-L2 ABBA kernel timings, hardware `torch_npu.profiler` / `msprof` traces, or verified serving benchmarks) or explicitly attributed upstream maintainer validation. Hardware SKUs and speculative decoding depths (`K=5` vs `K=7`) are never conflated (for example, self-benchmarked **AMD Instinct MI308X** is strictly separated from upstream-validated **AMD Instinct MI325X**). Negative results and architectural walls are reported transparently alongside actionable engineering mitigations.

---

## 1. Hardware Specifications & Physical Guardrails

| Accelerator (Exact SKU) | Compute & Wavefront | Memory & Cache | Cold-L2 Flush Rule | Stack Verified | Key Physical Constraints |
|---|---|---|---|---|---|
| **Ascend 910B3** (`8x`, `dav-c220`) | `20 AIC / 40 AIV` per card | `64.00 GiB` HBM/card (`65,536 MiB`), `192 MiB` L2 | `>= 256–384 MiB` + ABBA | CANN `9.0.0`, `torch_npu 2.13`, `vllm-ascend` | Container `/dev/shm` often `64 MiB`; upstream `vllm-ascend@cf2214b` forbids `TASK_QUEUE_ENABLE=2` under ACLGraph capture; `HCCL_OP_EXPANSION_MODE=AIV` emits 2x profiler rows |
| **Ascend 910C** (`Ascend910_9362`, `dav-c220`) | `20 AIC / 40 AIV` per die | `192 MiB` L2, `3 KiB` Fixpipe FBUF, `512 KiB` L1 | `>= 256–384 MiB` + ABBA | CANN `9.0.0`, `torch_npu 2.7.1`, `triton 3.2.0` | `3 KiB` FBUF ceiling (`507015`); no in-`L0C` group scale; `65,535` grid cap (`EE1003`); `4 GiB` `int32` offset wrap; `512 KiB` L1 tile cap on wide `d256` attention |
| **MetaX C550** (`xcore1002`) | `104 SMs`, **`Wave64`** | `63.59 GiB` HBM2e, `64 KiB` SMEM/block | `>= 64 MiB` + ABBA | MACA `3.10.2.6`, `PyTorch 2.10`, `TileLang 0.1.15` | `thread_warp_size=64` (CUDA `warp32` `threads=128` loses >20x on FA2); `T.gemm()` rejects CDNA3 `k_pack=` |
| **AMD Instinct MI308X** (`gfx942:sramecc+:xnack-`, `M3080202`) | `80 CUs`, **`Wave64`** | `191.69 GiB` HBM3, `256 MiB` Infinity Cache, `64 KiB` LDS | **`>= 512 MiB`** + ABBA | HIP `7.2`, `PyTorch 2.12`, `TileLang 0.1.10` | `tilelang 0.1.10` HIP backend lacks `tirx.fabs` lowering; `64 KiB` LDS caps FA2 tile sizes |
| **AMD Instinct MI325X** *(upstream-validated)* | CDNA3 `gfx942`, **`Wave64`** | `256 GiB` HBM3E | Upstream AITER suite | ROCm / `ROCm/aiter#10266` | Validated live by AMD maintainers for 512K GDN state-drift fix (`10.9% -> 0.24%`, `45.4x` error drop, `89 passed`) |

---

## 2. Verified Silicon Wins & Full Boundary Context

### 2.1 Ascend 910B3 (`8x` Serving, `Hy4.1-flash-w4a8`, `max_model_len=131072`)

| Workload / Metric | Topology & Mode | Verified Result | Reference / Delta (Exact Spec Depth & Caveats) | Audit Invariants Verified |
|---|---|---:|---|---|
| Single-request JSON decode (`C=1`, `temp=0.0`) | `TP=8`, `DFly7 (K=7)`, true `no_think` | **`155.13 tok/s`** | `+37.9%` vs published `8x 910B2 (K=5)` (`112.50`; `910B3` has `-16.7%` cores) | `reasoning_chars=0`, `think_suppressed=True`, `prefix_cache_hits=0` |
| Single-request Math decode (`C=1`, `temp=0.0`) | `TP=8`, `DFly7 (K=7)`, true `no_think` | **`126.36 tok/s`** | `+39.2%` vs published `8x 910B2 (K=5)` (`90.80`) | Same corpus SHA-256 parity |
| Single-request Code decode *(honest negative)* | `TP=8`, `DFly7 (K=7)`, true `no_think` | **`66.30 tok/s`** | **Below** own `think` (`77.93`) & `8x 910B2 (K=5)` (`85.30`) | Lower spec acceptance (`2.909` vs `3.147 tok/step`) on direct code |
| GSM8K-12 accuracy & peak decode | `TP=8`, `DFly7 (K=7)`, true `no_think` | **`12/12`**, peak **`138.38 tok/s`** | `+10.1%` vs `8x 910B2 (K=5)` (`125.70`); **`-1.8%` vs `8x 910B2 (K=7)` (`140.90`)** | `0` length-truncated answers (`max_tokens=2048`) |
| High-concurrency (`C=32`, unique prompts) | `DP=2 x TP=4`, `DFly5 (K=5)` | **`684.56`** steady / `359.47` E2E | `8x 910B2 TP=8` `345.10` *(published without Steady/E2E split)*; `2xTP4` CPU-Engram extrap. `~579.2` | `/dev/shm` `1.95 MiB` (`<= 6.43 MiB` across all runs) via ZMQ IPC bypass |
| High-concurrency (`C=128`, unique prompts) | `DP=2 x TP=4`, `NoDFly` | **`1,279.73`** steady / **`601.63`** E2E | `+54%` steady vs `TP=8` (`830.52` / `405.36`); cross-wave bounds: S1 peak E2E **`661.35`**, S2 peak steady **`1,317.39`** | `steady_window_s=5.033s`, `TTFT p95=28.96s` (`prefix_cache_hits=0`) |
| `NPUGraph.replay()` Triton `idxpool` (`B=32/128`) | `dav-c220` single-pass fused kernel | **`33.7 us`** / **`28.1 us`** | **`37.20x`** / **`36.32x`** vs baseline (`1,253.7` / `1,021.4 us`) | `0.00e+00` parity error; zero scalar D-cache bugs |

### 2.2 Ascend 910C (`Ascend910_9362`, CANN `9.0.0`, Cold-L2 `256–384 MiB` ABBA)

| Kernel / Workload | Verified Metric | Baseline Comparison | Verification Scope |
|---|---|---|---|
| `vllm-ascend#14158` `bincount` (`R=64, P=1, O=0`) | **`76.67 us`** cold-L2 (`68.84 us` hot) | **`26.63x`** cold-L2 (**`29.09x`** hot) vs `main` (`2,041.37 us`) | `27/27` cold-L2 wins, `0` regressions, `164/164` tests pass; `1` fused kernel vs `7` in `main` (`21.32x` `msprof` on `r64_p32_o32`) |
| `vllm-ascend#14158` `bincount` (`B=256, P=32, O=32`) | **`349.45 us`** cold-L2 | **`23.69x`** cold-L2 vs `main` (`8,276.70 us`) | Bit-exact `prompt_bin_mask` + `output_bin_counts` + `apply_penalties` E2E (`1.612x` on 16-step decode) |
| Bare-metal Ascend C `W4A8_G128` (`M3-BN256`, `MLP_D M=32`) | **`135.4 us`** `p50` (`119.9 us` `p10`) | **`3.68x`** `p50` (**`4.09x`** `p10`) vs `W4A16_G128_NZ` (`497.8 us`) | `48/48` parity, `18/18` NPUGraph bit-exact, `ai_cpu_tasks=0`, **`-43.7%` VRAM** on `MLP_D` (`-43.6%` on `MLP_GU`/`QKV`) vs `W8A8_NZ`, `1.8x–2.1x` lower cosine error vs `W4A8_PC_NZ` |

### 2.3 Cross-Chip Pure TileLang Fusion (MetaX C550 vs. AMD Instinct MI308X, Cold-L2 ABBA)

| Fused Operator | Shape `(M, N)` | MetaX C550 (`TileLang 0.1.15`) | AMD MI308X (`TileLang 0.1.10`, 80 CU) | Engineering Takeaway |
|---|---|---|---|---|
| `FusedAddRMSNorm` | `4096 x 4096` | `0.1001 ms` (`1.38x` compile, **`1,340.9 GB/s`**) | `0.0686 ms` (`1.09x` compile, **`1,956.6 GB/s`**) | Saturates >82% physical HBM roofline on both chips |
| `FusedAddRMSNorm` | `2048 x 7168` | `0.0896 ms` (**`2.06x`** compile, `1,310.9 GB/s`) | `0.0717 ms` (**`2.90x`** compile, `1,638.1 GB/s`) | Non-power-of-two hidden dims (`7168`) strongly favor fused DSL |
| `SwiGLUOAI_Opt` | `4096 x 2048` | `0.0568 ms` (**`2.14x`** compile, `886.1 GB/s`) | `0.0535 ms` (**`1.75x`** compile, `940.8 GB/s`) | MoE narrow FFN width (`2048`) beats Inductor consistently |
| `SiTUAndMul_V2` | `1024 x 33792` | `0.2580 ms` (`+49.1%` vs V1, `0.995x` compile) | `0.3953 ms` (`0.78x` compile — V1 `block_n=1024`) | Masked 128-bit `block_n=2048` + native `T.tanh` closes tail gap |
| `FusedRMSNormInt8Quant` | `2048 x 7168` | `0.0509 ms` (**`29.02x`** Eager / **`3.98x`** compile) | Compile error (`tirx.fabs` missing in `0.1.10`) | 1-pass dual-reduction in registers beats 2-pass Inductor |

---

## 3. Honest Negative Results & Hardware Walls (What Failed, Why, and What to Do)

Documenting real hardware ceilings prevents teams from burning weeks chasing physically impossible targets:

| Chip | What Failed / Regressed | Exact Measured Evidence | Physical Root Cause | Actionable Engineering Mitigation |
|---|---|---|---|---|
| **Ascend 910C** | Bare-metal `W4A8_G128` (`M3-BN256`) vs `CANN W4A8_PC_NZ` | `0.37x–0.85x` `p50` across `M=1..128` (`M3-BN256` hits `835–842 GB/s` write / `1.68 TB/s` RMW) | Two hard `dav-c220` walls: (1) **`3 KiB` FBUF ceiling** (`507015: fixp_error0=0x60` on `4 KiB` `CopyL1ToFP`); (2) **no in-`L0C` group scale**, forcing `40x–136x` `Fixpipe` flushes per tile (`K=128`) vs `1` flush for per-channel `W4A8_PC_NZ`. | Use `W4A8_PC_NZ` when latency dominates and per-channel fidelity suffices; use `W4A8_G128` only when `G=128` fidelity is required at serving `M=32..64` (beats `W4A16_G128_NZ` by `1.48x–3.68x`). |
| **Ascend 910C** | `W4A16_G128_NZ` batch scaling (`M > 16`) | `MLP_GU`: `201.8 us (M=16) -> 576.2 us (M=32)` (**`2.86x` cliff**); `MLP_D`: `149.7 -> 497.8 us` (**`3.33x` cliff**) | AIV dequantization overhead crosses crossover threshold above `M=16`. | Keep `W4A16_G128` for low-batch (`M<=16`) decode or switch to `W4A8` / `W8A8` for high-concurrency batches. |
| **Ascend 910C** | `CANN W4A8_PC_NZ` (`npu_grouped_matmul(E=1)`) at `M=128` | `MLP_D`: `90.0 us (M=64) -> 286.1 us (M=128)` (`3.18x` jump) | Internal kernel tiling dispatch transition at `M=128`. | Cap per-step decode micro-batch `<= 64` or benchmark `W8A8_NZ` (`96.6 us` at `M=128`) for high-`M` workloads. |
| **Ascend 910C** | Triton two-sided masked store & `int64` atomics on CANN `9.0.0` | `507035 ADDR_MISALIGN` (`0xad000000cc`); **`int64 tl.atomic_add` livelock**; `EE1003` when `grid > 65535`; `4 GiB` `int32` offset wrap; `512 KiB` L1 tile overflow on `d256` attention backward | `dav-c220` vector DMA alignment, CANN `9.0.0` `triton-ascend` `int64` atomic lowering bug, and `512 KiB` L1 capacity. | Use 1-sided prefix DMA with 64B row padding, avoid `int64 tl.atomic_add` (use `int32` atomic indices with `int64` base offsets when >2 GiB), cap grid `<= 65535`, and reduce `d256` K/V tile size. |
| **Ascend 910B3** | Split `3x512` `swiglu_quant` Triton kernel vs single-burst `2048`-wide `1-row/prog` | `M=16`: `50.5 vs 17.9 us` (**`0.35x`**); `M=512`: `98.2 vs 54.9 us` (**`0.56x`**); `M=2048`: `312.8 vs 171.8 us` (**`0.55x`**) | Splitting a `1536`-wide row into `3` sequential `512`-wide UB loops tripled DMA/sync overhead vs one padded `2048`-wide burst. | Prefer single-burst UB loads when row fits inside UB (`~192 KiB`), and always gate custom kernels with an `NPUGraph.replay()` zero-regression check. |
| **Ascend 910B3** | `8x` `TP=8` naive profiler reading (`HCCL_OP_EXPANSION_MODE=AIV`) | Naive sum reported **`43.93%`** HCCL; true `rank0` is **`28.10%`**, fastest `rank6` is **`9.19%`** (`4.96x` skew) | `kernel_details.csv` logs parent `hcom_*` + duplicate child `AivKernel [Type=HCCL]`; uniform compute (`1.7%` spread) proves barrier-wait skew. | Run `npu-truth prof` to deduplicate `AivKernel [Type=HCCL]`, exclude `BroadcastTo`, and prefer `DP=2 x TP=4` for high concurrency (`C>=32`). |
| **MetaX C550** | Porting CUDA `warp32` `threads=128` FA2 template verbatim | `4.1–5.7 TFLOPS` vs MACA SDPA `82.6–152.9 TFLOPS` (**`>20x` loss**) | `xcore1002` is `Wave64`: `threads=128` launches only 2 waves/block and triggers scalar fallback in `legalize_vectorized_loop`. | Target `>= 256` threads/block for `Wave64`, keep row reductions fragment-resident (avoiding unnecessary SMEM staging saved **`2.17x`** on C550). |
| **AMD MI308X** | `FusedRMSNormInt8Quant` & `threads=128` FA2 on `TileLang 0.1.10` | `T.abs` fails with `Unresolved call tirx.fabs`; FA2 (`64x64, t128`) hits `18.8–22.7 TFLOPS` (`0.32x–0.33x` vs ROCm SDPA `57–71 TFLOPS`) | `tilelang 0.1.10` HIP codegen lacks `tirx.fabs`; `threads=128` under-utilizes `Wave64` CDNA3 CUs and lacks `num_split_q`/swizzle tuning. | Replace `T.abs(x)` with `T.max(x, -x)` (or upgrade TileLang); use `>= 256` threads with CDNA3 LDS/MFMA tile tuning. |

---

## 4. Anti-Illusion Verification Checklist

Before publishing or acting on any NPU/GPU benchmark number, verify these five invariants (automated via `npu-truth prof` and `npu-truth gauntlet`):

1. **Cold Cache & ABBA**: Flush `>= 2x LLC` (`>= 256–384 MiB` on Ascend `dav-c220`, `>= 512 MiB` on AMD CDNA3, `>= 64 MiB` on MetaX C550) and interleave `A -> B -> B -> A` to cancel thermal drift.
2. **Synchronized Device Timing**: Call explicit device synchronization before stopping clocks; never time asynchronous host enqueue calls.
3. **Zero-Row & Finite Guard**: Include all-zero rows (`0/0` quantization bomb) and non-finite (`NaN`/`Inf`) checks alongside Gaussian random tensors; sum kernel durations per iteration rather than taking raw event medians.
4. **Input Uniqueness & Buffer Mutation**: Verify `prefix_cache_hits == 0` on cold serving benchmarks and mutate input buffers in-place at the same pointer address (`id(buf)`) to rule out memoization.
5. **Response-Level `no_think` & Profiler Audit**: Confirm `reasoning_chars == 0` on `no_think` outputs (do not trust request flags blindly) and deduplicate `HCCL_OP_EXPANSION_MODE=AIV` child rows in Ascend `kernel_details.csv` / `op_summary_*.csv`.
