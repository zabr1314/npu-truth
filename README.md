# npu-truth

[![CI](https://github.com/zabr1314/npu-truth/actions/workflows/ci.yml/badge.svg)](https://github.com/zabr1314/npu-truth/actions/workflows/ci.yml)
[![Python 3.9 | 3.11 | 3.12](https://img.shields.io/badge/python-3.9%20%7C%203.11%20%7C%203.12-blue.svg)](#quick-start)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(pure%20stdlib)-brightgreen.svg)](#quick-start)

**A zero-dependency, pure-stdlib pre-flight, serving, topology, and profiler diagnostic CLI for Ascend NPU, MetaX, and ROCm LLM inference.**

> Built from real bring-up lessons on self-tested **`Ascend 910B3`**, **`Ascend 910C`**, **`MetaX C550`**, and **`AMD Instinct MI308X`** nodes — alongside upstream-maintainer-validated **`AMD Instinct MI325X`** (`ROCm/aiter#10266`) — so the next engineer spends 5 seconds running one command instead of 5 hours chasing silent container, OOM, serving, or profiler traps.

- **Python `>=3.9` standard library only** (`0` third-party packages — runs even in stripped containers without `torch`, `torch_npu`, or `numpy`).
- **CI-ready**: readable tables by default, `--json` for pipelines, clean exit codes (`0` OK, `1` critical issue / gate failure, `2` usage error).

## Quick Start

Try it offline in 3 seconds (zero hardware required):

```bash
pip install git+https://github.com/zabr1314/npu-truth.git && npu-truth prof --demo
```

Or from a local checkout:

```bash
pip install -e .
npu-truth --help
```

## What It Catches Out of the Box

### 1. Real Ascend `msprof` 2× HCCL Double-Count & Barrier Skew (`npu-truth prof --demo`)

When `HCCL_OP_EXPANSION_MODE=AIV` is enabled on Ascend 910B/910C, `kernel_details.csv` logs both parent `hcom_*` ops and child `AivKernel [Type=HCCL]` rows — inflating naive HCCL sums from **28.10% → 43.93%** while hiding **4.96×** multi-rank barrier skew (`rank6` true wire floor **9.19%**):

```text
$ npu-truth --no-color prof --demo
npu-truth prof — Ascend Profiler Audit
Source: kernel_details.csv+step_trace_time.csv | Artifacts: kd=1, step=8, op_stat=1, trace=0

HCCL Double-Count & Attribution Audit
-----------------------------------------
Accounting View                                        HCCL Time   Busy Total  HCCL Share
---------------------------------------------------  -----------  -----------  ----------
Naive sum (hcom + AivKernel + BroadcastTo)           1817.171 ms  4136.572 ms      43.93%
Corrected rank0 (AIV deduped, BroadcastTo excluded)   907.451 ms  3229.122 ms      28.10%
Fastest rank (rank6 true wire floor)                  233.190 ms  2538.503 ms       9.19%

Findings
------------------------
[WARN] HCCL_OP_EXPANSION_MODE=AIV 2x double-count removed
       Skipped 2 child AivKernel [Type=HCCL] row(s) (907.451 ms): naive 43.93% -> corrected 28.10%.
       Fix: Deduplicate child AivKernel [Type=HCCL] rows or check step_trace.
[INFO] BroadcastTo ops excluded from HCCL bucket
       Reclassified 3 BroadcastTo op(s) (2.269 ms) to Reshape_Mem_Index.
       Fix: Use \bbroadcast\b(?!to) instead of substring 'broadcast'.
[WARN] Multi-rank HCCL dominated by barrier-wait skew
       Compute spread across 8 ranks is 1.71%, while HCCL varies 4.96x (rank6 9.19% vs. rank4 33.40%).
       Fix: Inspect CPU pinning and prefer DPxTP over flat TP8.
```

> Note: `prof --demo` replays a sanitized 32-row exact-sum `kernel_details.csv` + 8-rank `step_trace_time.csv` snapshot preserving the exact measured `43.93% → 28.10%` and `rank6 9.19%` accounting totals.

### 2. Catching a 529 GiB OOM Before Renting 8×910B3 (`npu-truth plan --demo dsv41_oom`)

```text
$ npu-truth --no-color plan --demo dsv41_oom
npu-truth plan  —  deepseek_v4_1_demo (671.03B, fp8, 529.0 GiB) on 8x Ascend 910B3  [FAIL]
------------------------------------------------------------------------------
  Per-card budget: 54.86 GiB usable (60.96 GiB x 0.90; raw 64.0 GiB, 20 AIC / 40 AIV (-16.7% vs 910B2))
Layout              Fit     Weights(GiB)  Act+Graph  KV Avail  Max KV/Rep*
------------------  ------  ------------  ---------  --------  -----------
DP=8 x TP=1 (EP=1)  [FAIL]         529.0        3.0    -477.1            0
DP=4 x TP=2 (EP=2)  [FAIL]         264.5        3.0    -212.6            0
DP=2 x TP=4 (EP=4)  [FAIL]         132.2        3.0     -80.4            0
DP=1 x TP=8 (EP=8)  [FAIL]          66.1        3.0     -14.3            0
  * Analytical upper-bound KV estimate; real serving reserves ~6.7-7.4 GiB for graph capture and indexer buffers (e.g., ~370K-404K tok/rep on 8x910B3 DP=2xTP=4).

Deployment Advisories
-------------------------
  [FAIL] OOM intercepted BEFORE launch: 529.0 GiB weights (fp8) exceed 8x Ascend 910B3 usable budget (438.9 GiB; short ~90.1 GiB). Need >= 11 cards at fp8 OR quantize to W4A8/INT4 (~282 GiB).
```

## Five Diagnostic Commands

### 1. `npu-truth env` — 5-Second Host & Container Pre-Flight
Checks `npu-smi` / `mx-smi` / `rocm-smi`, raw vs torch-usable HBM, core-SKU notes (`910B3` 20 AIC / 40 AIV vs `910B2` 24/48), **`/dev/shm` ceiling** (catches `<=64 MiB` containers with actionable ZMQ TCP / `dp_shared_memory=false` guidance), `GLIBC < 2.34` wheel/GCC-9 warnings, `nproc` vs `nproc --all` affinity masking (`taskset` under `OMP_NUM_THREADS=1`), and `/proc/buddyinfo` 2 MiB page fragmentation (auto-detecting host `SC_PAGE_SIZE`, including 64 KiB ARM64 Linux).

```bash
npu-truth env          # inspect current machine
npu-truth env --demo   # preview a sanitized 8x910B3 64 MiB /dev/shm container snapshot
```

### 2. `npu-truth plan` — TP × DP × EP Memory Ledger & OOM Interceptor
Parses any HuggingFace `config.json` (Dense, MoE, MLA, GQA, hybrid `layer_types`, VLM `text_config`, W4A8/FP8/INT4/BF16, Engram tables) against chip budgets (`910b2`, `910b3`, `910c`, `c550`, `mi308x`, `mi325x`, `w7900d`) to catch weight or KV-context OOMs **before** provisioning hardware and compare `DP=2 × TP=4` vs `TP=8`.

```bash
npu-truth plan --config /path/to/config.json --chip 910b3 --cards 8 --ctx 131072
npu-truth plan --demo hy41 --shm-mib 64   # 152B LatentMoE + 26 GiB Engram (~156.6 GiB W4A8): DP=2xTP=4 vs TP=8
npu-truth plan --demo dsv41_oom           # illustrative 529 GiB FP8 checkpoint OOM check on 8x910B3
```

### 3. `npu-truth serve-audit` — Streaming SSE Serving Integrity Check
Pure-stdlib `asyncio` SSE auditor across 1 or N replicas (e.g. `DP=2 × TP=4`), supporting `--strict`, IPv6 hosts, and automatic HTTP-400 `ignore_eos` fallback:
- Verifies **100%-unique 8-gram prompts** (prevents accidental prefix-cache inflation) and diffs `/metrics` `prefix_cache_hits_delta == 0`.
- Reports **both `Steady` and `E2E` throughput** alongside `steady_window_s` and sweep-line active concurrency.
- Automatically probes `default` vs `enable_thinking=False` vs `reasoning_effort="no_think"` so you know immediately which parameter suppresses `<think>` traces on your served model.

```bash
npu-truth serve-audit --url http://127.0.0.1:30020 -c 16 --max-tokens 128
npu-truth serve-audit --demo --strict     # offline demo detecting ignored enable_thinking=False
```

### 4. `npu-truth prof` — Ascend `msprof` / Profiler Sanity Parser
Parses `step_trace_time.csv`, `op_statistic.csv`, `kernel_details.csv`, and `trace_view.json[.gz]` while deduplicating `HCCL_OP_EXPANSION_MODE=AIV` parent `hcom_*` + child `AivKernel`, excluding elementwise `BroadcastTo` from HCCL buckets, and surfacing per-rank (`rank0..rank7`) barrier straggler skew.

```bash
npu-truth prof /path/to/ASCEND_PROFILER_OUTPUT
npu-truth prof --demo --json              # machine-readable JSON output for CI
```

### 5. `npu-truth gauntlet` — 2-Second Benchmark Pitfall Check & JSON Auditor
Demonstrates and audits five common kernel/serving measurement traps (hot vs cold L2 cache, missing device synchronization, silent partial NaN masking, repeated-prompt prefix-cache inflation, and unverified `no_think` templates).

```bash
npu-truth gauntlet --demo                 # 2-sec live pure-stdlib 5-trap self-check
npu-truth gauntlet --audit bench.json     # audit your own benchmark JSON report (--strict fails on WARN)
```

## Empirical Cross-Chip Reference

See [docs/SILICON_TRUTH_TABLE.md](docs/SILICON_TRUTH_TABLE.md) for full cold-L2 measurements, verified wins, and honest architectural walls across self-tested **`Ascend 910B3`**, **`Ascend 910C`**, **`MetaX C550`**, **`AMD Instinct MI308X`**, and upstream-validated **`AMD Instinct MI325X`** (`ROCm/aiter#10266`).

## Feedback & New Hardware Presets

Stuck deploying a model on Ascend, MetaX, or ROCm? Open an Issue with your `config.json` (no weights needed) or a sanitized profiler trace — contributions for new chip presets and diagnostic rules are welcome.

## License

[Apache-2.0](LICENSE)
---

## Related Open-Source Weights & Hardware Benchmarks

- **Hugging Face Ascend W8A8 Collection**: [Single-Card Ascend 910B/910C Drop-In W8A8](https://huggingface.co/collections/zabr/single-card-ascend-910b-910c-drop-in-w8a8-6b37770ad617dd42fee292dd) (`Qwen3.5-9B`, `Qwen3.8-27B`, `Matrix-Game-4.0`, `SenseNova-Loop-9B`)
- **Open Benchmark Dataset (MIT)**: [zabr/PolarNPU-Ascend-910C-Benchmarks](https://huggingface.co/datasets/zabr/PolarNPU-Ascend-910C-Benchmarks)
- **ModelScope (China Mirror)**: [modelscope.cn/profile/zabr1314](https://modelscope.cn/profile/zabr1314)
- **Technical Exchange**: [X (`@Gprofessor516`)](https://x.com/Gprofessor516) · `yulin@yuyuanaigc.com`
