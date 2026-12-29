Sanitized Real 8-Rank Ascend 910B3 TP=8 Profiler Fixture (`npu-truth prof --demo`)
==================================================================================

Hardware: 8x Ascend 910B3 (20 AIC / 40 AIV per card), CANN 9.0.0, TP=8 decode capture
Runtime:  HCCL_OP_EXPANSION_MODE=AIV (AI Vector Core collective expansion enabled)

Files included:
1. rank0..rank7/ASCEND_PROFILER_OUTPUT/step_trace_time.csv
   - Verbatim 8-rank hardware step trace timings exported by torch_npu.profiler.
   - Computing is uniform across all 8 ranks (~2,282 to 2,322 ms, 1.7% spread),
     while Communication varies 4.96x (233.19 ms on rank6 to 1,156.69 ms on rank4),
     demonstrating barrier-wait skew rather than wire congestion.

2. rank0/ASCEND_PROFILER_OUTPUT/op_statistic.csv
   - Verbatim 176-operator compute summary from rank0 (total compute = 2,321.685 ms,
     including 3 BroadcastTo tensor ops totaling 2.269 ms that naive "broadcast"
     regex scripts misclassify as HCCL communication).

3. rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv
   - Compact 32-row exact-summed replay fixture preserving the exact parent
     hcom_allReduce (907.451 ms) + child AivKernel [Type=HCCL] (907.451 ms)
     double-count and 3 BroadcastTo rows (2.269 ms) from the full trace:
       * Naive sum:     1,817.171 / 4,136.572 ms = 43.93% HCCL
       * Corrected:       907.451 / 3,229.122 ms = 28.10% HCCL (rank0)
       * Fastest rank:    233.190 / 2,538.503 ms =  9.19% HCCL (rank6)

Zero hostnames, IP addresses, local paths, or secrets are present in this fixture.
