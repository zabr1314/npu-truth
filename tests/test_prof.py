"""Offline unit tests for ``npu_truth.prof`` (pure Python >=3.9 stdlib)."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from npu_truth import cli
from npu_truth.prof import analyze_profile_dir, classify_kernel, demo_profile_dir


class TestProf(unittest.TestCase):
    def test_demo_exact_4393_to_2810_and_rank6_919(self) -> None:
        report = analyze_profile_dir(demo_profile_dir(), top_k=8)
        audit = report["audit"]
        step = report["step_trace_summary"]

        self.assertEqual(report["source_kind"], "kernel_details.csv+step_trace_time.csv")
        self.assertTrue(audit["aiv_double_count_detected"])
        self.assertEqual(audit["aiv_duplicate_rows_skipped"], 2)
        self.assertAlmostEqual(audit["aiv_duplicate_ms_removed"], 907.451, places=2)
        self.assertEqual(audit["broadcast_to_rows_reclassified"], 3)
        self.assertAlmostEqual(audit["broadcast_to_ms_reclassified"], 2.269, places=2)

        self.assertAlmostEqual(audit["naive_hccl_pct"], 43.93, places=2)
        self.assertAlmostEqual(audit["corrected_hccl_pct"], 28.10, places=2)

        self.assertEqual(step["num_ranks"], 8)
        self.assertAlmostEqual(step["rank0"]["comm_pct_of_busy"], 28.10, places=2)
        self.assertEqual(step["min_comm_rank"], "rank6")
        self.assertAlmostEqual(step["min_comm_pct_of_busy"], 9.19, places=2)
        self.assertAlmostEqual(step["comm_skew_ratio"], 4.96, places=2)
        self.assertTrue(step["straggler_barrier_skew"])

        by_id = {f["id"]: f for f in report["findings"]}
        self.assertEqual(by_id["PROF_AIV_DOUBLE_COUNT"]["severity"], "WARN")
        self.assertEqual(by_id["PROF_BROADCAST_TO_MISCLASS"]["severity"], "INFO")
        self.assertEqual(by_id["PROF_BARRIER_SKEW"]["severity"], "WARN")
        self.assertEqual(by_id["PROF_STEP_TRACE_CROSSCHECK"]["severity"], "OK")

    def test_classify_kernel_excludes_broadcast_to(self) -> None:
        self.assertEqual(classify_kernel("BroadcastTo", "BroadcastTo"), "Reshape_Mem_Index")
        self.assertEqual(
            classify_kernel("BroadcastTo_41dadce325b0_high_performance", "BroadcastTo"),
            "Reshape_Mem_Index",
        )
        self.assertEqual(classify_kernel("hcom_broadcast__tp8", "HCCL"), "HCCL_Comm")
        self.assertEqual(classify_kernel("hcom_allReduce__tp8", "HCCL"), "HCCL_Comm")
        self.assertEqual(classify_kernel("QuantBatchMatmulV3_ND_NZ", "MIX_AIC"), "MatMul_GEMM")
        self.assertEqual(classify_kernel("MoeInitRoutingV3", "MIX_AIV"), "MoE_Routing_Combine")
        self.assertEqual(classify_kernel("FlashAttention_kv", "AI_VECTOR_CORE"), "Attention_KV")
        self.assertEqual(classify_kernel("_clamped_swiglu_quant_1536", "AI_VECTOR_CORE"), "Norm_Quant_Elem")

    def test_op_statistic_plus_step_trace_fallback(self) -> None:
        demo = demo_profile_dir()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "rank0" / "ASCEND_PROFILER_OUTPUT"
            out_dir.mkdir(parents=True)
            shutil.copy2(demo / "rank0" / "ASCEND_PROFILER_OUTPUT" / "op_statistic.csv", out_dir)
            shutil.copy2(demo / "rank0" / "ASCEND_PROFILER_OUTPUT" / "step_trace_time.csv", out_dir)

            report = analyze_profile_dir(td)
            self.assertEqual(report["source_kind"], "op_statistic.csv+step_trace_time.csv")
            self.assertFalse(report["audit"]["aiv_double_count_detected"])
            self.assertEqual(report["audit"]["broadcast_to_rows_reclassified"], 3)
            self.assertAlmostEqual(report["audit"]["corrected_hccl_pct"], 28.10, places=2)
            self.assertGreater(report["audit"]["naive_hccl_pct"], report["audit"]["corrected_hccl_pct"])

    def test_trace_json_gz_aiv_dedup(self) -> None:
        payload = {
            "traceEvents": [
                {"name": "hcom_allReduce_0", "cat": "HCCL", "ph": "X", "ts": 0, "dur": 1000.0},
                {
                    "name": "AivKernel",
                    "cat": "AI_VECTOR_CORE",
                    "ph": "X",
                    "ts": 0,
                    "dur": 1000.0,
                    "args": {"Task Type": "HCCL"},
                },
                {"name": "BroadcastTo_abc", "cat": "AI_VECTOR_CORE", "ph": "X", "ts": 1000, "dur": 100.0},
                {"name": "MatMulV3_gemm", "cat": "AI_CORE", "ph": "X", "ts": 1100, "dur": 900.0},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            gz_path = Path(td) / "sample.trace.json.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                json.dump(payload, fh)

            report = analyze_profile_dir(td)
            audit = report["audit"]
            self.assertEqual(report["source_kind"], "trace.json")
            self.assertTrue(audit["aiv_double_count_detected"])
            self.assertEqual(audit["aiv_duplicate_rows_skipped"], 1)
            self.assertEqual(audit["broadcast_to_rows_reclassified"], 1)
            self.assertAlmostEqual(audit["naive_hccl_pct"], 70.0, places=2)
            self.assertAlmostEqual(audit["corrected_hccl_pct"], 50.0, places=2)

    def test_step_trace_only_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "step_trace_time.csv"
            csv_path.write_text(
                "Device_id,Step,Computing,Communication(Not Overlapped),Overlapped,Communication,Free,Stage\n"
                "0,1,800000.0,200000.0,0.0,200000.0,100000.0,1100000.0\n",
                encoding="utf-8",
            )
            report = analyze_profile_dir(td)
            self.assertEqual(report["source_kind"], "step_trace_time.csv")
            self.assertAlmostEqual(report["audit"]["corrected_hccl_pct"], 20.0, places=2)
            self.assertEqual(report["findings"][0]["id"], "PROF_CLEAN")

    def test_cli_demo_json_strict_and_no_color(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "summary.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["prof", "--demo", "--json", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["demo_fixture"], "ascend_910b3_tp8")
            self.assertEqual(parsed["audit"]["naive_hccl_pct"], 43.93)
            self.assertTrue(out_json.exists())
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["audit"], parsed["audit"])

        buf_text = io.StringIO()
        with contextlib.redirect_stdout(buf_text):
            rc_strict = cli.main(["--no-color", "prof", "--demo", "--strict"])
        self.assertEqual(rc_strict, 1)
        out_text = buf_text.getvalue()
        self.assertNotIn("\x1b[", out_text)
        self.assertIn("43.93%", out_text)
        self.assertIn("28.10%", out_text)
        self.assertIn("9.19%", out_text)

    def test_cli_error_exit_codes(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["prof"]), 2)
            self.assertEqual(cli.main(["prof", "/nonexistent/prof/dir/xyz"]), 2)
            self.assertEqual(cli.main(["prof", "--demo", "--top-k", "0"]), 2)
        with tempfile.TemporaryDirectory() as td:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["prof", td]), 2)

    def test_demo_fixture_has_zero_pii_or_private_paths(self) -> None:
        forbidden = ("/Users/", "/home/", "/mnt/", "192.168.", "10.0.", "password", "secret_key")
        for p in demo_profile_dir().rglob("*"):
            if p.is_file():
                text = p.read_text(encoding="utf-8", errors="ignore")
                for token in forbidden:
                    self.assertNotIn(token, text, msg=f"Found forbidden token {token!r} in {p.name}")

    def test_header_only_step_trace_and_corrupt_gz_raise_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hdr_only = Path(td) / "step_trace_time.csv"
            hdr_only.write_text("Device_id,Step,Computing,Communication\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_profile_dir(hdr_only)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["prof", str(hdr_only)]), 2)

            bad_gz = Path(td) / "corrupt.trace.json.gz"
            bad_gz.write_bytes(b"not a real gzip stream")
            with self.assertRaises(ValueError):
                analyze_profile_dir(bad_gz)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["prof", str(bad_gz)]), 2)

    def test_non_hccl_aiv_compute_preserved_and_top_kernel_bucket_matches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kd = Path(td) / "kernel_details.csv"
            kd.write_text(
                "Name,Type,Accelerator Core,Duration(us)\n"
                "custom_comm_op,HCCL,HCCL,1000.0\n"
                "AivKernel,HCCL,AI_VECTOR_CORE,1000.0\n"
                "AivKernel_custom_relu,CustomRelu,AI_VECTOR_CORE,500.0\n"
                "MatMulV3_gemm,AI_CORE,AI_CORE,500.0\n",
                encoding="utf-8",
            )
            rep = analyze_profile_dir(kd)
            self.assertEqual(rep["audit"]["aiv_duplicate_rows_skipped"], 1)
            self.assertAlmostEqual(rep["audit"]["corrected_total_ms"], 2.0, places=3)
            self.assertAlmostEqual(rep["audit"]["corrected_hccl_pct"], 50.0, places=2)
            top_map = {k["name"]: k["bucket"] for k in rep["top_kernels"]}
            self.assertEqual(top_map["custom_comm_op"], "HCCL_Comm")
            self.assertIn("AivKernel_custom_relu", top_map)

    def test_msprof_raw_filenames_and_non_rank0_step_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d0 = Path(td) / "device_0" / "summary"
            d1 = Path(td) / "device_1" / "summary"
            d0.mkdir(parents=True)
            d1.mkdir(parents=True)
            (d0 / "step_trace_0_20261229.csv").write_text(
                "Device_id,Step,Computing,Communication(Not Overlapped),Communication,Free,Stage\n"
                "0,1,900000.0,100000.0,100000.0,0.0,1000000.0\n",
                encoding="utf-8",
            )
            (d1 / "step_trace_1_20261229.csv").write_text(
                "Device_id,Step,Computing,Communication(Not Overlapped),Communication,Free,Stage\n"
                "1,1,500000.0,500000.0,500000.0,0.0,1000000.0\n",
                encoding="utf-8",
            )
            # Only device_1 has op_summary_*.csv (50% HCCL matching rank1, NOT rank0's 10%)
            (d1 / "op_summary_1_20261229.csv").write_text(
                "Op Name,OP Type,Task Type,Task Duration(us)\n"
                "hcom_allReduce_0,HCCL,HCCL,500000.0\n"
                "AivKernel,HCCL,AI_VECTOR_CORE,500000.0\n"
                "MatMulV3_gemm,MatMulV3,AI_CORE,500000.0\n",
                encoding="utf-8",
            )
            rep = analyze_profile_dir(td)
            self.assertEqual(rep["primary_rank"], "rank1")
            self.assertAlmostEqual(rep["audit"]["corrected_hccl_pct"], 50.0, places=2)
            by_id = {f["id"]: f for f in rep["findings"]}
            self.assertEqual(by_id["PROF_STEP_TRACE_CROSSCHECK"]["severity"], "OK")
            self.assertIn("rank1 corrected HCCL = 50.00%", by_id["PROF_STEP_TRACE_CROSSCHECK"]["detail"])


if __name__ == "__main__":
    unittest.main()
