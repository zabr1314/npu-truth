"""Offline unit tests for ``npu_truth.gauntlet`` (pure Python >=3.9 stdlib)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from npu_truth import cli
from npu_truth.gauntlet import audit_benchmark_json, run_demo_gauntlet


class TestGauntlet(unittest.TestCase):
    def test_demo_catches_all_five_traps_fast(self) -> None:
        report = run_demo_gauntlet()
        self.assertEqual(report["mode"], "demo")
        self.assertEqual(report["total_traps"], 5)
        self.assertEqual(report["naive_fooled_count"], 5)
        self.assertEqual(report["referee_caught_count"], 5)
        self.assertTrue(report["all_caught"])
        self.assertLess(report["total_elapsed_ms"], 2000.0)
        self.assertEqual([t["id"] for t in report["traps"]], ["G01", "G02", "G03", "G04", "G05"])
        self.assertIn("x slower", report["traps"][0]["referee_summary"])

    def test_audit_clean_serving_json_passes(self) -> None:
        clean_payload = {
            "tag": "clean_serving_run",
            "suites": {
                "c1_domains_by_mode": {
                    "no_think": {
                        "json": {
                            "mode": "no_think",
                            "enable_thinking": "false",
                            "reasoning_effort_sent": "no_think",
                            "reasoning_chars": 0,
                            "think_suppressed": True,
                            "output_preview": '{"cluster_id":"ok"}',
                            "metrics_delta": {
                                "prefix_cache_hits": 0.0,
                                "prefix_cache_queries": 200.0,
                                "prefix_cache_hit_rate": 0.0,
                            },
                        }
                    }
                },
                "c32": {
                    "failed_requests": 0,
                    "steady_window_s": 14.2,
                    "steady_agg_tok_s": 684.56,
                },
                "gsm8k": {"score": "12/12", "truncated": 0},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "clean.json"
            p.write_text(json.dumps(clean_payload), encoding="utf-8")
            report = audit_benchmark_json(p)
            self.assertTrue(report["passed"])
            self.assertEqual(report["fail_count"], 0)
            self.assertEqual(report["warn_count"], 0)
            self.assertEqual(report["findings"][0]["id"], "A00_AUDIT_PASS")

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gauntlet", "--audit", str(p)]), 0)

    def test_audit_catches_fake_no_think_prefix_leak_and_bad_steady(self) -> None:
        bad_payload = {
            "tag": "leaky_run",
            "suites": {
                "c1_domains_by_mode": {
                    "no_think": {
                        "json": {
                            "mode": "no_think",
                            "enable_thinking": "false",
                            "output_preview": "We need answer user asks: Return ONLY JSON...",
                            "metrics_delta": {
                                "prefix_cache_hits": 192.0,
                                "prefix_cache_queries": 200.0,
                                "prefix_cache_hit_rate": 0.96,
                            },
                        }
                    }
                },
                "c64": {
                    "failed_requests": 2,
                    "steady_window_s": 0.0,
                    "steady_agg_tok_s": 999.0,
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text(json.dumps(bad_payload), encoding="utf-8")
            report = audit_benchmark_json(p)
            self.assertFalse(report["passed"])
            ids = {f["id"] for f in report["findings"]}
            self.assertIn("A02_PREFIX_CACHE_CONTAMINATION", ids)
            self.assertIn("A03_FAKE_NO_THINK_LEAK", ids)
            self.assertIn("A04_STEADY_WINDOW_OR_ERRORS", ids)

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gauntlet", "--audit", str(p)]), 1)

    def test_audit_allows_explicit_warm_prefix_suite(self) -> None:
        payload = {
            "suites": {
                "niah_128k_warm_prefix": {
                    "metrics_delta": {
                        "prefix_cache_hits": 120000.0,
                        "prefix_cache_queries": 121000.0,
                        "prefix_cache_hit_rate": 0.9917,
                    }
                }
            }
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "warm.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            report = audit_benchmark_json(p)
            self.assertTrue(report["passed"])
            self.assertEqual(report["fail_count"], 0)

    def test_audit_nan_and_kernel_l2_disclosure_and_strict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_nan = Path(td) / "nan.json"
            p_nan.write_text(json.dumps({"speedup": "NaN", "median_us": 12.3}), encoding="utf-8")
            rep_nan = audit_benchmark_json(p_nan)
            ids_nan = {f["id"] for f in rep_nan["findings"]}
            self.assertIn("A01_NON_FINITE_METRICS", ids_nan)
            self.assertIn("A06_L2_ABBA_UNDISCLOSED", ids_nan)

            p_warn = Path(td) / "kernel_no_meta.json"
            p_warn.write_text(
                json.dumps({"results": [{"median_us": 42.1, "speedup": 2.5}]}), encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gauntlet", "--audit", str(p_warn)]), 0)
                self.assertEqual(cli.main(["gauntlet", "--audit", str(p_warn), "--strict"]), 1)

            p_ok = Path(td) / "kernel_with_meta.json"
            p_ok.write_text(
                json.dumps(
                    {"l2_flush_mb": 384, "abba": True, "results": [{"median_us": 42.1, "speedup": 2.5}]}
                ),
                encoding="utf-8",
            )
            rep_ok = audit_benchmark_json(p_ok)
            self.assertTrue(rep_ok["passed"])
            self.assertEqual(rep_ok["warn_count"], 0)

    def test_audit_accuracy_truncation_warn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gsm8k_trunc.json"
            p.write_text(
                json.dumps({"suites": {"gsm8k_no_think": {"score": "10/12", "truncated": 2}}}),
                encoding="utf-8",
            )
            rep = audit_benchmark_json(p)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["warn_count"], 1)
            self.assertEqual(rep["findings"][0]["id"], "A05_ACCURACY_TRUNCATION")

    def test_cli_demo_json_default_and_errors(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["gauntlet", "--demo", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_caught"])

        buf_txt = io.StringIO()
        with contextlib.redirect_stdout(buf_txt):
            rc_default = cli.main(["--no-color", "gauntlet"])
        self.assertEqual(rc_default, 0)
        self.assertNotIn("\x1b[", buf_txt.getvalue())
        self.assertIn("G05", buf_txt.getvalue())

        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["gauntlet", "--audit", "/nonexistent/file.json"]), 2)
        with tempfile.TemporaryDirectory() as td:
            bad_json = Path(td) / "broken.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["gauntlet", "--audit", str(bad_json)]), 2)

    def test_audit_false_l2_disclosure_and_bool_not_coerced_to_int(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_false = Path(td) / "false_l2.json"
            p_false.write_text(
                json.dumps(
                    {
                        "cold_l2": False,
                        "abba": False,
                        "l2_flush_mb": 0,
                        "results": [{"median_us": 10.0, "speedup": 2.0}],
                    }
                ),
                encoding="utf-8",
            )
            rep_false = audit_benchmark_json(p_false)
            self.assertEqual({f["id"] for f in rep_false["findings"]}, {"A06_L2_ABBA_UNDISCLOSED"})

            p_bool = Path(td) / "bool_fields.json"
            p_bool.write_text(
                json.dumps(
                    {
                        "suites": {
                            "c1": {
                                "prefix_cache_hit_rate": True,
                                "steady_window_s": False,
                                "steady_agg_tok_s": 500.0,
                                "failed_requests": True,
                                "reasoning_chars": True,
                                "mode": "no_think",
                                "think_suppressed": True,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            rep_bool = audit_benchmark_json(p_bool)
            self.assertTrue(rep_bool["passed"])
            self.assertEqual(rep_bool["findings"][0]["id"], "A00_AUDIT_PASS")


if __name__ == "__main__":
    unittest.main()
