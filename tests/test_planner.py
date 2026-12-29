"""Unit tests for ``npu_truth.planner`` (TP x DP x EP ledger & OOM interception)."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from npu_truth.cli import main
from npu_truth.planner import CHIP_SPECS, parse_hf_model_config, plan_deployment, resolve_chip

DEMO_CFG_DIR = Path(__file__).resolve().parent.parent / "src" / "npu_truth" / "demo_data" / "configs"


class TestPlanner(unittest.TestCase):
    def test_all_seven_chip_specs_resolve_and_calibrated(self) -> None:
        aliases = (
            "910b2", "910b3", "910c", "c550", "mi308x", "mi325x", "w7900d",
            "Ascend910B3", "MetaX-C550", "AMD-MI308X",
        )
        for alias in aliases:
            spec = resolve_chip(alias)
            self.assertIn(spec.key, CHIP_SPECS)
        self.assertEqual(resolve_chip("mi308x").usable_hbm_gib, 191.69)
        self.assertEqual(resolve_chip("c550").usable_hbm_gib, 63.59)
        self.assertEqual(resolve_chip("c550").hbm_bw_tb_s, 1.6)
        self.assertEqual(resolve_chip("910c").cores_note, "20 AIC / 40 AIV per die")

    def test_hy41_flash_8x910b3_recommends_dp2_tp4_and_compares_tp8(self) -> None:
        rep = plan_deployment(
            DEMO_CFG_DIR / "hy41_flash_w4a8.json",
            chip="910b3", cards=8, target_ctx=131072, shm_mib=64.0,
        )
        self.assertEqual(rep["overall"], "OK")
        self.assertAlmostEqual(rep["model"]["total_weight_gib"], 156.64, places=2)
        self.assertEqual(rep["recommended"]["dp"], 2)
        self.assertEqual(rep["recommended"]["tp"], 4)
        by_topic = {a["topic"]: a["message"] for a in rep["advisories"]}
        self.assertIn("dp2tp4_vs_tp8", by_topic)
        self.assertIn("dev_shm_64m", by_topic)
        self.assertIn("cluster total", by_topic["engram_tradeoff"])

    def test_kv_ctx_oom_vs_weight_oom_and_w4a8_estimate_math(self) -> None:
        kv_oom = plan_deployment(
            DEMO_CFG_DIR / "hy41_flash_w4a8.json", chip="910b3", cards=8, target_ctx=3_000_000
        )
        self.assertEqual(kv_oom["overall"], "FAIL")
        self.assertEqual(kv_oom["advisories"][0]["topic"], "kv_ctx_oom")

        bf16_oom = plan_deployment(
            DEMO_CFG_DIR / "deepseek_v41_fp8.json", chip="910b3", cards=8,
            dtype_override="bfloat16", weight_gib_override=1000.0,
        )
        # 1000 GiB BF16 -> W4A8 estimate = 1000 * (0.56 / 2.0) = 280 GiB
        self.assertIn("~280 GiB", bf16_oom["advisories"][0]["message"])

        w4_oom = plan_deployment(
            DEMO_CFG_DIR / "deepseek_v41_fp8.json", chip="910b3", cards=2,
            dtype_override="w4a8", weight_gib_override=200.0,
        )
        self.assertNotIn("quantize to W4A8", w4_oom["advisories"][0]["message"])

    def test_deepseek_v41_529gb_oom_intercepted_on_8x910b3_but_fits_mi325x(self) -> None:
        oom = plan_deployment(
            DEMO_CFG_DIR / "deepseek_v41_fp8.json", chip="910b3", cards=8, target_ctx=32768
        )
        self.assertEqual(oom["overall"], "FAIL")
        self.assertIsNone(oom["recommended"])
        self.assertEqual(oom["advisories"][0]["topic"], "oom_intercepted")
        self.assertIn("529", oom["advisories"][0]["message"])

        ok_mi = plan_deployment(
            DEMO_CFG_DIR / "deepseek_v41_fp8.json", chip="mi325x", cards=8, target_ctx=131072
        )
        self.assertEqual(ok_mi["overall"], "OK")
        self.assertIsNotNone(ok_mi["recommended"])

    def test_vlm_text_config_gptq_8bit_and_invalid_inputs(self) -> None:
        vlm_cfg = {
            "model_type": "hybrid_vlm",
            "text_config": {
                "num_hidden_layers": 16, "hidden_size": 4096,
                "num_attention_heads": 32, "num_key_value_heads": 8,
                "intermediate_size": 14336,
                "layer_types": ["linear_attention"] * 12 + ["full_attention"] * 4,
                "quantization_config": {"quant_method": "gptq", "bits": 8},
            },
        }
        parsed = parse_hf_model_config(vlm_cfg)
        self.assertEqual(parsed["weight_bytes_per_param"], 1.05)
        rep = plan_deployment(vlm_cfg, chip="w7900d", cards=1, target_ctx=16384)
        self.assertEqual(rep["overall"], "OK")
        self.assertEqual(rep["model"]["kv_bytes_per_token"], 16384)

        with self.assertRaises(ValueError):
            plan_deployment(vlm_cfg, chip="w7900d", cards=1, target_ctx=0)

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text("[]", encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = main(["plan", "--config", str(bad)])
            self.assertEqual(rc, 2)

    def test_cli_plan_demo_exit_codes(self) -> None:
        buf1 = StringIO()
        with redirect_stdout(buf1):
            rc1 = main(["plan", "--demo", "hy41", "--json"])
        self.assertEqual(rc1, 0)
        self.assertEqual(json.loads(buf1.getvalue())["overall"], "OK")

        buf2 = StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["plan", "--demo", "dsv41_oom", "--json"])
        self.assertEqual(rc2, 1)
        self.assertEqual(json.loads(buf2.getvalue())["overall"], "FAIL")


if __name__ == "__main__":
    unittest.main()
