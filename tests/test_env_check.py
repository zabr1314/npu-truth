"""Unit tests for ``npu_truth.env_check`` (zero hardware required)."""

from __future__ import annotations

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO

from npu_truth.cli import main
from npu_truth.env_check import (
    evaluate_environment,
    load_demo_env_fixtures,
    parse_buddyinfo,
    parse_mx_smi,
    parse_npu_smi,
    parse_rocm_smi,
)

DEMO_NPU_SMI_910B3, DEMO_BUDDYINFO_FRAG = load_demo_env_fixtures()

SAMPLE_910C_DUAL_DIE = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.0.rc1                 Version: 25.0.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     Ascend910_9362      | OK            | 180.0       41                0    / 0             |
| 0     0                   | 0000:C1:00.0  | 5           2048 / 15079      1200 / 65536         |
| 1     1                   | 0000:C2:00.0  | 0           2048 / 15079      0    / 65536         |
+===========================+===============+====================================================+
| 0     0                   | 12345         | python3                       | 1200             |
+------------------------------------------------------------------------------------------------+
"""

SAMPLE_910B_HEALTH_NA = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc3                 Version: 24.1.rc3                                             |
+---------------------------+---------------+----------------------------------------------------+
| 0     910B3               | OK            | 92.0        38                0    / 0             |
| 0     0                   | 0000:C1:00.0  | 0           1024 / 15079      0    / 65536         |
| 1     910B3               | NA            | NA          NA                0    / 0             |
| 0     1                   | 0000:C2:00.0  | NA          0    / 15079      0    / 65536         |
+===========================+===============+====================================================+
"""

SAMPLE_MX_SMI_1ROW = """\
mx-smi version: 2.3.1
| 0   MetaX C550   | 41C   88W / 400W | 512 / 65536 MiB | 12% |
| 1   MetaX C550   | 39C   82W / 400W | 256 / 65536 MiB |  0% |
"""

SAMPLE_MX_SMI_2ROW = """\
|================================================================================|
| MX-SMI 2.2.3                     Kernel Mode Driver Version: 2.2.0             |
|------------------------------------+----------------------+--------------------|
| GPU      Name                      | Bus-id               | GPU-Util           |
| Temp     Pwr:Usage/Cap             | Memory-Usage         | GPU-State          |
|====================================+======================+====================|
| 0        MetaX C550                | 0000:1a:00.0         | 18%                |
| 38C      52W / 350W                | 1024/65116 MiB       | Available          |
| 1        MetaX C550                | 00000000:2a:00.0     | 0%                 |
| 36C      48W / 350W                | 512/65116 MiB        | Available          |
+------------------------------------+----------------------+--------------------+
"""

SAMPLE_ROCM_SMI = """\
GPU[0]          : Card series:          AMD Instinct MI308X
GPU[0]          : Card Model:           0x74a9
GPU[0]          : VRAM Total Memory (B): 205825572864
GPU[0]          : VRAM Total Used Memory (B): 1073741824
GPU[0]          : GPU use (%): 4
"""


class TestEnvCheck(unittest.TestCase):
    def test_parse_npu_smi_910b3_910c_and_unhealthy_na(self) -> None:
        ver, devs, procs = parse_npu_smi(DEMO_NPU_SMI_910B3)
        self.assertEqual(ver, "24.1.rc3")
        self.assertEqual(len(devs), 8)
        self.assertEqual(procs, 0)
        self.assertEqual(devs[0].mem_total_mib, 65536)
        self.assertIn("20 AIC / 40 AIV", devs[0].note)

        ver_c, devs_c, procs_c = parse_npu_smi(SAMPLE_910C_DUAL_DIE)
        self.assertEqual(ver_c, "25.0.rc1")
        self.assertEqual(len(devs_c), 2)
        self.assertEqual(procs_c, 1)
        self.assertEqual(devs_c[0].mem_used_mib, 1200)
        self.assertIn("910C", devs_c[0].note)

        _, na_devs, _ = parse_npu_smi(SAMPLE_910B_HEALTH_NA)
        self.assertEqual(len(na_devs), 2)
        self.assertEqual(na_devs[1].health, "NA")
        rep = evaluate_environment(
            npu_smi_out=SAMPLE_910B_HEALTH_NA, shm_used_mib=10.0, shm_total_mib=16384.0,
            glibc_str="glibc 2.35", total_cpus=64, visible_cpus=64, cgroup_cpus=None,
            omp_threads="1", buddyinfo_text="Node 0, zone Normal 1 1 1 1 1 1 1 1 1 120 40\n",
        )
        self.assertEqual(rep["overall"], "FAIL")

    def test_parse_mx_smi_1row_2row_and_rocm_smi_hex_model(self) -> None:
        ver1, mdevs1 = parse_mx_smi(SAMPLE_MX_SMI_1ROW)
        self.assertEqual(ver1, "2.3.1")
        self.assertEqual(len(mdevs1), 2)

        ver2, mdevs2 = parse_mx_smi(SAMPLE_MX_SMI_2ROW)
        self.assertEqual(ver2, "2.2.3")
        self.assertEqual(len(mdevs2), 2)
        self.assertEqual(mdevs2[0].mem_used_mib, 1024)
        self.assertEqual(mdevs2[0].mem_total_mib, 65116)
        self.assertEqual(mdevs2[0].util_pct, 18.0)
        self.assertEqual(mdevs2[1].bus_id, "00000000:2a:00.0")

        _, rdevs = parse_rocm_smi(SAMPLE_ROCM_SMI)
        self.assertEqual(len(rdevs), 1)
        self.assertEqual(rdevs[0].name, "AMD Instinct MI308X")
        self.assertEqual(rdevs[0].mem_used_mib, 1024)

    def test_64m_shm_glibc231_false_pinning_and_buddyinfo(self) -> None:
        rep = evaluate_environment(
            npu_smi_out=DEMO_NPU_SMI_910B3, shm_used_mib=1.2, shm_total_mib=64.0,
            glibc_str="glibc 2.31", total_cpus=192, visible_cpus=1, cgroup_cpus=None,
            omp_threads="1", buddyinfo_text=DEMO_BUDDYINFO_FRAG,
        )
        self.assertEqual(rep["overall"], "FAIL")
        by_check = {f["check"]: f for f in rep["findings"]}
        self.assertEqual(by_check["dev_shm"]["status"], "FAIL")
        self.assertIn("ZMQ TCP", by_check["dev_shm"]["advice"])
        self.assertIn("Engram / vLLM-Ascend", by_check["dev_shm"]["advice"])
        self.assertEqual(by_check["glibc"]["status"], "WARN")
        self.assertEqual(by_check["cpu_affinity"]["status"], "WARN")
        self.assertIn("0-95", by_check["cpu_affinity"]["advice"])
        self.assertEqual(by_check["buddyinfo_2m"]["status"], "WARN")

    def test_buddyinfo_64k_arm64_and_healthy_910b3_ok(self) -> None:
        arm64_buddy = "Node 0, zone Normal 10 10 10 10 10 50 20\n"
        b64 = parse_buddyinfo(arm64_buddy, page_size_bytes=65536)
        self.assertEqual(b64["target_2m_order"], 5)
        self.assertEqual(b64["free_2m_blocks"], 90)
        with self.assertRaises(ValueError):
            parse_buddyinfo(arm64_buddy, page_size_bytes=0)

        healthy_buddy = "Node 0, zone Normal 100 100 100 100 100 100 100 100 100 120 40\n"
        b4 = parse_buddyinfo(healthy_buddy)
        self.assertEqual(b4["free_2m_blocks"], 200)
        rep = evaluate_environment(
            npu_smi_out=DEMO_NPU_SMI_910B3, shm_used_mib=10.0, shm_total_mib=16384.0,
            glibc_str="glibc 2.35", total_cpus=64, visible_cpus=64, cgroup_cpus=None,
            omp_threads="1", buddyinfo_text=healthy_buddy,
        )
        self.assertEqual(rep["overall"], "OK")

    def test_cli_env_demo_json(self) -> None:
        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(["env", "--demo", "--json"])
        self.assertEqual(rc, 1)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertEqual(len(data["devices"]), 8)


if __name__ == "__main__":
    unittest.main()
