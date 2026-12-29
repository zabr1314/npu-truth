"""End-to-end CLI smoke tests, UI checks, and line-budget guardrail for ``npu-truth``."""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from npu_truth._ui import badge, render_section
from npu_truth.cli import build_parser, main

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "npu_truth"


class TestCli(unittest.TestCase):
    def test_help_and_all_five_subcommands_registered(self) -> None:
        parser = build_parser()
        help_txt = parser.format_help()
        for cmd in ("env", "serve-audit", "plan", "prof", "gauntlet"):
            self.assertIn(cmd, help_txt)

        buf = StringIO()
        with redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        self.assertIn("npu-truth", buf.getvalue())

    def test_top_level_no_color_not_clobbered_by_any_subcommand(self) -> None:
        parser = build_parser()
        for cmd in ("env", "serve-audit", "plan", "prof", "gauntlet"):
            ns = parser.parse_args(["--no-color", cmd, "--demo"])
            self.assertTrue(ns.no_color, msg=f"--no-color clobbered by subcommand {cmd}")

    def test_render_section_bar_uses_visible_width(self) -> None:
        colored = render_section(f"Title {badge('OK', color=True)}", color=False)
        plain = render_section("Title [OK]", color=False)
        self.assertEqual(colored.splitlines()[-1], plain.splitlines()[-1])

    def test_all_five_demos_render_cleanly(self) -> None:
        for argv, expected_rc in (
            (["--no-color", "env", "--demo"], 1),
            (["--no-color", "plan", "--demo", "hy41", "--shm-mib", "64"], 0),
            (["--no-color", "plan", "--demo", "dsv41_oom"], 1),
            (["--no-color", "serve-audit", "--demo"], 0),
            (["--no-color", "serve-audit", "--demo", "--strict"], 1),
            (["--no-color", "prof", "--demo"], 0),
            (["--no-color", "gauntlet", "--demo"], 0),
        ):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = main(argv)
            self.assertEqual(rc, expected_rc, msg=f"argv={argv}")
            self.assertGreater(len(buf.getvalue().strip()), 40)

    def test_production_line_budget_under_2800(self) -> None:
        total_lines = sum(
            len(p.read_text(encoding="utf-8").splitlines()) for p in SRC_DIR.glob("*.py")
        )
        self.assertLessEqual(
            total_lines, 2800, msg=f"Production code exceeded 2,800 lines: {total_lines}"
        )


if __name__ == "__main__":
    unittest.main()
