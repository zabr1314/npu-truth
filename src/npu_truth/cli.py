"""Top-level CLI entrypoint for ``npu-truth``."""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Sequence

from npu_truth import __version__

_SUBCOMMAND_MODULES = (
    "env_check",
    "serve_audit",
    "planner",
    "prof",
    "gauntlet",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="npu-truth",
        description=(
            "Zero-dependency pre-flight, serving, topology, and profiler diagnostics for "
            "Ascend NPU, MetaX, and ROCm LLM inference."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  npu-truth env                                    # 5-sec host & container pre-flight\n"
            "  npu-truth plan --config cfg.json --chip 910b3 --cards 8\n"
            "  npu-truth serve-audit --url http://127.0.0.1:8000\n"
            "  npu-truth prof --demo                            # replay 43.93% -> 28.10% HCCL audit\n"
            "  npu-truth gauntlet --demo                        # 2-sec micro-benchmark pitfall check\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--no-color",
        action="store_true",
        default=False,
        help="Disable ANSI color output (also honored via NO_COLOR=1).",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    for mod_name in _SUBCOMMAND_MODULES:
        try:
            mod = importlib.import_module(f"npu_truth.{mod_name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"npu_truth.{mod_name}":
                continue
            raise
        mod.register_subparser(subparsers)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    try:
        return int(func(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
