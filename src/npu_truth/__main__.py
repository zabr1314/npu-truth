"""Module entrypoint for ``python -m npu_truth``."""

from __future__ import annotations

from npu_truth.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
