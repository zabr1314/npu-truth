"""Zero-dependency terminal table, status badge, and JSON output helpers (Python >=3.9)."""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Sequence

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_COLORS = {
    "reset": "\x1b[0m", "bold": "\x1b[1m", "dim": "\x1b[2m",
    "green": "\x1b[32m", "yellow": "\x1b[33m", "red": "\x1b[31m", "cyan": "\x1b[36m",
}
_BADGE_STYLE = {"OK": "green", "PASS": "green", "WARN": "yellow", "FAIL": "red", "INFO": "cyan"}


def use_color(no_color: bool = False) -> bool:
    isatty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    return (not no_color) and (not os.environ.get("NO_COLOR")) and isatty


def style(text: str, *names: str, color: bool = False) -> str:
    if not color or not names:
        return text
    prefix = "".join(_COLORS.get(n, "") for n in names)
    return f"{prefix}{text}{_COLORS['reset']}" if prefix else text


def badge(level: str, *, color: bool = False) -> str:
    lvl = level.upper()
    c = _BADGE_STYLE.get(lvl)
    return style(f"[{lvl}]", "bold", c, color=color) if c else f"[{lvl}]"


def _vlen(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _pad(text: str, width: int, right: bool = False) -> str:
    pad = max(0, width - _vlen(text))
    return (" " * pad + text) if right else (text + " " * pad)


def render_section(title: str, *, color: bool = False) -> str:
    bar = "-" * min(78, max(24, _vlen(title) + 4))
    return f"\n{style(title, 'bold', 'cyan', color=color)}\n{style(bar, 'dim', color=color)}"


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    right_align: Sequence[int] = (),
    color: bool = False,
) -> str:
    hdrs = [str(h) for h in headers]
    srows = [[str(c) for c in row] for row in rows]
    ncols = len(hdrs)
    widths = [_vlen(h) for h in hdrs]
    for row in srows:
        for i in range(min(ncols, len(row))):
            widths[i] = max(widths[i], _vlen(row[i]))
    rset = set(right_align)
    lines = [
        "  ".join(style(_pad(hdrs[i], widths[i], i in rset), "bold", color=color) for i in range(ncols)),
        "  ".join("-" * widths[i] for i in range(ncols)),
    ]
    for row in srows:
        cells = [_pad(row[i] if i < len(row) else "", widths[i], i in rset) for i in range(ncols)]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
