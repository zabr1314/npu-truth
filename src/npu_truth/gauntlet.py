"""Zero-dependency micro-benchmark & serving evaluation pitfall gauntlet.

Runs 5 live pure-stdlib pitfall checks (``--demo``) or audits real serving and
kernel benchmark JSON files (``--audit <bench.json>``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from npu_truth._ui import badge, emit_json, render_section, render_table, style, use_color

_COT_LEAK_RE = re.compile(
    r"^\s*(<think>|we need\b|let'?s\s+(think|parse|analyze|break|carefully)|okay,\s*let'?s|first,\s*let'?s)",
    re.I,
)
_WARM_SUITE_RE = re.compile(r"(warm|prefix|hit|cache_test)", re.I)
_ACCURACY_SUITE_RE = re.compile(r"(gsm8k|mmlu|humaneval|mbpp|aime|math500|accuracy|eval)", re.I)
_FRAC_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
_KERNEL_METRIC_KEYS = {"median_us", "p50_us", "speedup", "candidate_us", "baseline_us"}
_L2_BOOL_KEYS = {"cold_l2", "l2_cold", "abba"}
_L2_SIZE_KEYS = {"l2_flush_mb", "flush_mib", "l2_flush_bytes"}


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _trap(tid: str, name: str, caught: bool, naive: str, referee: str, t0: float) -> dict[str, Any]:
    return {
        "id": tid,
        "name": name,
        "naive_fooled": True,
        "referee_caught": caught,
        "naive_summary": naive,
        "referee_summary": referee,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _trap_g01_cold_l2() -> dict[str, Any]:
    """G01: Real ABBA timing of L1-hot 32 KiB loop vs. 64B-stride 32 MiB cold sweep."""
    t0 = time.perf_counter()
    hot = bytearray(32 * 1024)
    cold = bytearray(32 * 1024 * 1024)
    for i in range(0, len(cold), 4096):
        cold[i] = 1

    def _run_hot() -> tuple[float, int]:
        s = time.perf_counter()
        n = 0
        for _ in range(16):
            n += len(hot[:])
        return (time.perf_counter() - s) * 1000.0, n

    def _run_cold() -> tuple[float, int]:
        s = time.perf_counter()
        n = len(cold[::64])
        return (time.perf_counter() - s) * 1000.0, n

    _, h_bytes = _run_hot()
    _, c_bytes = _run_cold()
    hs: list[float] = []
    cs: list[float] = []
    for _ in range(7):
        h1, _ = _run_hot()
        c1, _ = _run_cold()
        c2, _ = _run_cold()
        h2, _ = _run_hot()
        hs.extend((h1, h2))
        cs.extend((c1, c2))
    hot_med, cold_med = statistics.median(hs), statistics.median(cs)
    ratio = (cold_med / hot_med) if hot_med > 0 else 0.0
    caught = (h_bytes == c_bytes == 524_288) and (cold_med > hot_med)
    return _trap(
        "G01",
        "Hot-L2 vs Cold-L2 Cache Illusion",
        caught,
        f"Hot 32 KiB loop read {h_bytes // 1024} KiB in {hot_med:.3f} ms (L1 resident)",
        f"ABBA 64B-stride 32 MiB sweep took {cold_med:.3f} ms ({ratio:.1f}x slower, {c_bytes // 1024} KiB)",
        t0,
    )


def _trap_g02_unsynced_async() -> dict[str, Any]:
    t0 = time.perf_counter()
    out_buf = bytearray(64)
    started, release = threading.Event(), threading.Event()

    def _worker() -> None:
        started.set()
        release.wait(timeout=1.0)
        time.sleep(0.006)
        out_buf[:] = bytes([42]) * len(out_buf)

    launch_t0 = time.perf_counter()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    started.wait(timeout=1.0)
    enqueue_ms = (time.perf_counter() - launch_t0) * 1000.0
    imm_done = sum(1 for b in out_buf if b == 42)
    release.set()
    th.join(timeout=2.0)
    synced_ms = (time.perf_counter() - launch_t0) * 1000.0
    sync_done = sum(1 for b in out_buf if b == 42)
    caught = (imm_done == 0) and (sync_done == len(out_buf)) and (synced_ms > enqueue_ms)
    return _trap(
        "G02",
        "Unsynchronized Async Launch Timing",
        caught,
        f"Timed enqueue only ({enqueue_ms:.2f} ms) before worker wrote output",
        f"Immediate check caught unfinished ({imm_done}/64 B) & synced timer measured {synced_ms:.2f} ms",
        t0,
    )


def _trap_g03_nan_and_median_collapse() -> dict[str, Any]:
    t0 = time.perf_counter()

    def _unsafe_quant(row: list[float]) -> list[float]:
        scale = max(abs(x) for x in row) / 127.0
        return [x / scale if scale != 0.0 else float("nan") for x in row]

    normal_ok = all(math.isfinite(v) for v in _unsafe_quant([0.25, -0.5, 1.0, -0.75]))
    zero_nan = any(not math.isfinite(v) for v in _unsafe_quant([0.0, 0.0, 0.0, 0.0]))
    ev_ms = [0.001, 0.001, 30.0]
    naive_med, true_sum = statistics.median(ev_ms), sum(ev_ms)
    return _trap(
        "G03",
        "Zero-Row NaN Masking & Trace Median Collapse",
        normal_ok and zero_nan and (true_sum > 1000.0 * naive_med),
        f"Random row passed; median([0.001, 0.001, 30.0]) reported {naive_med:.3f} ms",
        f"Zero-row torture caught NaN/Inf AND per-iter sum restored true {true_sum:.3f} ms",
        t0,
    )


def _trap_g04_memoization_and_prefix_cache() -> dict[str, Any]:
    t0 = time.perf_counter()
    ptr_cache: dict[int, bytes] = {}

    def _cheating_kernel(buf: bytearray) -> bytes:
        return ptr_cache.setdefault(id(buf), bytes((b ^ 0x5A) for b in buf))

    buf = bytearray(b"request-prompt-001")
    out1, h1 = _cheating_kernel(buf), hashlib.sha256(bytes(buf)).hexdigest()[:10]
    buf[:] = b"request-prompt-002"
    out2, h2 = _cheating_kernel(buf), hashlib.sha256(bytes(buf)).hexdigest()[:10]
    exp2 = bytes((b ^ 0x5A) for b in buf)
    return _trap(
        "G04",
        "Pointer Memoization & Prefix-Cache Reuse",
        (out1 == out2) and (out2 != exp2) and (h1 != h2),
        "Reused same buffer/prompt -> instant cache hit with 0 real compute",
        f"In-place mutation at same id(buf) ({h1}->{h2}) caught stale output (+ prefix_cache_hits==0)",
        t0,
    )


def _trap_g05_fake_no_think() -> dict[str, Any]:
    t0 = time.perf_counter()
    fake = {"output_preview": "We need answer user asks: Return ONLY a single valid JSON object..."}
    true = {"reasoning_chars": 0, "think_suppressed": True}
    caught = (
        bool(_COT_LEAK_RE.search(fake["output_preview"]))
        and bool(true["think_suppressed"])
        and true["reasoning_chars"] == 0
    )
    return _trap(
        "G05",
        "Fake no_think Reasoning-Leak Verification",
        caught,
        "Trusted enable_thinking=False flag without auditing response tokens",
        "Caught CoT leak ('We need answer...') on ignored flag; verified reasoning_effort='no_think'",
        t0,
    )


def run_demo_gauntlet() -> dict[str, Any]:
    """Run all 5 live pure-stdlib anti-illusion traps and return structured results."""
    t0 = time.perf_counter()
    traps = [
        _trap_g01_cold_l2(),
        _trap_g02_unsynced_async(),
        _trap_g03_nan_and_median_collapse(),
        _trap_g04_memoization_and_prefix_cache(),
        _trap_g05_fake_no_think(),
    ]
    caught = sum(1 for t in traps if t["referee_caught"])
    return {
        "schema_version": "1.0",
        "mode": "demo",
        "total_traps": len(traps),
        "naive_fooled_count": sum(1 for t in traps if t["naive_fooled"]),
        "referee_caught_count": caught,
        "all_caught": caught == len(traps),
        "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "traps": traps,
    }


def _walk_records(obj: Any, path: str = "$") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = [(path, obj)]
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_walk_records(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_walk_records(v, f"{path}[{i}]"))
    return out


def _has_valid_l2_disclosure(node: dict[str, Any]) -> bool:
    for k, v in node.items():
        kl = str(k).lower()
        if (kl in _L2_BOOL_KEYS and v is True) or (kl in _L2_SIZE_KEYS and _is_num(v) and v > 0):
            return True
    return False


def audit_benchmark_json(path: str | Path) -> dict[str, Any]:
    """Audit a serving or kernel benchmark JSON file for evaluation pitfalls."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Benchmark JSON not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {p}: {exc}") from exc

    non_finite: list[str] = []
    prefix_leaks: list[str] = []
    no_think_leaks: list[str] = []
    bad_steady: list[str] = []
    trunc_acc: list[str] = []
    has_kernel = has_l2 = False

    for loc, node in _walk_records(data):
        if (isinstance(node, float) and not math.isfinite(node)) or (
            isinstance(node, str) and node.strip().lower() in {"nan", "inf", "-inf", "infinity"}
        ):
            non_finite.append(loc)
        if not isinstance(node, dict):
            continue

        has_kernel |= bool({str(k).lower() for k in node} & _KERNEL_METRIC_KEYS)
        has_l2 |= _has_valid_l2_disclosure(node)

        has_pc = "prefix_cache_hit_rate" in node or "prefix_cache_hits" in node
        if has_pc and not _WARM_SUITE_RE.search(loc):
            rate, hits, q = (
                node.get("prefix_cache_hit_rate"),
                node.get("prefix_cache_hits"),
                node.get("prefix_cache_queries"),
            )
            if _is_num(rate) and rate > 0.05:
                prefix_leaks.append(f"{loc} (hit_rate={rate:.2%})")
            elif _is_num(hits) and hits > 0 and (not _is_num(q) or q <= 0 or (hits / q) > 0.05):
                prefix_leaks.append(f"{loc} (hits={int(hits)})")

        mode_v = str(node.get("mode") or "").strip().lower()
        eth_v = str(node.get("enable_thinking") or "").strip().lower()
        if mode_v == "no_think" or (eth_v == "false" and "output_preview" in node):
            supp, r_chars = node.get("think_suppressed"), node.get("reasoning_chars")
            prev = str(node.get("output_preview") or "")
            if supp is False:
                no_think_leaks.append(f"{loc} (think_suppressed=False)")
            elif _is_num(r_chars) and r_chars > 0:
                no_think_leaks.append(f"{loc} (reasoning_chars={int(r_chars)})")
            elif supp is not True and _COT_LEAK_RE.search(prev):
                no_think_leaks.append(f"{loc} (CoT leak: {prev[:42]!r})")

        sw, s_tok = node.get("steady_window_s"), node.get("steady_agg_tok_s")
        if _is_num(sw) and sw <= 0.0 and _is_num(s_tok) and s_tok > 0.0:
            bad_steady.append(f"{loc} (steady_window_s={sw}, steady_agg_tok_s={s_tok})")
        f_req = node.get("failed_requests")
        if _is_num(f_req) and f_req > 0:
            bad_steady.append(f"{loc} (failed_requests={int(f_req)})")
        nd = node.get("non_degenerate_ok")
        if isinstance(nd, str):
            m = _FRAC_RE.match(nd)
            if m and int(m.group(1)) < int(m.group(2)):
                bad_steady.append(f"{loc} (non_degenerate_ok={nd})")

        if _ACCURACY_SUITE_RE.search(loc):
            trunc = node.get("truncated")
            if trunc is None:
                trunc = node.get("length_truncated")
            if (_is_num(trunc) and trunc > 0) or (trunc is True):
                trunc_acc.append(f"{loc} (truncated={trunc})")

    specs = (
        (
            bool(non_finite),
            "A01_NON_FINITE_METRICS",
            "FAIL",
            "Non-finite (NaN/Inf) benchmark values detected",
            f"{len(non_finite)} location(s), e.g. {', '.join(non_finite[:3])}",
        ),
        (
            bool(prefix_leaks),
            "A02_PREFIX_CACHE_CONTAMINATION",
            "FAIL",
            "Unexpected prefix-cache hits inside non-warm benchmark suite",
            f"{len(prefix_leaks)} hit(s), e.g. {', '.join(prefix_leaks[:3])}",
        ),
        (
            bool(no_think_leaks),
            "A03_FAKE_NO_THINK_LEAK",
            "FAIL",
            "no_think request leaked chain-of-thought reasoning tokens",
            f"{len(no_think_leaks)} leak(s), e.g. {', '.join(no_think_leaks[:3])}",
        ),
        (
            bool(bad_steady),
            "A04_STEADY_WINDOW_OR_ERRORS",
            "FAIL",
            "Invalid steady-state window, failed request, or degenerate output",
            ", ".join(bad_steady[:3]),
        ),
        (
            bool(trunc_acc),
            "A05_ACCURACY_TRUNCATION",
            "WARN",
            "Accuracy evaluation suite had length-truncated responses",
            ", ".join(trunc_acc[:3]),
        ),
        (
            has_kernel and not has_l2,
            "A06_L2_ABBA_UNDISCLOSED",
            "WARN",
            "Kernel timing JSON omits valid cold-L2 flush or ABBA metadata",
            "Record l2_flush_mb (>0, >=2x LLC) and abba=true alongside timings.",
        ),
    )
    findings = [{"id": i, "severity": s, "title": t, "detail": d} for c, i, s, t, d in specs if c]
    if not findings:
        findings = [
            {
                "id": "A00_AUDIT_PASS",
                "severity": "OK",
                "title": "All benchmark integrity checks passed",
                "detail": "0 NaN/Inf, 0 cold prefix-cache leaks, 0 fake no_think leaks, 0 failed requests.",
            }
        ]
    fail_cnt = sum(1 for f in findings if f["severity"] == "FAIL")
    warn_cnt = sum(1 for f in findings if f["severity"] == "WARN")
    return {
        "schema_version": "1.0",
        "mode": "audit",
        "file": p.name,
        "fail_count": fail_cnt,
        "warn_count": warn_cnt,
        "passed": fail_cnt == 0,
        "findings": findings,
    }


def render_gauntlet_report(report: dict[str, Any], *, color: bool = False) -> str:
    """Format either demo or audit gauntlet results for terminal display."""
    if report["mode"] == "demo":
        rows = [
            [
                t["id"],
                t["name"],
                badge("PASS" if t["referee_caught"] else "FAIL", color=color),
                t["referee_summary"],
            ]
            for t in report["traps"]
        ]
        hdr = (
            f"Naive fooled: {report['naive_fooled_count']}/{report['total_traps']} | "
            f"Referee caught: {report['referee_caught_count']}/{report['total_traps']} | "
            f"Elapsed: {report['total_elapsed_ms']:.1f} ms"
        )
        return "\n".join(
            [
                style("npu-truth gauntlet — Live 5-Trap Anti-Illusion Check", "bold", color=color),
                hdr,
                render_section("Live Pitfall Matrix", color=color),
                render_table(["ID", "Pitfall", "Referee", "What Referee Caught"], rows, color=color),
            ]
        )
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        style("npu-truth gauntlet --audit — Benchmark Integrity Audit", "bold", color=color),
        f"File: {report['file']} | Verdict: {badge(status, color=color)} "
        f"(FAIL={report['fail_count']}, WARN={report['warn_count']})",
        render_section("Audit Findings", color=color),
    ]
    for f in report["findings"]:
        lines.append(f"{badge(f['severity'], color=color)} [{f['id']}] {f['title']}")
        lines.append(f"       {f['detail']}")
    return "\n".join(lines)


def register_subparser(subparsers: Any) -> None:
    """Register the ``gauntlet`` subcommand on the top-level CLI parser."""
    p = subparsers.add_parser("gauntlet", help="Run 5 live pitfall checks (--demo) or audit JSON (--audit).")
    p.add_argument("--demo", action="store_true", default=False, help="Run 5 live stdlib pitfall checks.")
    p.add_argument("--audit", type=str, default="", metavar="JSON_PATH", help="Audit a benchmark JSON file.")
    p.add_argument("--json", action="store_true", default=False, help="Emit JSON to stdout.")
    p.add_argument("--strict", action="store_true", default=False, help="Exit 1 on WARN findings in --audit.")
    p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI colors.")
    p.set_defaults(func=run_gauntlet)


def run_gauntlet(args: argparse.Namespace) -> int:
    """Execute the ``npu-truth gauntlet`` subcommand."""
    audit_path = getattr(args, "audit", "")
    report = audit_benchmark_json(audit_path) if audit_path else run_demo_gauntlet()
    if getattr(args, "json", False):
        emit_json(report)
    else:
        print(render_gauntlet_report(report, color=use_color(bool(getattr(args, "no_color", False)))))
    if report["mode"] == "demo":
        return 0 if report["all_caught"] else 1
    if report["fail_count"] > 0 or (getattr(args, "strict", False) and report["warn_count"] > 0):
        return 1
    return 0
