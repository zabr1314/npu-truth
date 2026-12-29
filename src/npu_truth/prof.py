"""Offline Ascend ``msprof`` / ``ASCEND_PROFILER_OUTPUT`` diagnostic parser.

Detects ``HCCL_OP_EXPANSION_MODE=AIV`` 2x double-counting, excludes ``BroadcastTo``
via ``\\bbroadcast\\b(?!to)``, and checks multi-rank ``step_trace_*.csv`` skew.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from npu_truth._ui import badge, emit_json, render_section, render_table, style, use_color

_HCCL_CORE = (
    r"hcom|hccl|allreduce|all_reduce|allgather|all_gather|reducescatter|reduce_scatter"
    r"|alltoall|all_to_all|sendrecv|mc2|dispatch_combine"
)
_HCCL_RE = re.compile(rf"({_HCCL_CORE}|\bbroadcast\b(?!to))", re.I)
_NAIVE_HCCL_RE = re.compile(rf"({_HCCL_CORE}|broadcast)", re.I)
_BROADCAST_TO_RE = re.compile(r"broadcastto", re.I)
_RANK_DIR_RE = re.compile(r"(?:rank|device)[_-]?(\d+)", re.I)
_MSPROF_DEV_RE = re.compile(r"(?:op_summary|step_trace|op_statistic)_(\d+)_", re.I)
_TRACE_SUFFIXES = (".trace.json", ".trace.json.gz", "trace_view.json", "trace_view.json.gz")
_BUCKET_RULES = tuple(
    (b, re.compile(pat, re.I))
    for b, pat in (
        ("MatMul_GEMM", r"(matmul|gemm|groupedmatmul|quantbatchmatmul|batchmatmul|linear)"),
        ("MoE_Routing_Combine", r"(moe|routing|unpermute|permute|topk|gating|expert|dispatch|combine)"),
        ("Attention_KV", r"(attention|flash|mla|paged|fia|kv_cache|gather_kv|rope|rotary|indexpool|idxpool)"),
        (
            "Norm_Quant_Elem",
            r"(rmsnorm|layernorm|norm|quant|swiglu|silu|gelu|ihc_|engram|add|mul|cast|softmax|sigmoid)",
        ),
        (
            "Reshape_Mem_Index",
            r"(broadcastto|slice|index|gather|scatter|transpose|concat|split|reshape|copy|fill|maskedfill)",
        ),
    )
)


def demo_profile_dir() -> Path:
    """Return the bundled sanitized 8-rank Ascend 910B3 TP=8 profiler fixture."""
    return Path(__file__).resolve().parent / "demo_data" / "ascend_910b3_tp8"


def _to_float(val: Any) -> float:
    s = "" if val is None else str(val).strip()
    if not s or s.lower() in {"na", "n/a", "nan", "none", "-"}:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _to_int(val: Any, default: int = 1) -> int:
    try:
        return max(1, int(float(str(val).strip())))
    except (ValueError, TypeError):
        return default


def _pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def _extract_rank_id(path: Path, device_id: str = "") -> str | None:
    dev = str(device_id).strip()
    if dev.isdigit():
        return dev
    m = _RANK_DIR_RE.search(str(path)) or _MSPROF_DEV_RE.search(path.name)
    return m.group(1) if m else None


def _extract_rank_key(path: Path, device_id: str = "") -> tuple[int, str]:
    rid = _extract_rank_id(path, device_id)
    return (int(rid), str(path)) if rid is not None else (10**9, str(path))


def _is_broadcast_to(name: str, op_type: str = "") -> bool:
    return bool(_BROADCAST_TO_RE.search(name) or _BROADCAST_TO_RE.search(op_type))


def _is_aiv_hccl_child(name: str, op_type: str = "", core_type: str = "") -> bool:
    low = name.strip().lower()
    if not low.startswith("aivkernel"):
        return False
    op_t = op_type.strip().upper()
    if op_t:
        return op_t == "HCCL"
    return low == "aivkernel" and core_type.strip().upper() in {"AI_VECTOR_CORE", "MIX_AIV"}


def classify_kernel(name: str, op_type: str = "") -> str:
    """Classify an Ascend kernel/op into a clean hardware attribution bucket."""
    if _is_broadcast_to(name, op_type):
        return "Reshape_Mem_Index"
    if op_type.strip().upper() == "HCCL" or _HCCL_RE.search(name):
        return "HCCL_Comm"
    combined = f"{name} {op_type}"
    for bucket, pat in _BUCKET_RULES:
        if pat.search(combined):
            return bucket
    return "Other"


def _aggregate_events(events: Iterable[tuple[str, str, str, float, int]]) -> dict[str, Any]:
    rows = [e for e in events if e[0] and e[3] > 0.0]
    has_parent = any(
        not _is_aiv_hccl_child(n, t, c)
        and not _is_broadcast_to(n, t)
        and (t.upper() == "HCCL" or bool(_HCCL_RE.search(n)))
        for n, t, c, _, _ in rows
    )
    naive_tot = naive_hccl = corr_tot = corr_hccl = aiv_us = bcast_us = 0.0
    aiv_rows = bcast_rows = launches = 0
    b_us: dict[str, float] = defaultdict(float)
    b_cnt: dict[str, int] = defaultdict(int)
    k_us: dict[str, float] = defaultdict(float)
    k_cnt: dict[str, int] = defaultdict(int)
    k_bucket: dict[str, str] = {}

    for name, op_type, core, dur_us, cnt in rows:
        naive_tot += dur_us
        if op_type.upper() == "HCCL" or _NAIVE_HCCL_RE.search(name):
            naive_hccl += dur_us
        if has_parent and _is_aiv_hccl_child(name, op_type, core):
            aiv_rows += cnt
            aiv_us += dur_us
            continue
        if _is_broadcast_to(name, op_type):
            bcast_rows += 1
            bcast_us += dur_us
        bucket = classify_kernel(name, op_type)
        corr_tot += dur_us
        if bucket == "HCCL_Comm":
            corr_hccl += dur_us
        b_us[bucket] += dur_us
        b_cnt[bucket] += cnt
        k_us[name] += dur_us
        k_cnt[name] += cnt
        k_bucket.setdefault(name, bucket)
        launches += cnt

    return {
        "naive_total_ms": round(naive_tot / 1000.0, 3),
        "naive_hccl_ms": round(naive_hccl / 1000.0, 3),
        "naive_hccl_pct": _pct(naive_hccl, naive_tot),
        "corrected_total_ms": round(corr_tot / 1000.0, 3),
        "corrected_hccl_ms": round(corr_hccl / 1000.0, 3),
        "corrected_hccl_pct": _pct(corr_hccl, corr_tot),
        "aiv_double_count_detected": aiv_rows > 0,
        "aiv_duplicate_rows_skipped": aiv_rows,
        "aiv_duplicate_ms_removed": round(aiv_us / 1000.0, 3),
        "broadcast_to_rows_reclassified": bcast_rows,
        "broadcast_to_ms_reclassified": round(bcast_us / 1000.0, 3),
        "total_launches": launches,
        "buckets_us": dict(b_us),
        "buckets_cnt": dict(b_cnt),
        "kernels_us": dict(k_us),
        "kernels_cnt": dict(k_cnt),
        "kernels_bucket": k_bucket,
    }


def _parse_step_trace_csv(path: Path) -> list[dict[str, Any]]:
    by_dev: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        for row in csv.DictReader(fh):
            dev = (row.get("Device_id") or row.get("Device ID") or "").strip() or (
                _extract_rank_id(path) or "0"
            )
            d = by_dev[dev]
            d["comp"] += _to_float(row.get("Computing"))
            c_no = _to_float(row.get("Communication(Not Overlapped)"))
            c_all = _to_float(row.get("Communication"))
            d["comm_no"] += c_no if c_no > 0 else c_all
            d["comm_all"] += c_all if c_all > 0 else c_no
            d["free"] += _to_float(row.get("Free"))
            d["stage"] += _to_float(row.get("Stage"))
    out: list[dict[str, Any]] = []
    for dev, v in sorted(by_dev.items(), key=lambda kv: _extract_rank_key(path, kv[0])):
        comp, c_no, c_all = v["comp"] / 1000.0, v["comm_no"] / 1000.0, v["comm_all"] / 1000.0
        free, stage = v["free"] / 1000.0, v["stage"] / 1000.0
        busy = comp + c_no
        stage = stage if stage > 0 else (busy + free)
        out.append(
            {
                "rank": f"rank{dev}",
                "device_id": dev,
                "computing_ms": round(comp, 3),
                "communication_ms": round(c_all, 3),
                "communication_not_overlapped_ms": round(c_no, 3),
                "free_ms": round(free, 3),
                "stage_ms": round(stage, 3),
                "busy_ms": round(busy, 3),
                "comm_pct_of_busy": _pct(c_no, busy),
                "comm_pct_of_stage": _pct(c_no, stage),
                "compute_pct_of_stage": _pct(comp, stage),
                "free_pct_of_stage": _pct(free, stage),
            }
        )
    return out


def _summarize_step_traces(step_files: list[Path]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(step_files, key=_extract_rank_key):
        for entry in _parse_step_trace_csv(p):
            if entry["device_id"] not in seen:
                seen.add(entry["device_id"])
                rows.append(entry)
    if not rows:
        return {}
    rows.sort(key=lambda r: int(r["device_id"]) if r["device_id"].isdigit() else 10**9)
    lo = min(rows, key=lambda r: r["communication_not_overlapped_ms"])
    hi = max(rows, key=lambda r: r["communication_not_overlapped_ms"])
    comps = [r["computing_ms"] for r in rows]
    spread = _pct(max(comps) - min(comps), sum(comps) / len(comps))
    lo_ms = lo["communication_not_overlapped_ms"]
    skew = round(hi["communication_not_overlapped_ms"] / lo_ms, 2) if lo_ms > 0 else 0.0
    return {
        "num_ranks": len(rows),
        "rank0": rows[0],
        "min_comm_rank": lo["rank"],
        "min_comm_ms": lo_ms,
        "min_comm_pct_of_busy": lo["comm_pct_of_busy"],
        "max_comm_rank": hi["rank"],
        "max_comm_ms": hi["communication_not_overlapped_ms"],
        "max_comm_pct_of_busy": hi["comm_pct_of_busy"],
        "comm_skew_ratio": skew,
        "compute_spread_pct": spread,
        "straggler_barrier_skew": bool(len(rows) >= 2 and skew >= 2.0 and spread <= 5.0),
        "per_rank": rows,
    }


def _match_step_rank(step: dict[str, Any], primary_file: Path | None) -> dict[str, Any] | None:
    if not step or not step.get("per_rank"):
        return None
    dev = _extract_rank_id(primary_file) if primary_file is not None else None
    if dev is not None:
        for row in step["per_rank"]:
            if row["device_id"] == dev:
                return row
    return step["rank0"]


def _load_kd_events(path: Path) -> list[tuple[str, str, str, float, int]]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        return [
            (
                (r.get("Name") or r.get("Op Name") or r.get("OP Name") or "").strip(),
                (r.get("Type") or r.get("OP Type") or r.get("Task Type") or "").strip(),
                (r.get("Accelerator Core") or r.get("Core Type") or r.get("Task Type") or "").strip(),
                _to_float(r.get("Duration(us)") or r.get("Task Duration(us)") or r.get("Total Time(us)")),
                1,
            )
            for r in csv.DictReader(fh)
        ]


def _load_op_stat_events(
    path: Path, step_row: dict[str, Any] | None
) -> list[tuple[str, str, str, float, int]]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        events = [
            (
                (r.get("OP Type") or r.get("Name") or "").strip(),
                "",
                (r.get("Core Type") or "").strip(),
                _to_float(r.get("Total Time(us)") or r.get("Duration(us)")),
                _to_int(r.get("Count"), 1),
            )
            for r in csv.DictReader(fh)
        ]
    if step_row and step_row["communication_not_overlapped_ms"] > 0:
        c_us = step_row["communication_not_overlapped_ms"] * 1000.0
        events.append(("HCCL_Comm (step_trace_time.csv)", "HCCL", "HCCL", c_us, 1))
    return events


def _load_trace_json_events(path: Path) -> list[tuple[str, str, str, float, int]]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid trace file {path.name}: {exc}") from exc
    events = payload.get("traceEvents", payload) if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise ValueError(f"Unsupported trace JSON structure in {path.name}")
    out: list[tuple[str, str, str, float, int]] = []
    for ev in events:
        if isinstance(ev, dict) and ev.get("ph") == "X" and ev.get("name"):
            cat = str(ev.get("cat") or "").strip()
            args_d = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            op_type = str(args_d.get("Task Type") or args_d.get("Type") or cat).strip()
            out.append((str(ev["name"]).strip(), op_type, cat, _to_float(ev.get("dur")), 1))
    return out


def _mk(fid: str, sev: str, title: str, detail: str, rec: str) -> dict[str, str]:
    return {"id": fid, "severity": sev, "title": title, "detail": detail, "recommendation": rec}


def _build_findings(
    p: dict[str, Any], step: dict[str, Any], matched: dict[str, Any] | None, has_kd: bool, src: str
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if p["aiv_double_count_detected"]:
        d = (
            f"Skipped {p['aiv_duplicate_rows_skipped']} child AivKernel [Type=HCCL] row(s) "
            f"({p['aiv_duplicate_ms_removed']:.3f} ms): naive {p['naive_hccl_pct']:.2f}% "
            f"-> corrected {p['corrected_hccl_pct']:.2f}%."
        )
        out.append(
            _mk(
                "PROF_AIV_DOUBLE_COUNT",
                "WARN",
                "HCCL_OP_EXPANSION_MODE=AIV 2x double-count removed",
                d,
                "Deduplicate child AivKernel [Type=HCCL] rows or check step_trace.",
            )
        )
    if p["broadcast_to_rows_reclassified"] > 0:
        d = (
            f"Reclassified {p['broadcast_to_rows_reclassified']} BroadcastTo op(s) "
            f"({p['broadcast_to_ms_reclassified']:.3f} ms) to Reshape_Mem_Index."
        )
        out.append(
            _mk(
                "PROF_BROADCAST_TO_MISCLASS",
                "INFO",
                "BroadcastTo ops excluded from HCCL bucket",
                d,
                "Use \\bbroadcast\\b(?!to) instead of substring 'broadcast'.",
            )
        )
    if step and step.get("straggler_barrier_skew"):
        d = (
            f"Compute spread across {step['num_ranks']} ranks is {step['compute_spread_pct']:.2f}%, "
            f"while HCCL varies {step['comm_skew_ratio']:.2f}x ({step['min_comm_rank']} "
            f"{step['min_comm_pct_of_busy']:.2f}% vs. {step['max_comm_rank']} "
            f"{step['max_comm_pct_of_busy']:.2f}%)."
        )
        out.append(
            _mk(
                "PROF_BARRIER_SKEW",
                "WARN",
                "Multi-rank HCCL dominated by barrier-wait skew",
                d,
                "Inspect CPU pinning and prefer DPxTP over flat TP8.",
            )
        )
    if matched and has_kd:
        ref = matched["comm_pct_of_busy"]
        delta = abs(p["corrected_hccl_pct"] - ref)
        d = (
            f"{matched['rank']} corrected HCCL = {p['corrected_hccl_pct']:.2f}% vs. "
            f"step_trace = {ref:.2f}% (delta {delta:.2f} pp)."
        )
        out.append(
            _mk(
                "PROF_STEP_TRACE_CROSSCHECK",
                "OK" if delta <= 1.0 else "WARN",
                "Kernel trace cross-checked against matched step_trace rank",
                d,
                "Use multi-rank step_trace_time.csv as ground truth.",
            )
        )
    if not out:
        out.append(
            _mk(
                "PROF_CLEAN",
                "OK",
                "No AIV double-count or BroadcastTo issue detected",
                f"Parsed {src} cleanly ({p['corrected_total_ms']:.3f} ms total).",
                "Compare multi-rank step_trace on distributed runs.",
            )
        )
    return out


def analyze_profile_dir(profile_dir: str | Path, *, top_k: int = 10) -> dict[str, Any]:
    """Analyze an Ascend profiler directory (or single trace file) offline."""
    if top_k < 1:
        raise ValueError("--top-k must be >= 1")
    root = Path(profile_dir)
    if not root.exists():
        raise FileNotFoundError(f"Profile path not found: {root}")
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())

    def _csv_match(p: Path, exact: str, prefix: str) -> bool:
        return p.name == exact or (p.name.startswith(prefix) and p.suffix == ".csv")

    step_files = [p for p in files if _csv_match(p, "step_trace_time.csv", "step_trace_")]
    kd_files = sorted(
        (p for p in files if _csv_match(p, "kernel_details.csv", "op_summary_")), key=_extract_rank_key
    )
    op_files = sorted(
        (p for p in files if _csv_match(p, "op_statistic.csv", "op_statistic_")), key=_extract_rank_key
    )
    trace_files = sorted(
        (
            p
            for p in files
            if p.name.endswith(_TRACE_SUFFIXES)
            or (p.name.startswith("msprof_") and p.name.endswith((".json", ".json.gz")))
        ),
        key=_extract_rank_key,
    )
    if not (step_files or kd_files or op_files or trace_files):
        raise ValueError(
            f"No Ascend profiler artifacts found under {root} "
            "(expected kernel_details/op_summary/step_trace/op_statistic CSV or *trace*/msprof_*.json[.gz])"
        )

    step = _summarize_step_traces(step_files)
    matched: dict[str, Any] | None = None
    if kd_files:
        matched = _match_step_rank(step, kd_files[0])
        source_kind = "kernel_details.csv+step_trace_time.csv" if step else "kernel_details.csv"
        parsed = _aggregate_events(_load_kd_events(kd_files[0]))
    elif op_files:
        matched = _match_step_rank(step, op_files[0])
        source_kind = "op_statistic.csv+step_trace_time.csv" if step else "op_statistic.csv"
        parsed = _aggregate_events(_load_op_stat_events(op_files[0], matched))
    elif trace_files:
        matched = _match_step_rank(step, trace_files[0])
        source_kind = "trace.json"
        parsed = _aggregate_events(_load_trace_json_events(trace_files[0]))
    else:
        if not step or "rank0" not in step:
            raise ValueError("step_trace_time.csv contains no rank timing rows")
        source_kind = "step_trace_time.csv"
        r0 = matched = step["rank0"]
        c_us = r0["communication_not_overlapped_ms"] * 1000.0
        parsed = _aggregate_events(
            [
                ("Computing (step_trace_time.csv)", "AI_CORE", "AI_CORE", r0["computing_ms"] * 1000.0, 1),
                ("HCCL_Comm (step_trace_time.csv)", "HCCL", "HCCL", c_us, 1),
            ]
        )

    tot_us = sum(parsed["buckets_us"].values())
    buckets = [
        {
            "bucket": b,
            "time_ms": round(us / 1000.0, 3),
            "pct": _pct(us, tot_us),
            "count": parsed["buckets_cnt"].get(b, 0),
        }
        for b, us in sorted(parsed["buckets_us"].items(), key=lambda kv: -kv[1])
    ]
    kb = parsed["kernels_bucket"]
    top_kernels = [
        {
            "name": n,
            "bucket": kb.get(n, classify_kernel(n)),
            "time_ms": round(us / 1000.0, 3),
            "pct": _pct(us, tot_us),
            "count": parsed["kernels_cnt"].get(n, 0),
        }
        for n, us in sorted(parsed["kernels_us"].items(), key=lambda kv: -kv[1])[:top_k]
    ]
    internal = {"buckets_us", "buckets_cnt", "kernels_us", "kernels_cnt", "kernels_bucket"}
    return {
        "schema_version": "1.0",
        "source_kind": source_kind,
        "primary_rank": matched["rank"] if matched else "rank0",
        "artifact_counts": {
            "kernel_details_csv": len(kd_files),
            "step_trace_time_csv": len(step_files),
            "op_statistic_csv": len(op_files),
            "trace_json": len(trace_files),
        },
        "audit": {k: v for k, v in parsed.items() if k not in internal},
        "buckets": buckets,
        "top_kernels": top_kernels,
        "step_trace_summary": step,
        "findings": _build_findings(parsed, step, matched, bool(kd_files), source_kind),
    }


def render_prof_report(report: dict[str, Any], *, color: bool = False) -> str:
    """Format an analysis report for human-readable terminal output."""
    a, step, cnt = report["audit"], report.get("step_trace_summary") or {}, report["artifact_counts"]
    pr = report.get("primary_rank", "rank0")
    lines = [
        style("npu-truth prof — Ascend Profiler Audit", "bold", color=color),
        f"Source: {report['source_kind']} | Artifacts: kd={cnt['kernel_details_csv']}, "
        f"step={cnt['step_trace_time_csv']}, op_stat={cnt['op_statistic_csv']}, trace={cnt['trace_json']}",
        render_section("HCCL Double-Count & Attribution Audit", color=color),
    ]
    rows = [
        [
            "Naive sum (hcom + AivKernel + BroadcastTo)",
            f"{a['naive_hccl_ms']:.3f} ms",
            f"{a['naive_total_ms']:.3f} ms",
            f"{a['naive_hccl_pct']:.2f}%",
        ],
        [
            f"Corrected {pr} (AIV deduped, BroadcastTo excluded)",
            f"{a['corrected_hccl_ms']:.3f} ms",
            f"{a['corrected_total_ms']:.3f} ms",
            f"{a['corrected_hccl_pct']:.2f}%",
        ],
    ]
    if step.get("num_ranks", 0) >= 2:
        lo_busy = next(r["busy_ms"] for r in step["per_rank"] if r["rank"] == step["min_comm_rank"])
        rows.append(
            [
                f"Fastest rank ({step['min_comm_rank']} true wire floor)",
                f"{step['min_comm_ms']:.3f} ms",
                f"{lo_busy:.3f} ms",
                f"{step['min_comm_pct_of_busy']:.2f}%",
            ]
        )
    hdrs = ["Accounting View", "HCCL Time", "Busy Total", "HCCL Share"]
    lines.append(render_table(hdrs, rows, right_align=(1, 2, 3), color=color))
    lines.append(render_section("Findings", color=color))
    for f in report["findings"]:
        lines.append(f"{badge(f['severity'], color=color)} {f['title']}")
        lines.append(f"       {f['detail']}")
        lines.append(f"       Fix: {f['recommendation']}")
    lines.append(render_section(f"Corrected Category Breakdown ({pr})", color=color))
    b_rows = [[b["bucket"], f"{b['time_ms']:.3f}", f"{b['pct']:.2f}%", b["count"]] for b in report["buckets"]]
    b_hdrs = ["Bucket", "Time (ms)", "Share (%)", "Rows/Ops"]
    lines.append(render_table(b_hdrs, b_rows, right_align=(1, 2, 3), color=color))
    if step.get("per_rank"):
        hdr = (
            f"Multi-Rank Step Trace ({step['num_ranks']} ranks | "
            f"HCCL skew {step['comm_skew_ratio']:.2f}x | Compute spread {step['compute_spread_pct']:.2f}%)"
        )
        lines.append(render_section(hdr, color=color))
        r_rows = [
            [
                r["rank"],
                f"{r['computing_ms']:.2f}",
                f"{r['communication_not_overlapped_ms']:.2f}",
                f"{r['free_ms']:.2f}",
                f"{r['stage_ms']:.2f}",
                f"{r['comm_pct_of_busy']:.2f}%",
            ]
            for r in step["per_rank"]
        ]
        r_hdrs = ["Rank", "Compute (ms)", "HCCL (ms)", "Free (ms)", "Stage (ms)", "HCCL/Busy"]
        lines.append(render_table(r_hdrs, r_rows, right_align=(1, 2, 3, 4, 5), color=color))
    if report["top_kernels"]:
        lines.append(render_section(f"Top {len(report['top_kernels'])} Kernels / Ops", color=color))
        k_rows = [
            [
                (k["name"][:48] + "...") if len(k["name"]) > 51 else k["name"],
                k["bucket"],
                f"{k['time_ms']:.3f}",
                f"{k['pct']:.2f}%",
            ]
            for k in report["top_kernels"]
        ]
        k_hdrs = ["Kernel / Op", "Bucket", "Time (ms)", "Share (%)"]
        lines.append(render_table(k_hdrs, k_rows, right_align=(2, 3), color=color))
    return "\n".join(lines)


def register_subparser(subparsers: Any) -> None:
    """Register the ``prof`` subcommand on the top-level CLI parser."""
    p = subparsers.add_parser("prof", help="Audit Ascend msprof/ASCEND_PROFILER_OUTPUT traces.")
    p.add_argument("profile_dir", nargs="?", default=None, help="Profiler directory or trace file.")
    p.add_argument("--demo", action="store_true", default=False, help="Replay 8-rank 910B3 TP=8 fixture.")
    p.add_argument("--top-k", type=int, default=10, help="Top kernels to show (default: 10).")
    p.add_argument("--json", action="store_true", default=False, help="Emit JSON to stdout.")
    p.add_argument("--out-json", type=str, default="", help="Optional path to write JSON summary.")
    p.add_argument("--strict", action="store_true", default=False, help="Exit 1 if warnings exist.")
    p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI colors.")
    p.set_defaults(func=run_prof)


def run_prof(args: argparse.Namespace) -> int:
    """Execute the ``npu-truth prof`` subcommand."""
    target = demo_profile_dir() if getattr(args, "demo", False) else getattr(args, "profile_dir", None)
    if target is None:
        raise ValueError("Provide a profiler directory path or pass --demo.")
    report = analyze_profile_dir(target, top_k=int(getattr(args, "top_k", 10)))
    if getattr(args, "demo", False):
        report["demo_fixture"] = "ascend_910b3_tp8"
    out_json = getattr(args, "out_json", "")
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if getattr(args, "json", False):
        emit_json(report)
    else:
        print(render_prof_report(report, color=use_color(bool(getattr(args, "no_color", False)))))
    if getattr(args, "strict", False):
        return 1 if any(f["severity"] in {"WARN", "FAIL"} for f in report["findings"]) else 0
    return 0
