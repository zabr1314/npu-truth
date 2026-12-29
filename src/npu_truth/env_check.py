"""Host, container, and accelerator pre-flight diagnostics (``npu-truth env``)."""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from npu_truth._ui import badge, emit_json, render_section, render_table, use_color

CmdRunner = Callable[[list[str], float], tuple[int, str, str]]

_PCI = r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]"
_NPU_VER_RE = re.compile(r"Version\s*:\s*([^\s|]+)", re.IGNORECASE)
_NPU_HDR_RE = re.compile(r"^(\d+)\s+(.+)$")
_NPU_CHIP_RE = re.compile(r"^(\d+)(?:\s+(?:\d+|NA|N/A|-))?$")
_BUS_ID_RE = re.compile(rf"^(?:{_PCI}|NA|N/A|-)$")
_PCI_BUS_RE = re.compile(rf"^{_PCI}$")
_USAGE_PAIR_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_MX_1ROW_RE = re.compile(
    r"^\|\s*(\d+)\s+([^|]+?)\s*\|\s*[^|]*\|\s*(\d+)\s*/\s*(\d+)\s*(?:MiB|MB)\s*\|\s*(\d+)%",
    re.IGNORECASE,
)
_MX_2ROW_HDR_RE = re.compile(rf"^\|\s*(\d+)\s+([^|]+?)\s*\|\s*({_PCI})\s*\|\s*([^|]*)\|")
_MX_MEM_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*(?:MiB|MB)", re.IGNORECASE)
_NA_TOKENS = frozenset({"NA", "N/A", "-", "--"})
_ASCEND_SKU_NOTES: tuple[tuple[str, str], ...] = (
    ("910b3", "20 AIC / 40 AIV (-16.7% vs 910B2 24/48); ~60.96 GiB torch-usable out of 64 GiB HBM"),
    ("910b4", "20 AIC / 40 AIV, 32 GiB HBM (~30.2 GiB usable)"),
    ("910b2", "24 AIC / 48 AIV, 64 GiB HBM (~60.96 GiB usable)"),
    ("910_9362", "Atlas A3 / 910C dual-die SKU (20 AIC / 40 AIV per die, 64 GiB HBM/die)"),
    ("910_93", "Atlas A3 / 910C multi-die SKU (64 GiB HBM/die)"),
)
_DEMO_DIR = Path(__file__).resolve().parent / "demo_data" / "env"


@dataclass(frozen=True)
class AccelDevice:
    vendor: str
    index: int
    name: str
    health: str
    mem_used_mib: int
    mem_total_mib: int
    util_pct: float | None = None
    bus_id: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mem_total_gib"] = round(self.mem_total_mib / 1024.0, 2)
        return d


@dataclass(frozen=True)
class EnvFinding:
    check: str
    status: str  # OK | WARN | FAIL | INFO
    summary: str
    advice: str = ""


def _default_run(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, p.stdout, p.stderr
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return 127, "", str(exc)


def _float_opt(tok: str) -> float | None:
    t = tok.strip().rstrip("%")
    if not t or t.upper() in _NA_TOKENS:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _ascend_sku_note(chip_name: str) -> str:
    low = chip_name.lower().replace(" ", "")
    return next((note for pat, note in _ASCEND_SKU_NOTES if pat in low), "")


def parse_npu_smi(stdout: str) -> tuple[str, list[AccelDevice], int]:
    """Parse Ascend ``npu-smi info`` table (single-die 910B and dual-die 910C)."""
    if not stdout or not stdout.strip():
        return "", [], 0
    vm = _NPU_VER_RE.search(stdout)
    version = vm.group(1).strip() if vm else "unknown"
    section, cur, devices, proc_count = "DEVICES", None, [], 0
    for raw in stdout.splitlines():
        line = raw.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        inner = line[1:-1]
        low = inner.lower()
        if "no running processes found" in low or ("process id" in low and "process name" in low):
            section = "PROCESSES"
            continue
        cols = [c.strip() for c in inner.split("|")]
        if not cols or ("npu-smi" in low and "version:" in low):
            continue
        if (cols[0].startswith("NPU") and ("Health" in inner or "Name" in inner)) or (
            cols[0].startswith("Chip") and "Bus-Id" in inner
        ):
            continue
        if len(cols) >= 4 and cols[1].isdigit():
            proc_count += 1
            continue
        if section == "DEVICES" and len(cols) >= 3:
            c0, c1, c2 = cols[0], cols[1], cols[2]
            m_hdr, m_chip = _NPU_HDR_RE.match(c0), _NPU_CHIP_RE.match(c0)
            if m_hdr and not m_chip and not _PCI_BUS_RE.match(c1):
                cur = {"name": m_hdr.group(2).strip(), "health": c1.strip()}
            elif m_chip and cur is not None and _BUS_ID_RE.match(c1):
                toks = c2.split()
                pairs = [(int(a), int(b)) for a, b in _USAGE_PAIR_RE.findall(c2)]
                used, total = pairs[-1] if pairs else (0, 0)
                name = str(cur["name"])
                util = _float_opt(toks[0]) if toks else None
                devices.append(
                    AccelDevice(
                        "ascend", len(devices), name, str(cur["health"]), used, total,
                        util, c1.strip(), _ascend_sku_note(name),
                    )
                )
    return version, devices, proc_count


def parse_mx_smi(stdout: str) -> tuple[str, list[AccelDevice]]:
    """Parse MetaX ``mx-smi`` output (standard 2-row-per-GPU and compact 1-row tables)."""
    if not stdout or not stdout.strip():
        return "", []
    vm = re.search(r"mx-smi\s+(?:version:\s*)?([0-9][^\s|]*)", stdout, re.IGNORECASE)
    devices: list[AccelDevice] = []
    pending: dict[str, Any] | None = None
    note = "MXMACA stack (verify triton/vLLM-metax ABI match)"
    for raw in stdout.splitlines():
        line = raw.strip()
        m1 = _MX_1ROW_RE.match(line)
        if m1:
            nm = re.sub(r"\s+", " ", m1.group(2).strip())
            u, t, util = int(m1.group(3)), int(m1.group(4)), float(m1.group(5))
            devices.append(AccelDevice("metax", int(m1.group(1)), nm, "OK", u, t, util, "", note))
            pending = None
            continue
        m2 = _MX_2ROW_HDR_RE.match(line)
        if m2:
            pending = {
                "idx": int(m2.group(1)), "name": re.sub(r"\s+", " ", m2.group(2).strip()),
                "bus": m2.group(3), "util": _float_opt(m2.group(4)),
            }
            continue
        if pending is not None and line.startswith("|"):
            mm = _MX_MEM_RE.search(line)
            if mm:
                u, t = int(mm.group(1)), int(mm.group(2))
                devices.append(
                    AccelDevice(
                        "metax", pending["idx"], pending["name"], "OK", u, t,
                        pending["util"], pending["bus"], note,
                    )
                )
                pending = None
    return (vm.group(1) if vm else "unknown"), devices


def parse_rocm_smi(stdout: str) -> tuple[str, list[AccelDevice]]:
    """Parse ``rocm-smi --showproductname --showmeminfo vram --showuse`` output."""
    if not stdout or not stdout.strip():
        return "", []
    by_idx: dict[int, dict[str, Any]] = {}
    for line in stdout.splitlines():
        m = re.match(r"^\s*GPU\[(\d+)\]\s*:\s*(.+?)\s*:\s*(.+)$", line)
        if not m:
            continue
        idx, key, val = int(m.group(1)), m.group(2).strip().lower(), m.group(3).strip()
        rec = by_idx.setdefault(idx, {"name": "AMD ROCm GPU", "used": 0, "total": 0, "util": None})
        if "card series" in key or "device name" in key:
            rec["name"] = val
        elif "card model" in key and rec["name"] == "AMD ROCm GPU" and not val.lower().startswith("0x"):
            rec["name"] = val
        elif "vram total memory" in key and val.isdigit():
            rec["total"] = int(val) // (1024 * 1024)
        elif "vram total used memory" in key and val.isdigit():
            rec["used"] = int(val) // (1024 * 1024)
        elif "gpu use" in key:
            rec["util"] = _float_opt(val)
    devices = [
        AccelDevice(
            "rocm", i, str(r["name"]), "OK", int(r["used"]), int(r["total"]), r["util"], "", "ROCm HIP"
        )
        for i, r in sorted(by_idx.items())
    ]
    return ("rocm-smi" if devices else ""), devices


def _host_page_size() -> int:
    try:
        sz = int(os.sysconf("SC_PAGE_SIZE"))
        return sz if sz > 0 else 4096
    except (AttributeError, OSError, ValueError):
        return 4096


def parse_buddyinfo(text: str, page_size_bytes: int = 4096) -> dict[str, Any]:
    """Parse Linux ``/proc/buddyinfo`` and count free >=2 MiB contiguous blocks."""
    if page_size_bytes <= 0:
        raise ValueError(f"page_size_bytes must be > 0, got {page_size_bytes}")
    target_order = 0
    while (page_size_bytes << target_order) < (2 * 1024 * 1024):
        target_order += 1
    blocks_2m, total_mib, zones = 0, 0.0, 0
    for line in text.splitlines():
        if not line.strip().startswith("Node "):
            continue
        parts = line.split()
        if "zone" not in parts:
            continue
        counts = [int(t) for t in parts[parts.index("zone") + 2 :] if t.isdigit()]
        if not counts:
            continue
        zones += 1
        for order, cnt in enumerate(counts):
            if order >= target_order:
                blocks_2m += cnt * (1 << (order - target_order))
                total_mib += cnt * ((page_size_bytes << order) / (1024.0 * 1024.0))
    return {
        "zones": zones, "target_2m_order": target_order,
        "free_2m_blocks": blocks_2m, "free_2m_mib": round(total_mib, 1),
    }


def _detect_glibc(runner: CmdRunner) -> str:
    try:
        val = os.confstr("CS_GNU_LIBC_VERSION")
        if val:
            return val
    except (AttributeError, OSError, ValueError):
        pass
    lib, ver = platform.libc_ver()
    if lib and ver:
        return f"{lib} {ver}"
    rc, out, _ = runner(["ldd", "--version"], 2.0)
    if rc == 0 and out:
        return out.splitlines()[0].strip()
    return "non-glibc" if platform.system() != "Linux" else "unknown"


def _detect_shm_mib(path: str = "/dev/shm") -> tuple[float | None, float | None]:
    if not Path(path).exists():
        return None, None
    try:
        st = os.statvfs(path)
        mib = 1024.0 * 1024.0
        used = round(st.f_frsize * (st.f_blocks - st.f_bavail) / mib, 2)
        return used, round(st.f_frsize * st.f_blocks / mib, 2)
    except OSError:
        return None, None


def _detect_cgroup_cpu_quota() -> float | None:
    try:
        p_v2 = Path("/sys/fs/cgroup/cpu.max")
        if p_v2.is_file():
            toks = p_v2.read_text(encoding="utf-8", errors="ignore").split()
            if len(toks) >= 2 and toks[0].isdigit() and toks[1].isdigit() and int(toks[1]) > 0:
                return round(int(toks[0]) / float(toks[1]), 2)
        qp, pp = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if qp.is_file() and pp.is_file():
            q, per = int(qp.read_text().strip()), int(pp.read_text().strip())
            if q > 0 and per > 0:
                return round(q / float(per), 2)
    except (OSError, ValueError):
        pass
    return None


def evaluate_environment(
    *,
    npu_smi_out: str | None = None,
    mx_smi_out: str | None = None,
    rocm_smi_out: str | None = None,
    shm_used_mib: float | None = None,
    shm_total_mib: float | None = None,
    glibc_str: str | None = None,
    total_cpus: int | None = None,
    visible_cpus: int | None = None,
    cgroup_cpus: float | None = None,
    omp_threads: str | None = None,
    buddyinfo_text: str | None = None,
    page_size_bytes: int | None = None,
    runner: CmdRunner = _default_run,
) -> dict[str, Any]:
    """Collect (or parse injected) host/container/accelerator telemetry and emit findings."""
    raw_outs = {"npu": npu_smi_out, "mx": mx_smi_out, "rocm": rocm_smi_out}
    if all(v is None for v in raw_outs.values()):
        probes = (
            ("npu", ["npu-smi", "info"]), ("mx", ["mx-smi"]),
            ("rocm", ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showuse"]),
        )
        for kind, cmd in probes:
            rc, out, _ = runner(cmd, 5.0)
            if rc == 0 and out.strip():
                raw_outs[kind] = out
                break

    devices: list[AccelDevice] = []
    tool_ver, active_procs = "", 0
    if raw_outs["npu"]:
        tool_ver, devs, active_procs = parse_npu_smi(raw_outs["npu"])
        devices.extend(devs)
    if raw_outs["mx"]:
        mv, devs = parse_mx_smi(raw_outs["mx"])
        tool_ver = tool_ver or mv
        devices.extend(devs)
    if raw_outs["rocm"]:
        rv, devs = parse_rocm_smi(raw_outs["rocm"])
        tool_ver = tool_ver or rv
        devices.extend(devs)

    if shm_total_mib is None:
        shm_used_mib, shm_total_mib = _detect_shm_mib()
    glibc_str = _detect_glibc(runner) if glibc_str is None else glibc_str
    total_cpus = (os.cpu_count() or 1) if total_cpus is None else total_cpus
    if visible_cpus is None:
        try:
            visible_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else total_cpus
        except OSError:
            visible_cpus = total_cpus
    cgroup_cpus = _detect_cgroup_cpu_quota() if cgroup_cpus is None else cgroup_cpus
    omp_threads = os.environ.get("OMP_NUM_THREADS", "") if omp_threads is None else omp_threads

    live_buddy = buddyinfo_text is None
    if live_buddy and Path("/proc/buddyinfo").is_file():
        try:
            buddyinfo_text = Path("/proc/buddyinfo").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            buddyinfo_text = ""
    eff_ps = page_size_bytes if page_size_bytes is not None else (_host_page_size() if live_buddy else 4096)

    findings: list[EnvFinding] = []

    def add(chk: str, st: str, msg: str, adv: str = "") -> None:
        findings.append(EnvFinding(chk, st, msg, adv))

    if devices:
        names = sorted({d.name for d in devices})
        min_gib = min(d.mem_total_mib for d in devices) / 1024.0
        unhealthy = [d for d in devices if d.health.upper() not in ("OK", "HEALTHY")]
        notes = sorted({d.note for d in devices if d.note})
        if active_procs:
            notes.append(f"{active_procs} active device process(es) detected")
        if unhealthy:
            notes.append(f"unhealthy device(s): {[d.index for d in unhealthy]}")
        msg = f"{len(devices)}x {'/'.join(names)} ({min_gib:.2f} GiB raw/card, tool={tool_ver})"
        add("accelerator", "FAIL" if unhealthy else "OK", msg, "; ".join(notes))
    else:
        add("accelerator", "INFO", "No npu-smi / mx-smi / rocm-smi detected", "Use --demo offline.")

    if shm_total_mib is None:
        add("dev_shm", "INFO", "/dev/shm not mounted (non-Linux host)")
    elif shm_total_mib <= 64.5:
        add(
            "dev_shm", "FAIL",
            f"/dev/shm capped at {shm_total_mib:.1f} MiB (used {shm_used_mib or 0.0:.1f} MiB)",
            "Multi-card SharedMemory IPC will SIGBUS/ENOSPC. Remount with --shm-size=16g OR route "
            "vLLM MessageQueue via ZMQ TCP loopback and set dp_shared_memory=false "
            "(for Engram / vLLM-Ascend configs).",
        )
    elif shm_total_mib < 1024.0:
        add("dev_shm", "WARN", f"/dev/shm is small ({shm_total_mib:.1f} MiB)", "Recommend >=4 GiB /dev/shm.")
    else:
        add("dev_shm", "OK", f"/dev/shm {shm_used_mib or 0.0:.1f} / {shm_total_mib:.1f} MiB")

    gm = re.search(r"(\d+)\.(\d+)", glibc_str)
    gv = (int(gm.group(1)), int(gm.group(2))) if gm else None
    if gv is None:
        add("glibc", "INFO", f"libc: {glibc_str}")
    elif gv < (2, 34):
        add(
            "glibc", "WARN", f"GLIBC {gv[0]}.{gv[1]} ({glibc_str}) < 2.34",
            "manylinux_2_34+ wheels may fail to import; on GCC-9 wrap -std=c++20 -> -std=c++2a.",
        )
    else:
        add("glibc", "OK", f"GLIBC {gv[0]}.{gv[1]} ({glibc_str})")

    half = total_cpus // 2
    pin = f"DP=2 taskset masks: r0=0-{half - 1}, r1={half}-{total_cpus - 1}" if total_cpus >= 8 else ""
    if visible_cpus < total_cpus and visible_cpus <= 2 and total_cpus >= 8:
        add(
            "cpu_affinity", "WARN",
            f"Affinity/nproc sees only {visible_cpus} of {total_cpus} CPUs (OMP={omp_threads or 'unset'})",
            f"Use `nproc --all` / `_NPROCESSORS_ONLN` so scripts don't skip taskset. {pin}",
        )
    elif cgroup_cpus is not None and cgroup_cpus < total_cpus * 0.5:
        add(
            "cpu_affinity", "WARN", f"cgroup CPU quota={cgroup_cpus} vs host={total_cpus} vCPUs",
            f"Set OMP_NUM_THREADS=1 during serving. {pin}",
        )
    else:
        omp_bad = omp_threads.isdigit() and int(omp_threads) > 1 and len(devices) >= 4
        omp_w = f"OMP_NUM_THREADS={omp_threads} on {len(devices)} workers risks spin-wait; prefer 1. "
        note_c = omp_w if omp_bad else ""
        cg_s, omp_s = cgroup_cpus or "unbounded", omp_threads or "unset"
        msg_c = f"{visible_cpus}/{total_cpus} vCPUs (cg={cg_s}, OMP={omp_s})"
        add("cpu_affinity", "WARN" if omp_bad else "OK", msg_c, (note_c + pin).strip())

    buddy = parse_buddyinfo(buddyinfo_text, page_size_bytes=eff_ps) if buddyinfo_text else None
    if buddy and buddy["zones"] > 0:
        blks, mib, zns = buddy["free_2m_blocks"], buddy["free_2m_mib"], buddy["zones"]
        if blks < 64:
            add(
                "buddyinfo_2m", "WARN", f"Low >=2 MiB contiguous pages: {blks} blocks ({mib} MiB)",
                "Page fragmentation can stall RDMA/HCCL pinned buffers or hugepage allocs.",
            )
        else:
            add("buddyinfo_2m", "OK", f"{blks} free >=2 MiB blocks ({mib} MiB, {zns} zones)")
    else:
        add("buddyinfo_2m", "INFO", "/proc/buddyinfo unavailable (non-Linux host)")

    statuses = {f.status for f in findings}
    overall = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "OK")
    return {
        "command": "env", "overall": overall, "devices": [d.to_dict() for d in devices],
        "host": {
            "shm_used_mib": shm_used_mib, "shm_total_mib": shm_total_mib, "glibc": glibc_str,
            "total_cpus": total_cpus, "visible_cpus": visible_cpus, "cgroup_cpus": cgroup_cpus,
            "omp_num_threads": omp_threads or None, "buddyinfo": buddy,
        },
        "findings": [asdict(f) for f in findings],
    }


def load_demo_env_fixtures() -> tuple[str, str]:
    """Load sanitized 8x910B3 ``npu-smi`` and fragmented ``buddyinfo`` demo text."""
    return (
        (_DEMO_DIR / "npu_smi_910b3.txt").read_text(encoding="utf-8"),
        (_DEMO_DIR / "buddyinfo_frag.txt").read_text(encoding="utf-8"),
    )


def _render_env_report(report: dict[str, Any], *, color: bool) -> str:
    hdr = f"npu-truth env  —  overall: {badge(report['overall'], color=color)}"
    rows = [(f["check"], badge(f["status"], color=color), f["summary"]) for f in report["findings"]]
    tbl = render_table(["Check", "Status", "Finding"], rows, color=color)
    lines = [render_section(hdr, color=color), tbl]
    advisories = [f for f in report["findings"] if f.get("advice")]
    if advisories:
        lines.append(render_section("Actionable Guidance", color=color))
        lines.extend(f"  {badge(f['status'], color=color)} {f['check']}: {f['advice']}" for f in advisories)
    return "\n".join(lines)


def register_subparser(subparsers: Any) -> argparse.ArgumentParser:
    p = subparsers.add_parser("env", help="5-sec host, container & accelerator pre-flight diagnostics.")
    p.add_argument("--demo", action="store_true", help="Run against sanitized 8x910B3 container snapshot.")
    p.add_argument("--strict", action="store_true", help="Exit with code 1 on WARN as well as FAIL.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI color.")
    p.set_defaults(func=run_env)
    return p


def run_env(args: argparse.Namespace) -> int:
    if getattr(args, "demo", False):
        demo_smi, demo_buddy = load_demo_env_fixtures()
        report = evaluate_environment(
            npu_smi_out=demo_smi, shm_used_mib=0.0, shm_total_mib=64.0, glibc_str="glibc 2.31",
            total_cpus=192, visible_cpus=1, cgroup_cpus=None, omp_threads="1", buddyinfo_text=demo_buddy,
        )
        report["demo"] = True
    else:
        report = evaluate_environment()
    if getattr(args, "json", False):
        emit_json(report)
    else:
        print(_render_env_report(report, color=use_color(getattr(args, "no_color", False))))
    strict_warn = getattr(args, "strict", False) and report["overall"] == "WARN"
    return 1 if (report["overall"] == "FAIL" or strict_warn) else 0
