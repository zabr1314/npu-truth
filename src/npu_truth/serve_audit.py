"""Zero-dependency OpenAI SSE serving & benchmark integrity auditor (``npu-truth serve-audit``)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import ssl
import statistics
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from npu_truth._ui import badge, emit_json, render_section, render_table, use_color

_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+eE0-9.]+)")
_PREFIX_HIT_KEYS = (
    "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total",
    "sglang:cached_tokens_total", "prefix_cache_hits_total",
)
_PREFIX_QUERY_KEYS = (
    "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total",
    "sglang:prompt_tokens_total", "prefix_cache_queries_total",
)
_TOPICS = (
    "distributed consensus", "optical networking", "hydroelectric turbines",
    "compiler register allocation", "satellite orbital mechanics", "cryogenic exchangers",
    "coastal tide forecasting", "railroad interlocking", "seismic wave tomography",
    "battery thermal control", "warehouse routing", "geothermal drilling",
)
_VERBS = ("Summarize", "Analyze", "Compare", "Diagnose", "Review", "Outline", "Inspect", "Evaluate")
_ASPECTS = ("latency", "thermal", "routing", "buffering", "failover", "queueing", "telemetry", "scheduling")


@dataclass
class StreamSample:
    req_id: str
    endpoint: str
    ok: bool
    http_status: int = 0
    error: str = ""
    start_ts: float = 0.0
    first_token_ts: float = 0.0
    end_ts: float = 0.0
    chunk_ts: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    content: str = ""
    reasoning_content: str = ""
    finish_reason: str = ""
    ignore_eos_fallback: bool = False


def build_unique_prompts(
    count: int, *, salt: str = "npu_truth", max_tokens: int = 128
) -> list[dict[str, Any]]:
    """Build ``count`` prompts with per-clause unique tokens so zero 8-grams ever repeat."""
    items: list[dict[str, Any]] = []
    for i in range(count):
        h = hashlib.sha256(f"{salt}:{i}".encode("utf-8")).hexdigest()
        t1, t2, t3, t4 = h[0:6], h[6:12], h[12:18], h[18:24]
        prompt = (
            f"[{t1}] {_VERBS[i % len(_VERBS)]} {_TOPICS[i % len(_TOPICS)]} case-{t2} on "
            f"{_ASPECTS[(i * 3) % len(_ASPECTS)]} load-{i + 1}-{t3} ({120 + (i * 23) % 380}W, "
            f"rev-{t4}): give one failure mode and metric."
        )
        items.append({"id": f"req_{i:04d}", "prompt": prompt, "max_tokens": max_tokens})
    return items


def check_8gram_uniqueness(prompts: Sequence[str]) -> dict[str, Any]:
    """Verify that prompts share no duplicate texts or repeated 8-gram spans."""
    if len(prompts) <= 1:
        return {"ok": True, "prompt_count": len(prompts), "max_shared_8gram_ratio": 0.0}
    norm = [re.sub(r"\s+", " ", p.strip().lower()) for p in prompts]
    if len(set(norm)) < len(norm):
        return {"ok": False, "prompt_count": len(prompts), "max_shared_8gram_ratio": 1.0}
    shingles: list[set[tuple[str, ...]]] = []
    counts: dict[tuple[str, ...], int] = {}
    for text in prompts:
        words = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", text.lower())
        grams = {tuple(words[i : i + 8]) for i in range(max(0, len(words) - 7))}
        shingles.append(grams)
        for g in grams:
            counts[g] = counts.get(g, 0) + 1
    ratios = [(sum(1 for g in s if counts[g] > 1) / float(len(s))) if s else 0.0 for s in shingles]
    max_r = round(max(ratios) if ratios else 0.0, 4)
    return {"ok": max_r < 0.05, "prompt_count": len(prompts), "max_shared_8gram_ratio": max_r}


def _api_root(base_url: str) -> str:
    """Strip trailing ``/v1/chat/completions``, ``/chat/completions``, or ``/v1``."""
    u = base_url.rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if u.endswith(suffix):
            return u[: -len(suffix)]
    return u


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            m = _METRIC_RE.match(s)
            if m:
                try:
                    totals[m.group(1)] = totals.get(m.group(1), 0.0) + float(m.group(2))
                except ValueError:
                    pass
    return totals


def scrape_prefix_metrics(base_urls: Sequence[str], *, timeout: float = 5.0) -> dict[str, float]:
    hits = queries = scraped = 0.0
    for u in base_urls:
        try:
            with urllib.request.urlopen(_api_root(u) + "/metrics", timeout=timeout) as resp:
                parsed = parse_prometheus_metrics(resp.read().decode("utf-8", errors="replace"))
            scraped += 1.0
            hits += sum(parsed.get(k, 0.0) for k in _PREFIX_HIT_KEYS)
            queries += sum(parsed.get(k, 0.0) for k in _PREFIX_QUERY_KEYS)
        except OSError:
            continue
    return {"scraped_endpoints": scraped, "prefix_cache_hits": hits, "prefix_cache_queries": queries}


def discover_model_id(base_url: str, *, api_key: str = "", timeout: float = 10.0) -> str:
    url = _api_root(base_url) + "/v1/models"
    req = urllib.request.Request(url, method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        models = (json.loads(resp.read().decode("utf-8", errors="replace")).get("data")) or []
    if not models:
        raise ValueError(f"No models returned from {url}")
    return str(models[0]["id"])


async def _wait_dl(coro: Any, deadline: float) -> Any:
    rem = deadline - time.perf_counter()
    if rem <= 0:
        raise asyncio.TimeoutError("SSE stream timed out")
    return await asyncio.wait_for(coro, timeout=rem)


async def _iter_http_lines(reader: asyncio.StreamReader, *, chunked: bool, deadline: float):
    buf = bytearray()
    while True:
        line = await _wait_dl(reader.readline(), deadline)
        if not line:
            break
        if not chunked:
            yield line.rstrip(b"\r\n").decode("utf-8", errors="replace")
            continue
        sz_hex = line.strip().split(b";", 1)[0]
        if not sz_hex:
            continue
        sz = int(sz_hex, 16)
        if sz == 0:
            break
        data = await _wait_dl(reader.readexactly(sz), deadline)
        await _wait_dl(reader.readexactly(2), deadline)
        buf.extend(data)
        while (nl := buf.find(b"\n")) >= 0:
            yield bytes(buf[:nl]).rstrip(b"\r").decode("utf-8", errors="replace")
            del buf[: nl + 1]
    if buf:
        yield bytes(buf).rstrip(b"\r").decode("utf-8", errors="replace")


async def stream_chat_completion(
    base_url: str, model: str, prompt: str, *, req_id: str = "req_0", max_tokens: int = 128,
    temperature: float = 0.0, chat_template_kwargs: dict[str, Any] | None = None,
    ignore_eos: bool = False, api_key: str = "", timeout_s: float = 120.0,
) -> StreamSample:
    """Pure-stdlib async OpenAI SSE client with automatic HTTP-400 ``ignore_eos`` fallback."""
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    host, is_tls = parsed.hostname or "127.0.0.1", parsed.scheme == "https"
    port = parsed.port or (443 if is_tls else 80)
    host_hdr = f"[{host}]" if ":" in host else host
    bp = parsed.path.rstrip("/")
    if bp.endswith("/chat/completions"):
        sfx = ""
    else:
        sfx = "/chat/completions" if bp.endswith("/v1") else "/v1/chat/completions"
    path, auth_hdr = bp + sfx, (f"Authorization: Bearer {api_key}\r\n" if api_key else "")
    last_res = StreamSample(req_id=req_id, endpoint=base_url, ok=False)

    for idx, use_ignore_eos in enumerate((True, False) if ignore_eos else (False,)):
        payload: dict[str, Any] = {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature,
            "stream": True, "stream_options": {"include_usage": True},
        }
        if use_ignore_eos:
            payload["ignore_eos"] = True
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_bytes = (
            f"POST {path} HTTP/1.1\r\nHost: {host_hdr}:{port}\r\n{auth_hdr}"
            f"Content-Type: application/json\r\nAccept: text/event-stream\r\n"
            f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body

        res = StreamSample(req_id=req_id, endpoint=base_url, ok=False, ignore_eos_fallback=(idx > 0))
        writer = None
        try:
            res.start_ts = time.perf_counter()
            deadline = res.start_ts + timeout_s
            ssl_ctx = ssl.create_default_context() if is_tls else None
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port, ssl=ssl_ctx, limit=8 * 1024 * 1024),
                timeout=min(20.0, timeout_s),
            )
            writer.write(req_bytes)
            await _wait_dl(writer.drain(), deadline)
            st_toks = (await _wait_dl(reader.readline(), deadline)).decode("ascii", errors="replace").split()
            res.http_status = int(st_toks[1]) if len(st_toks) >= 2 and st_toks[1].isdigit() else 0

            headers: dict[str, str] = {}
            while True:
                hl = await _wait_dl(reader.readline(), deadline)
                if not hl or hl in (b"\r\n", b"\n"):
                    break
                dec = hl.decode("latin-1").strip()
                if ":" in dec:
                    k, v = dec.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            chunked = "chunked" in headers.get("transfer-encoding", "").lower()
            if res.http_status != 200:
                err_buf = [ln async for ln in _iter_http_lines(reader, chunked=chunked, deadline=deadline)]
                res.error = f"http_{res.http_status}: {' '.join(err_buf)[:240]}"
                res.end_ts = time.perf_counter()
                last_res = res
                if res.http_status == 400 and use_ignore_eos:
                    continue
                return res

            c_parts, r_parts = [], []
            async for ln in _iter_http_lines(reader, chunked=chunked, deadline=deadline):
                if not ln.startswith("data:"):
                    continue
                raw_d = ln[5:].strip()
                if raw_d == "[DONE]":
                    break
                try:
                    evt = json.loads(raw_d)
                except json.JSONDecodeError:
                    continue
                now, usage = time.perf_counter(), evt.get("usage")
                if isinstance(usage, dict):
                    res.prompt_tokens = int(usage.get("prompt_tokens") or res.prompt_tokens)
                    res.completion_tokens = int(usage.get("completion_tokens") or res.completion_tokens)
                choices = evt.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        res.finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    ct = delta.get("content") or ""
                    rt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if ct:
                        c_parts.append(ct)
                    if rt:
                        r_parts.append(rt)
                    if ct or rt:
                        res.first_token_ts = res.first_token_ts or now
                        res.chunk_ts.append(now)

            res.end_ts = time.perf_counter()
            res.first_token_ts = res.first_token_ts or res.end_ts
            res.content, res.reasoning_content = "".join(c_parts), "".join(r_parts)
            res.completion_tokens = res.completion_tokens or len(res.chunk_ts)
            res.ok = res.completion_tokens > 0
            if not res.ok:
                res.error = "zero_completion_tokens"
            return res
        except Exception as exc:
            res.end_ts, res.error = time.perf_counter(), f"{type(exc).__name__}: {exc}"
            return res
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
    return last_res


def _pct(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(idx)), min(len(s) - 1, int(math.floor(idx)) + 1)
    return s[lo] + (idx - lo) * (s[hi] - s[lo])


def _sweep_overlap(intervals: Sequence[tuple[float, float]]) -> tuple[int, float]:
    valid = sorted((a, b) for a, b in intervals if b > a)
    if not valid:
        return 0, 0.0
    cur = peak = 0
    for _, d in sorted([(a, 1) for a, _ in valid] + [(b, -1) for _, b in valid]):
        cur += d
        peak = max(peak, cur)
    span, total, (cs, ce) = 0.0, 0.0, valid[0]
    for a, b in valid:
        total += b - a
        if a <= ce:
            ce = max(ce, b)
        else:
            span, cs, ce = span + (ce - cs), a, b
    span += ce - cs
    return peak, (total / span if span > 1e-9 else 0.0)


def check_think_suppressed(sample: StreamSample) -> dict[str, Any]:
    r_txt, c_txt = (sample.reasoning_content or "").strip(), (sample.content or "").strip()
    low_c = c_txt.lower()
    has_tag = ("<think>" in low_c) or ("</think>" in low_c)
    return {
        "ok": sample.ok, "http_status": sample.http_status, "error": sample.error,
        "reasoning_chars": len(sample.reasoning_content or ""), "content_chars": len(sample.content or ""),
        "has_think_tag": has_tag, "finish_reason": sample.finish_reason,
        "think_suppressed": bool(sample.ok and not r_txt and c_txt and not has_tag),
    }


def summarize_batch(samples: Sequence[StreamSample]) -> dict[str, Any]:
    """Compute honest E2E vs Steady window throughput, TTFT/TPOT, and overlap concurrency."""
    ok, fail = [s for s in samples if s.ok], [s for s in samples if not s.ok]
    fb_cnt = sum(1 for s in samples if getattr(s, "ignore_eos_fallback", False))
    if not ok:
        return {
            "ok_requests": 0, "total_requests": len(samples), "wall_s": 0.0, "e2e_agg_tok_s": 0.0,
            "steady_window_s": 0.0, "steady_agg_tok_s": None, "max_active_overlap": 0,
            "effective_concurrency": 0.0, "ttft_ms_p50": 0.0, "ttft_ms_p95": 0.0,
            "tpot_ms_p50": 0.0, "ignore_eos_fallback_count": fb_cnt,
            "errors": [f"{s.req_id}: {s.error}" for s in fail[:5]],
        }
    wall_s = max(1e-6, max(s.end_ts for s in ok) - min(s.start_ts for s in ok))
    tot_comp = sum(s.completion_tokens for s in ok)
    win_s, win_e = max(s.first_token_ts for s in ok), min(s.end_ts for s in ok)
    win_dur, steady = win_e - win_s, None
    if win_dur > 0.05:
        st_toks = 0.0
        for s in ok:
            dec = s.chunk_ts[1:]
            if dec and s.completion_tokens > 1:
                in_w = sum(1 for ts in dec if win_s <= ts <= win_e)
                st_toks += (in_w / float(len(dec))) * (s.completion_tokens - 1)
            elif s.completion_tokens > 1:
                st_toks += (win_dur / max(1e-6, s.end_ts - s.first_token_ts)) * (s.completion_tokens - 1)
        steady = st_toks / win_dur
    peak_ov, eff_c = _sweep_overlap([(s.first_token_ts, s.end_ts) for s in ok])
    ttfts = [(s.first_token_ts - s.start_ts) * 1000.0 for s in ok]
    tpots = [
        ((s.end_ts - s.first_token_ts) * 1000.0) / (s.completion_tokens - 1)
        for s in ok if s.completion_tokens > 1 and s.end_ts > s.first_token_ts
    ]
    return {
        "ok_requests": len(ok), "total_requests": len(samples),
        "total_prompt_tokens": sum(s.prompt_tokens for s in ok), "total_completion_tokens": tot_comp,
        "wall_s": round(wall_s, 3), "e2e_agg_tok_s": round(tot_comp / wall_s, 2),
        "steady_window_s": round(max(0.0, win_dur), 3),
        "steady_agg_tok_s": round(steady, 2) if steady is not None else None,
        "max_active_overlap": peak_ov, "effective_concurrency": round(eff_c, 2),
        "ttft_ms_p50": round(_pct(ttfts, 50), 2), "ttft_ms_p95": round(_pct(ttfts, 95), 2),
        "tpot_ms_p50": round(statistics.median(tpots), 2) if tpots else 0.0,
        "ignore_eos_fallback_count": fb_cnt,
        "errors": [f"{s.req_id}: {s.error}" for s in fail[:5]],
    }


async def run_serve_audit_async(
    base_urls: Sequence[str], *, model: str | None = None, concurrency: int = 8, max_tokens: int = 128,
    salt: str = "npu_truth", skip_think_probe: bool = False, api_key: str = "", timeout_s: float = 120.0,
    stream_fn: Callable[..., Any] = stream_chat_completion,
    metrics_fn: Callable[[Sequence[str]], dict[str, float]] = scrape_prefix_metrics,
) -> dict[str, Any]:
    """Run serving audit: 8-gram check, Steady vs E2E, prefix_cache==0, no_think probe."""
    if concurrency < 1 or max_tokens < 1 or timeout_s <= 0:
        raise ValueError(f"Invalid params: c={concurrency}, max_tokens={max_tokens}, timeout={timeout_s}")
    resolved = model or await asyncio.to_thread(discover_model_id, base_urls[0], api_key=api_key)
    prompts = build_unique_prompts(concurrency, salt=salt, max_tokens=max_tokens)
    uniq = check_8gram_uniqueness([p["prompt"] for p in prompts])
    m_before = await asyncio.to_thread(metrics_fn, base_urls)
    samples = await asyncio.gather(*(
        asyncio.create_task(stream_fn(
            base_urls[i % len(base_urls)], resolved, p["prompt"], req_id=p["id"],
            max_tokens=max_tokens, temperature=0.0, ignore_eos=True, api_key=api_key, timeout_s=timeout_s,
        ))
        for i, p in enumerate(prompts)
    ))
    m_after = await asyncio.to_thread(metrics_fn, base_urls)

    batch = summarize_batch(samples)
    hits_d = round(max(0.0, m_after["prefix_cache_hits"] - m_before["prefix_cache_hits"]), 1)
    q_d = round(max(0.0, m_after["prefix_cache_queries"] - m_before["prefix_cache_queries"]), 1)
    prefix_audit = {
        "metrics_available": m_before["scraped_endpoints"] > 0 and m_after["scraped_endpoints"] > 0,
        "prefix_cache_hits_delta": hits_d, "prefix_cache_queries_delta": q_d, "zero_hit_clean": hits_d == 0.0,
    }
    think_probe: dict[str, Any] = {}
    if not skip_think_probe:
        probes = (
            ("default", None),
            ("enable_thinking_false", {"enable_thinking": False}),
            ("reasoning_effort_no_think", {"reasoning_effort": "no_think"}),
        )
        for v_name, kw in probes:
            sp = await stream_fn(
                base_urls[0], resolved, "What is 17 * 23? Reply with the number only.",
                req_id=f"think_{v_name}", max_tokens=128, temperature=0.0,
                chat_template_kwargs=kw, api_key=api_key, timeout_s=timeout_s,
            )
            think_probe[v_name] = check_think_suppressed(sp)

    findings: list[dict[str, str]] = []

    def add(chk: str, st: str, detail: str) -> None:
        findings.append({"check": chk, "status": st, "detail": detail})

    add(
        "corpus_8gram", "OK" if uniq["ok"] else "FAIL",
        f"n={uniq['prompt_count']}, max_shared_8gram={uniq['max_shared_8gram_ratio']}",
    )
    if prefix_audit["metrics_available"]:
        add(
            "prefix_cache_zero", "OK" if prefix_audit["zero_hit_clean"] else "FAIL",
            f"prefix_cache_hits_delta={hits_d} (queries={q_d})",
        )
    else:
        add("prefix_cache_zero", "INFO", "/metrics unavailable; prefix-cache counter not verified.")
    win_ok = batch["steady_window_s"] > 0.05 and batch["ok_requests"] == batch["total_requests"]
    st_w = "OK" if win_ok else ("FAIL" if batch["ok_requests"] == 0 else "WARN")
    fb_n = batch["ignore_eos_fallback_count"]
    fb_note = f"; ignore_eos fallback on {fb_n} req(s)" if fb_n else ""
    add(
        "steady_vs_e2e", st_w,
        f"steady={batch['steady_agg_tok_s']} tok/s (win={batch['steady_window_s']}s), "
        f"e2e={batch['e2e_agg_tok_s']} tok/s, overlap={batch['max_active_overlap']}/{concurrency}{fb_note}",
    )
    if think_probe:
        et_s = think_probe["enable_thinking_false"]["think_suppressed"]
        re_s = think_probe["reasoning_effort_no_think"]["think_suppressed"]
        if not et_s and re_s:
            add(
                "no_think_probe", "WARN",
                "enable_thinking=False was IGNORED (reasoning emitted); "
                "use chat_template_kwargs={'reasoning_effort': 'no_think'}.",
            )
        elif et_s or re_s:
            via = "enable_thinking=False" if et_s else "reasoning_effort=no_think"
            add("no_think_probe", "OK", f"Reasoning suppression verified via {via}.")
        else:
            add(
                "no_think_probe", "WARN",
                "Neither enable_thinking=False nor reasoning_effort='no_think' suppressed reasoning.",
            )

    statuses = {f["status"] for f in findings}
    overall = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "OK")
    return {
        "command": "serve-audit", "overall": overall, "model": resolved, "endpoints": list(base_urls),
        "concurrency": concurrency, "corpus_uniqueness": uniq, "batch": batch,
        "prefix_cache_audit": prefix_audit, "think_probe": think_probe, "findings": findings,
    }


def run_demo_serve_audit() -> dict[str, Any]:
    """Offline demo reproducing ignored enable_thinking=False vs working reasoning_effort='no_think'."""
    async def _mock(url, model, prompt, *, req_id="r", max_tokens=64, chat_template_kwargs=None, **_kw):
        t0 = 1000.0
        if req_id.startswith("think_"):
            if chat_template_kwargs == {"reasoning_effort": "no_think"}:
                return StreamSample(
                    req_id, url, True, 200, "", t0, t0 + 0.08, t0 + 0.14,
                    [t0 + 0.08, t0 + 0.14], 18, 2, "391", "", "stop",
                )
            return StreamSample(
                req_id, url, True, 200, "", t0, t0 + 0.09, t0 + 1.80, [t0 + 0.09, t0 + 1.80],
                18, 128, "", "We need to multiply 17 * 23 step by step...", "length",
            )
        idx = int(req_id.split("_")[-1])
        first, end = t0 + 0.60 + idx * 0.02, t0 + 3.00 + idx * 0.02
        step = (end - first) / max(1, max_tokens - 1)
        ts = [first + k * step for k in range(max_tokens)]
        return StreamSample(
            req_id, url, True, 200, "", t0, first, end, ts, 56, max_tokens, "Note " * 6, "", "length"
        )

    calls = [0]

    def _mock_metrics(_u: Sequence[str]) -> dict[str, float]:
        calls[0] += 1
        q = 0.0 if calls[0] == 1 else 448.0
        return {"scraped_endpoints": 1.0, "prefix_cache_hits": 0.0, "prefix_cache_queries": q}

    rep = asyncio.run(run_serve_audit_async(
        ["http://demo-local:30020"], model="demo/Hy4.1-flash-w4a8", concurrency=8, max_tokens=64,
        stream_fn=_mock, metrics_fn=_mock_metrics,
    ))
    rep["demo"] = True
    return rep


def _render_serve_report(report: dict[str, Any], *, color: bool) -> str:
    b = report["batch"]
    hdr = f"npu-truth serve-audit  —  {report['model']}  {badge(report['overall'], color=color)}"
    rows = [(f["check"], badge(f["status"], color=color), f["detail"]) for f in report["findings"]]
    tbl = render_table(["Audit Gate", "Status", "Measurement"], rows, color=color)
    lat = (
        f"\n  Latency: TTFT p50={b['ttft_ms_p50']} ms (p95={b['ttft_ms_p95']} ms) | "
        f"TPOT p50={b['tpot_ms_p50']} ms | wall={b['wall_s']} s"
    )
    return "\n".join([render_section(hdr, color=color), tbl, lat])


def register_subparser(subparsers: Any) -> argparse.ArgumentParser:
    p = subparsers.add_parser("serve-audit", help="SSE audit: Steady/E2E, prefix_cache==0, 8-gram, no_think.")
    p.add_argument("--url", default="", help="Comma-separated OpenAI base URL(s), e.g. http://127.0.0.1:8000")
    p.add_argument("--model", default="", help="Model ID (auto-discovered via /v1/models if omitted).")
    p.add_argument("--concurrency", "-c", type=int, default=8, help="Concurrent unique reqs (default: 8).")
    p.add_argument("--max-tokens", type=int, default=128, help="Output tokens per request (default: 128).")
    p.add_argument("--salt", default="npu_truth", help="Prompt uniqueness salt.")
    p.add_argument("--skip-think-probe", action="store_true", help="Skip reasoning suppression probe.")
    p.add_argument("--api-key-env", default="", help="Env var name holding Bearer API key.")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    p.add_argument("--demo", action="store_true", help="Offline demo reproducing the Hy4.1 no_think audit.")
    p.add_argument("--strict", action="store_true", help="Exit with code 1 on WARN as well as FAIL.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI color.")
    p.set_defaults(func=run_serve_audit)
    return p


def run_serve_audit(args: argparse.Namespace) -> int:
    if getattr(args, "demo", False):
        report = run_demo_serve_audit()
    else:
        urls = [u.strip().rstrip("/") for u in (args.url or "").split(",") if u.strip()]
        if not urls:
            raise ValueError("--url is required unless --demo is passed.")
        api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
        report = asyncio.run(run_serve_audit_async(
            urls, model=args.model or None, concurrency=args.concurrency, max_tokens=args.max_tokens,
            salt=args.salt, skip_think_probe=args.skip_think_probe, api_key=api_key, timeout_s=args.timeout,
        ))
    if getattr(args, "json", False):
        emit_json(report)
    else:
        print(_render_serve_report(report, color=use_color(getattr(args, "no_color", False))))
    strict_warn = getattr(args, "strict", False) and report["overall"] == "WARN"
    return 1 if (report["overall"] == "FAIL" or strict_warn) else 0
