"""Unit tests for ``npu_truth.serve_audit`` using an in-process HTTP/1.1 SSE server."""

from __future__ import annotations

import asyncio
import http.server
import json
import socket
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from npu_truth.cli import main
from npu_truth.serve_audit import (
    StreamSample,
    build_unique_prompts,
    check_8gram_uniqueness,
    check_think_suppressed,
    parse_prometheus_metrics,
    run_demo_serve_audit,
    run_serve_audit_async,
    summarize_batch,
)


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    prefix_hits = 0.0
    prefix_queries = 0.0
    reject_ignore_eos = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "mock/Hy4.1-flash"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/metrics":
            txt = (
                f'vllm:prefix_cache_hits_total{{engine="0"}} {self.__class__.prefix_hits}\n'
                f'vllm:prefix_cache_queries_total{{engine="0"}} {self.__class__.prefix_queries}\n'
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(txt)))
            self.end_headers()
            self.wfile.write(txt)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.__class__.reject_ignore_eos and "ignore_eos" in req:
            msg = b'{"error": "unknown field ignore_eos"}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return

        ctk = req.get("chat_template_kwargs") or {}
        self.__class__.prefix_queries += 32.0

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def _send_chunk(obj) -> None:
            txt = f"data: {json.dumps(obj)}\n\n" if isinstance(obj, dict) else f"data: {obj}\n\n"
            raw = txt.encode("utf-8")
            self.wfile.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
            self.wfile.flush()

        if ctk.get("reasoning_effort") == "no_think":
            _send_chunk({"choices": [{"delta": {"content": "391"}, "finish_reason": "stop"}]})
            _send_chunk({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 1}})
        elif "What is 17 * 23" in req["messages"][0]["content"]:
            rc = "We need to multiply 17 and 23..."
            _send_chunk({"choices": [{"delta": {"reasoning_content": rc}, "finish_reason": None}]})
            _send_chunk({"choices": [{"delta": {"content": "391"}, "finish_reason": "stop"}]})
            _send_chunk({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 24}})
        else:
            for k in range(6):
                time.sleep(0.015)
                fr = "length" if k == 5 else None
                _send_chunk({"choices": [{"delta": {"content": f"tok{k} "}, "finish_reason": fr}]})
            _send_chunk({"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 6}})
        _send_chunk("[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class TestServeAudit(unittest.TestCase):
    def test_8gram_uniqueness_salted_short_duplicates_and_cjk(self) -> None:
        prompts = [p["prompt"] for p in build_unique_prompts(16, salt="unit_test")]
        ok_res = check_8gram_uniqueness(prompts)
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["max_shared_8gram_ratio"], 0.0)

        self.assertFalse(check_8gram_uniqueness(["hi", "hi"])["ok"])
        cjk_dup = ["请总结这份国产算力推理性能报告", "请总结这份国产算力推理性能报告"]
        self.assertFalse(check_8gram_uniqueness(cjk_dup)["ok"])

    def test_full_body_think_tag_and_nonneg_steady_window(self) -> None:
        sp = StreamSample("t", "u", True, 200, "", 0.0, 0.1, 0.5, [], 10, 50, "x" * 260 + "</think> 391")
        chk = check_think_suppressed(sp)
        self.assertTrue(chk["has_think_tag"])
        self.assertFalse(chk["think_suppressed"])

        parsed = parse_prometheus_metrics(
            '# HELP vllm:prefix_cache_hits_total hits\n'
            'vllm:prefix_cache_hits_total{engine="0"} 128.0\n'
            'vllm:prefix_cache_queries_total{engine="0"} 1024.0\n'
        )
        self.assertEqual(parsed["vllm:prefix_cache_hits_total"], 128.0)

        # Disjoint intervals must clamp steady_window_s to 0.0 (never negative)
        a = StreamSample("a", "u", True, 200, "", 0.0, 0.1, 0.5, [], 10, 10, "ok")
        b = StreamSample("b", "u", True, 200, "", 0.0, 1.0, 1.5, [], 10, 10, "ok")
        disjoint = summarize_batch([a, b])
        self.assertEqual(disjoint["steady_window_s"], 0.0)
        self.assertIsNone(disjoint["steady_agg_tok_s"])

        # Overlapping streams
        s1 = StreamSample("a", "u", True, 200, "", 0.0, 0.5, 3.0, [], 20, 101, "ok")
        s2 = StreamSample("b", "u", True, 200, "", 0.0, 1.0, 3.5, [], 20, 101, "ok")
        summary = summarize_batch([s1, s2])
        self.assertAlmostEqual(summary["steady_window_s"], 2.0, places=2)
        self.assertGreater(summary["steady_agg_tok_s"], summary["e2e_agg_tok_s"])
        self.assertEqual(summary["max_active_overlap"], 2)

    def test_live_loopback_v1_url_and_ignore_eos_400_fallback(self) -> None:
        _MockOpenAIHandler.prefix_hits = 0.0
        _MockOpenAIHandler.prefix_queries = 0.0
        _MockOpenAIHandler.reject_ignore_eos = True
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            rep = asyncio.run(
                run_serve_audit_async([f"http://127.0.0.1:{port}/v1"], concurrency=4, max_tokens=6)
            )
            self.assertEqual(rep["model"], "mock/Hy4.1-flash")
            self.assertTrue(rep["prefix_cache_audit"]["metrics_available"])
            self.assertTrue(rep["prefix_cache_audit"]["zero_hit_clean"])
            self.assertEqual(rep["batch"]["ignore_eos_fallback_count"], 4)
            self.assertFalse(rep["think_probe"]["enable_thinking_false"]["think_suppressed"])
            self.assertTrue(rep["think_probe"]["reasoning_effort_no_think"]["think_suppressed"])
            by_chk = {f["check"]: f for f in rep["findings"]}
            self.assertEqual(by_chk["no_think_probe"]["status"], "WARN")
            self.assertIn("ignore_eos fallback", by_chk["steady_vs_e2e"]["detail"])
        finally:
            _MockOpenAIHandler.reject_ignore_eos = False
            srv.shutdown()
            srv.server_close()

    def test_invalid_params_and_unreachable_url_exit_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            asyncio.run(run_serve_audit_async(["http://127.0.0.1:1"], model="m", concurrency=0))

        # Bind & close an ephemeral port to guarantee connection refused cleanly
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
        sock.close()
        err = StringIO()
        with redirect_stderr(err):
            rc = main(["serve-audit", "--url", f"http://127.0.0.1:{dead_port}", "--timeout", "1"])
        self.assertEqual(rc, 1)
        self.assertIn("error:", err.getvalue())

    def test_cli_serve_audit_demo_json_and_strict(self) -> None:
        rep = run_demo_serve_audit()
        self.assertEqual(rep["batch"]["ok_requests"], 8)
        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(["serve-audit", "--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertTrue(data["think_probe"]["reasoning_effort_no_think"]["think_suppressed"])
        self.assertFalse(data["think_probe"]["enable_thinking_false"]["think_suppressed"])

        buf2 = StringIO()
        with redirect_stdout(buf2):
            rc_strict = main(["serve-audit", "--demo", "--strict"])
        self.assertEqual(rc_strict, 1)


if __name__ == "__main__":
    unittest.main()
