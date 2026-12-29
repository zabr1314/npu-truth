"""Analytical TP/DP/EP memory & topology planner (``npu-truth plan``)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from npu_truth._ui import badge, emit_json, render_section, render_table, use_color

_GIB = float(1024**3)


@dataclass(frozen=True)
class ChipSpec:
    key: str
    display_name: str
    raw_hbm_gib: float
    usable_hbm_gib: float
    hbm_bw_tb_s: float
    interconnect_gb_s: float
    cores_note: str


CHIP_SPECS: dict[str, ChipSpec] = {
    "910b2": ChipSpec("910b2", "Ascend 910B2", 64.0, 60.96, 1.6, 392.0, "24 AIC / 48 AIV"),
    "910b3": ChipSpec("910b3", "Ascend 910B3", 64.0, 60.96, 1.6, 392.0, "20 AIC / 40 AIV (-16.7% vs 910B2)"),
    "910c": ChipSpec("910c", "Ascend 910C (per die)", 64.0, 60.96, 1.6, 392.0, "20 AIC / 40 AIV per die"),
    "c550": ChipSpec("c550", "MetaX C550", 64.0, 63.59, 1.6, 400.0, "104 SM Wave64 HBM2e"),
    "mi308x": ChipSpec("mi308x", "AMD Instinct MI308X", 192.0, 191.69, 4.0, 896.0, "80 CU gfx942 HBM3"),
    "mi325x": ChipSpec("mi325x", "AMD Instinct MI325X", 256.0, 248.0, 6.0, 896.0, "304 CU gfx942 HBM3E"),
    "w7900d": ChipSpec("w7900d", "AMD Radeon PRO W7900D", 48.0, 45.5, 0.864, 64.0, "96 CU GDDR6 PCIe4"),
}
_CHIP_ALIASES = {
    "ascend910b2": "910b2", "ascend910b3": "910b3", "ascend910c": "910c",
    "metaxc550": "c550", "amdmi308x": "mi308x", "amdmi325x": "mi325x", "w7900": "w7900d",
}


def resolve_chip(name: str) -> ChipSpec:
    key = name.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    key = _CHIP_ALIASES.get(key, key)
    if key not in CHIP_SPECS:
        raise ValueError(f"Unknown chip {name!r}; supported: {', '.join(sorted(CHIP_SPECS))}")
    return CHIP_SPECS[key]


def _infer_weight_bytes(cfg: dict[str, Any], override: str | None) -> tuple[str, float]:
    raw = (override or cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16").lower()
    quant = cfg.get("quantization_config") or {}
    if isinstance(quant, dict) and not override:
        qm = str(quant.get("quant_method") or quant.get("quant_type") or "").lower()
        bits = quant.get("bits")
        if isinstance(bits, int) and not isinstance(bits, bool) and bits in (4, 8):
            return (qm or f"int{bits}", 0.56 if bits == 4 else 1.05)
        if any(k in qm for k in ("w4a8", "w4a16", "int4", "fp4", "awq", "gptq")):
            return (qm or "w4a8", 0.56)
        if any(k in qm for k in ("fp8", "w8a8", "int8")):
            return (qm or "fp8", 1.05)
    if any(k in raw for k in ("w4", "int4", "fp4")):
        return (raw, 0.56)
    if any(k in raw for k in ("fp8", "w8", "int8")):
        return (raw, 1.05)
    if any(k in raw for k in ("fp32", "float32")):
        return ("float32", 4.0)
    return (raw, 2.0)


def _pos_int(cfg: dict[str, Any], keys: tuple[str, ...], default: int | None = None) -> int:
    for k in keys:
        if cfg.get(k) is not None:
            v = int(cfg[k])
            if v <= 0:
                raise ValueError(f"{k} must be > 0, got {v}")
            return v
    if default is not None:
        return default
    raise ValueError(f"Missing required HF config key (tried {keys})")


def _nonneg_int(cfg: dict[str, Any], keys: tuple[str, ...], default: int = 0) -> int:
    return next((max(0, int(cfg[k])) for k in keys if cfg.get(k) is not None), default)


def parse_hf_model_config(
    config_or_path: dict[str, Any] | str | Path,
    *,
    dtype_override: str | None = None,
    kv_bytes_per_elem: float = 2.0,
    weight_gib_override: float | None = None,
) -> dict[str, Any]:
    """Parse any HuggingFace ``config.json`` into analytical weights and KV budgets."""
    if isinstance(config_or_path, (str, Path)):
        p = Path(config_or_path)
        p = (p / "config.json") if p.is_dir() else p
        if not p.is_file():
            raise FileNotFoundError(f"HF config not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(config_or_path, dict):
        raw = config_or_path
    else:
        raise TypeError("config_or_path must be dict, str, or Path")
    if not isinstance(raw, dict):
        raise ValueError("HF config.json must decode to a JSON object")

    m = {**raw, **(raw.get("text_config") if isinstance(raw.get("text_config"), dict) else {})}
    layers = _pos_int(m, ("num_hidden_layers", "n_layer", "num_layers"))
    hidden = _pos_int(m, ("hidden_size", "n_embd", "d_model"))
    heads = _pos_int(m, ("num_attention_heads", "n_head", "num_heads"))
    kv_heads = _pos_int(m, ("num_key_value_heads", "num_kv_heads", "n_head_kv"), default=heads)
    head_dim = _pos_int(m, ("head_dim",), default=max(1, hidden // heads))
    vocab = _pos_int(m, ("vocab_size",), default=128000)
    inter = _pos_int(m, ("intermediate_size", "n_inner", "ffn_hidden_size"), default=hidden * 4)
    max_pos = _pos_int(m, ("max_position_embeddings", "n_positions", "seq_length"), default=32768)

    routed = _nonneg_int(m, ("num_experts", "num_local_experts", "num_routed_experts", "n_routed_experts"))
    first_d = _nonneg_int(m, ("first_k_dense_replace",))
    step = _pos_int(m, ("decoder_sparse_step", "moe_layer_freq"), default=1)
    moe_layers = sum(1 for i in range(layers) if i >= first_d and (i % step == 0)) if routed > 1 else 0
    is_moe = routed > 1 and moe_layers > 0
    moe_inter = _pos_int(m, ("moe_intermediate_size",), default=inter) if is_moe else 0
    shared = _nonneg_int(m, ("n_shared_experts", "num_shared_experts"))
    if is_moe and shared == 0 and m.get("shared_expert_intermediate_size"):
        shared = 1
    shared_inter = _nonneg_int(m, ("shared_expert_intermediate_size",)) or (moe_inter if shared else 0)

    kv_lora, qk_rope = _nonneg_int(m, ("kv_lora_rank",)), _nonneg_int(m, ("qk_rope_head_dim",))
    is_mla = kv_lora > 0
    if is_mla and qk_rope == 0:
        qk_rope = min(64, head_dim)

    w_dtype, w_bpp = _infer_weight_bytes(m, dtype_override)
    emb_p = vocab * hidden * (1 if bool(m.get("tie_word_embeddings", False)) else 2)
    if is_mla:
        q_lora = _nonneg_int(m, ("q_lora_rank",))
        qk_nope = _pos_int(m, ("qk_nope_head_dim",), default=max(64, head_dim - qk_rope))
        v_dim = _pos_int(m, ("v_head_dim",), default=qk_nope)
        q_dim = heads * (qk_nope + qk_rope)
        q_p = (hidden * q_lora + q_lora * q_dim) if q_lora else (hidden * q_dim)
        kv_p = hidden * (kv_lora + qk_rope) + kv_lora * heads * (qk_nope + v_dim)
        attn_p = q_p + kv_p + heads * v_dim * hidden
    else:
        attn_p = hidden * (heads + 2 * kv_heads + heads) * head_dim

    exp_in = _pos_int(m, ("moe_latent_size", "latent_size"), default=hidden) if is_moe else hidden
    dense_p = (layers - moe_layers) * 3 * hidden * inter
    shared_p = moe_layers * (3 * hidden * shared_inter * shared + hidden * routed)
    non_exp_p = emb_p + layers * attn_p + dense_p + shared_p + (2 * layers + 1) * hidden
    exp_p = moe_layers * routed * 3 * exp_in * moe_inter
    engram_b = int(m.get("engram_table_bytes") or 0)
    non_exp_b, exp_b = int(math.ceil(non_exp_p * w_bpp)), int(math.ceil(exp_p * w_bpp))

    ckpt_b = int(m.get("checkpoint_weight_bytes") or 0)
    target_b = int(weight_gib_override * _GIB) if weight_gib_override else ckpt_b
    if target_b > 0 and (non_exp_b + exp_b + engram_b) > 0:
        scale = max(0.0, target_b - engram_b) / float(max(1, non_exp_b + exp_b))
        non_exp_b, exp_b = int(non_exp_b * scale), int(exp_b * scale)

    kv_ov = m.get("kv_bytes_per_token")
    if isinstance(kv_ov, (int, float)) and kv_ov > 0:
        kv_bpt = int(kv_ov)
    else:
        ltypes = m.get("layer_types")
        if isinstance(ltypes, list) and len(ltypes) == layers:
            kv_layers = sum(
                1 for lt in ltypes if "attention" in str(lt).lower() and "linear" not in str(lt).lower()
            )
        else:
            iv = _nonneg_int(m, ("full_attention_interval",))
            kv_layers = (layers // iv) if iv > 1 else layers
        per_l = (kv_lora + qk_rope) if is_mla else (2 * kv_heads * head_dim)
        kv_bpt = int(math.ceil(kv_layers * per_l * kv_bytes_per_elem))

    return {
        "model_type": str(m.get("model_type") or "generic_lm"),
        "num_layers": layers, "hidden_size": hidden, "num_heads": heads, "num_kv_heads": kv_heads,
        "is_moe": is_moe, "num_routed_experts": routed, "is_mla": is_mla, "max_position_embeddings": max_pos,
        "weight_dtype": w_dtype, "weight_bytes_per_param": w_bpp,
        "total_params_b": round((non_exp_p + exp_p) / 1e9, 2),
        "non_expert_gib": round(non_exp_b / _GIB, 2), "expert_gib": round(exp_b / _GIB, 2),
        "engram_gib": round(engram_b / _GIB, 2),
        "total_weight_gib": round((non_exp_b + exp_b + engram_b) / _GIB, 2),
        "kv_bytes_per_token": kv_bpt,
    }


def plan_deployment(
    config_or_path: dict[str, Any] | str | Path,
    *,
    chip: str = "910b3",
    cards: int = 8,
    target_ctx: int = 32768,
    gpu_mem_util: float = 0.90,
    dtype_override: str | None = None,
    weight_gib_override: float | None = None,
    shm_mib: float | None = None,
) -> dict[str, Any]:
    """Compute TP x DP x EP ledger, intercept OOMs & /dev/shm traps, and compare DP2xTP4 vs TP8."""
    if cards < 1 or target_ctx < 1 or not (0.3 <= gpu_mem_util <= 0.98):
        raise ValueError(f"Invalid cards={cards}, target_ctx={target_ctx}, or gpu_mem_util={gpu_mem_util}")
    spec = resolve_chip(chip)
    model = parse_hf_model_config(
        config_or_path, dtype_override=dtype_override, weight_gib_override=weight_gib_override
    )
    budget = spec.usable_hbm_gib * gpu_mem_util
    cluster_usable = budget * cards

    candidates: list[dict[str, Any]] = []
    for tp in [d for d in range(1, cards + 1) if cards % d == 0]:
        if model["num_heads"] % tp != 0:
            continue
        if not model["is_mla"] and model["num_kv_heads"] >= tp and (model["num_kv_heads"] % tp != 0):
            continue
        dp = cards // tp
        ep = tp if (model["is_moe"] and model["num_routed_experts"] % tp == 0) else 1
        w_card = model["total_weight_gib"] / float(tp)
        act_card = round(2.5 + (1.2 if target_ctx >= 65536 else 0.5), 2)
        kv_avail = round(budget - w_card - act_card, 2)
        feasible = kv_avail > 0.5
        kv_shard = 1 if model["is_mla"] else min(tp, model["num_kv_heads"])
        bpt_card = max(1.0, model["kv_bytes_per_token"] / float(kv_shard))
        max_kv_rep = int((max(0.0, kv_avail) * _GIB) / bpt_card)
        fits_ctx = feasible and max_kv_rep >= target_ctx
        dp_bonus = 18.0 if (dp > 1 and kv_avail >= 8.0) else 0.0
        base_s = 100.0 + min(30.0, kv_avail) + dp_bonus - 2.5 * math.log2(max(1, tp))
        candidates.append({
            "layout": f"DP={dp} x TP={tp}" + (f" (EP={ep})" if model["is_moe"] else ""),
            "dp": dp, "tp": tp, "ep": ep, "weights_gib_per_card": round(w_card, 2),
            "act_graph_gib_per_card": act_card, "kv_avail_gib_per_card": kv_avail,
            "max_kv_tokens_per_replica": max_kv_rep, "total_cluster_kv_tokens": max_kv_rep * dp,
            "feasible": feasible, "fits_target_ctx": fits_ctx, "score": round(base_s if fits_ctx else 0.0, 2),
        })

    candidates.sort(key=lambda c: (c["fits_target_ctx"], c["feasible"], c["score"]), reverse=True)
    feasible_list = [c for c in candidates if c["fits_target_ctx"]]
    advisories: list[dict[str, str]] = []

    def add(status: str, topic: str, message: str) -> None:
        advisories.append({"status": status, "topic": topic, "message": message})

    if not feasible_list:
        weight_ok = [c for c in candidates if c["feasible"]]
        if weight_ok:
            best = max(weight_ok, key=lambda c: c["max_kv_tokens_per_replica"])
            add(
                "FAIL", "kv_ctx_oom",
                f"Weights fit ({model['total_weight_gib']} GiB), but target --ctx {target_ctx:,} exceeds "
                f"analytical KV capacity ({best['max_kv_tokens_per_replica']:,} tokens on {best['layout']}). "
                f"Lower --ctx, use TP={cards}, or offload KV/Engram.",
            )
        else:
            deficit = round(max(0.0, model["total_weight_gib"] - cluster_usable), 1)
            min_cards = int(math.ceil(model["total_weight_gib"] / max(1.0, budget - 3.0)))
            w4_est = model["total_weight_gib"] * (0.56 / model["weight_bytes_per_param"])
            qtip = (
                f" OR quantize to W4A8/INT4 (~{w4_est:.0f} GiB)."
                if model["weight_bytes_per_param"] > 0.7
                else "."
            )
            w_gb, w_dt = model["total_weight_gib"], model["weight_dtype"]
            add(
                "FAIL", "oom_intercepted",
                f"OOM intercepted BEFORE launch: {w_gb} GiB weights ({w_dt}) "
                f"exceed {cards}x {spec.display_name} usable budget ({cluster_usable:.1f} GiB; short "
                f"~{deficit:.1f} GiB). Need >= {min_cards} cards at {w_dt}{qtip}",
            )
    else:
        by_dt = {(c["dp"], c["tp"]): c for c in feasible_list}
        if (2, 4) in by_dt and (1, 8) in by_dt:
            c24, c18 = by_dt[(2, 4)], by_dt[(1, 8)]
            add(
                "INFO", "dp2tp4_vs_tp8",
                f"Both DP=2xTP=4 ({c24['kv_avail_gib_per_card']} GiB KV/card, "
                f"{c24['max_kv_tokens_per_replica']:,} analytical tok/rep) and TP=8 "
                f"({c18['kv_avail_gib_per_card']} GiB KV/card, {c18['max_kv_tokens_per_replica']:,} tok/rep) "
                "fit. DP=2xTP=4 halves the AllReduce domain for higher C>=16 throughput (pin disjoint CPUs & "
                "separate HCCL/NCCL ports; gain varies by interconnect/model); TP=8 minimizes C=1 latency or "
                "maximizes single-request context.",
            )
        low_kv = any(c["dp"] >= 2 and c["kv_avail_gib_per_card"] < 15.0 for c in feasible_list)
        if model["engram_gib"] > 0 and low_kv:
            eng = model["engram_gib"]
            add(
                "INFO", "engram_tradeoff",
                f"HBM Engram ({eng} GiB cluster total; ~{eng / 4.0:.1f} GiB/card @ TP=4) gives max decode "
                "speed with 0 /dev/shm; CPU Engram offload frees extra KV for 1M context on TP=4.",
            )
    if shm_mib is not None and shm_mib <= 64.5 and cards > 1:
        add(
            "WARN", "dev_shm_64m",
            f"/dev/shm={shm_mib:.1f} MiB on {cards}-card serving: disable dp_shared_memory "
            "(for Engram / vLLM-Ascend configs) & route vLLM MessageQueue over ZMQ TCP loopback "
            "(or remount --shm-size=16g).",
        )

    return {
        "command": "plan", "overall": "OK" if feasible_list else "FAIL", "chip": asdict(spec),
        "cards": cards, "target_ctx": target_ctx, "gpu_mem_util": gpu_mem_util,
        "budget_gib_per_card": round(budget, 2), "model": model,
        "recommended": feasible_list[0] if feasible_list else None,
        "candidates": candidates, "advisories": advisories,
        "kv_estimate_note": (
            "Analytical upper-bound KV estimate; real serving reserves ~6.7-7.4 GiB for graph capture "
            "and indexer buffers (e.g., ~370K-404K tok/rep on 8x910B3 DP=2xTP=4)."
        ),
    }


def _render_plan_report(report: dict[str, Any], *, color: bool) -> str:
    m, ch = report["model"], report["chip"]
    hdr = (
        f"npu-truth plan  —  {m['model_type']} ({m['total_params_b']}B, {m['weight_dtype']}, "
        f"{m['total_weight_gib']} GiB) on {report['cards']}x {ch['display_name']}  "
        f"{badge(report['overall'], color=color)}"
    )
    rows = [
        (
            c["layout"], badge("OK" if c["fits_target_ctx"] else "FAIL", color=color),
            f"{c['weights_gib_per_card']:.1f}", f"{c['act_graph_gib_per_card']:.1f}",
            f"{c['kv_avail_gib_per_card']:.1f}", f"{c['max_kv_tokens_per_replica']:,}",
        )
        for c in report["candidates"]
    ]
    b_line = (
        f"  Per-card budget: {report['budget_gib_per_card']} GiB usable "
        f"({ch['usable_hbm_gib']} GiB x {report['gpu_mem_util']:.2f}; raw {ch['raw_hbm_gib']} GiB, "
        f"{ch['cores_note']})"
    )
    lines = [
        render_section(hdr, color=color),
        b_line,
        render_table(
            ["Layout", "Fit", "Weights(GiB)", "Act+Graph", "KV Avail", "Max KV/Rep*"],
            rows, right_align=(2, 3, 4, 5), color=color,
        ),
        f"  * {report['kv_estimate_note']}",
    ]
    if report["advisories"]:
        lines.append(render_section("Deployment Advisories", color=color))
        lines.extend(f"  {badge(a['status'], color=color)} {a['message']}" for a in report["advisories"])
    return "\n".join(lines)


def register_subparser(subparsers: Any) -> argparse.ArgumentParser:
    p = subparsers.add_parser("plan", help="Calculate TP x DP x EP HBM memory ledger & intercept OOMs.")
    p.add_argument("--config", default="", help="Path to HuggingFace config.json (or model dir).")
    p.add_argument("--chip", default="910b3", help=f"Accelerator SKU ({', '.join(sorted(CHIP_SPECS))}).")
    p.add_argument("--cards", type=int, default=8, help="Number of cards/dies (default: 8).")
    p.add_argument("--ctx", type=int, default=32768, help="Target sequence length/rep (default: 32768).")
    p.add_argument("--gpu-mem-util", type=float, default=0.90, help="Memory utilization (default: 0.90).")
    p.add_argument("--dtype", default="", help="Weight dtype override (bf16, fp8, w8a8, w4a8, int4).")
    p.add_argument("--weight-gib", type=float, default=0.0, help="Optional exact checkpoint size in GiB.")
    p.add_argument("--shm-mib", type=float, default=-1.0, help="Optional /dev/shm size in MiB for IPC check.")
    p.add_argument("--demo", choices=("hy41", "dsv41_oom"), nargs="?", const="hy41", help="Built-in demo.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI color.")
    p.set_defaults(func=run_plan)
    return p


def run_plan(args: argparse.Namespace) -> int:
    demo = getattr(args, "demo", None)
    if demo:
        fn = "hy41_flash_w4a8.json" if demo == "hy41" else "deepseek_v41_fp8.json"
        cfg: str | Path = Path(__file__).resolve().parent / "demo_data" / "configs" / fn
    elif args.config:
        cfg = args.config
    else:
        raise ValueError("--config <hf_config.json> is required unless --demo is passed.")
    report = plan_deployment(
        cfg, chip=args.chip, cards=args.cards, target_ctx=args.ctx, gpu_mem_util=args.gpu_mem_util,
        dtype_override=args.dtype or None,
        weight_gib_override=args.weight_gib if args.weight_gib > 0 else None,
        shm_mib=args.shm_mib if args.shm_mib >= 0 else None,
    )
    if demo:
        report["demo"] = demo
    if getattr(args, "json", False):
        emit_json(report)
    else:
        print(_render_plan_report(report, color=use_color(getattr(args, "no_color", False))))
    return 0 if report["overall"] == "OK" else 1
