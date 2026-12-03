#!/usr/bin/env python3
"""Cold-first OpenAI-compatible HTTP benchmark: sinter vs mlx_lm (or any OpenAI-compatible server).

Usage:
    python3 scripts/bench_vs_mlx.py \
        --sinter-url http://127.0.0.1:8089 \
        --mlx-url http://127.0.0.1:8088 \
        --out bench_results.json
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    {
        "name": "cold_prose",
        "label": "Cold Prose",
        "enable_thinking": False,
        "max_tokens": 120,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain clearly why ocean tides occur twice per day and how the Moon "
                    "and Sun combine during spring and neap tides."
                ),
            }
        ],
    },
    {
        "name": "think_math",
        "label": "Math Reasoning (<think>)",
        "enable_thinking": True,
        "max_tokens": 180,
        "messages": [
            {
                "role": "user",
                "content": (
                    "A train leaves City A at 60 mph. 45 minutes later, a faster train leaves "
                    "City A on a parallel track at 85 mph. How long after the second train "
                    "leaves will it catch the first, and how far from City A?"
                ),
            }
        ],
    },
    {
        "name": "code_edit",
        "label": "Code Edit",
        "enable_thinking": False,
        "max_tokens": 180,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Update this Python function to also track `max_latency_ms` and return it in the dict. "
                    "Keep all other lines and variable names unchanged and output only the updated function:\n\n"
                    "```python\n"
                    "def summarize_metrics(records):\n"
                    "    total_tokens = 0\n"
                    "    total_latency_ms = 0.0\n"
                    "    error_count = 0\n"
                    "    for item in records:\n"
                    "        if item.get('status') != 'ok':\n"
                    "            error_count += 1\n"
                    "            continue\n"
                    "        total_tokens += item['tokens']\n"
                    "        total_latency_ms += item['latency_ms']\n"
                    "    ok_count = len(records) - error_count\n"
                    "    avg_latency_ms = total_latency_ms / ok_count if ok_count else 0.0\n"
                    "    return {\n"
                    "        'ok_count': ok_count,\n"
                    "        'error_count': error_count,\n"
                    "        'total_tokens': total_tokens,\n"
                    "        'avg_latency_ms': round(avg_latency_ms, 2),\n"
                    "    }\n"
                    "```"
                ),
            }
        ],
    },
    {
        "name": "json_edit",
        "label": "Structured JSON",
        "enable_thinking": False,
        "max_tokens": 160,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Copy this JSON config verbatim, changing only `port` to 8089, `speculative` to true, "
                    "and adding `\"mtp_enabled\": true` inside `engine`. Output only JSON:\n\n"
                    "{\n"
                    "  \"service\": \"sinter\",\n"
                    "  \"host\": \"127.0.0.1\",\n"
                    "  \"port\": 8088,\n"
                    "  \"engine\": {\n"
                    "    \"backend\": \"metal4\",\n"
                    "    \"quantization\": \"4bit\",\n"
                    "    \"speculative\": false,\n"
                    "    \"max_seq\": 8192,\n"
                    "    \"idle_unload_secs\": 300\n"
                    "  }\n"
                    "}"
                ),
            }
        ],
    },
]


def http_json(url: str, payload=None, method=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method=method or ("POST" if data is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_stream_chat(chat_url: str, model_id: str, prompt_cfg: dict, extra_body=None) -> dict:
    body = {
        "model": model_id,
        "messages": prompt_cfg["messages"],
        "max_tokens": prompt_cfg["max_tokens"],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": prompt_cfg["enable_thinking"]},
    }
    if extra_body:
        body.update(extra_body)

    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    reasoning_parts = []
    content_parts = []
    usage = {}
    timings = {}

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                c = delta.get("content") or ""
                if (r or c) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if r:
                    reasoning_parts.append(r)
                if c:
                    content_parts.append(c)

    t1 = time.perf_counter()
    ttft_ms = ((first_tok_t or t1) - t0) * 1000.0
    comp_toks = usage.get("completion_tokens", 0)
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    wall_decode_tps = (max(comp_toks - 1, 1)) / decode_s if comp_toks > 1 else 0.0
    reported_tps = timings.get("decode_tok_s") or wall_decode_tps

    return {
        "ttft_ms": round(ttft_ms, 1),
        "completion_tokens": comp_toks,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "wall_decode_tok_s": round(wall_decode_tps, 1),
        "decode_tok_s": round(reported_tps, 1),
        "spec_drafted": timings.get("spec_drafted", 0),
        "spec_accepted": timings.get("spec_accepted", 0),
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
    }


def main():
    parser = argparse.ArgumentParser(description="Cold-first HTTP benchmark: sinter vs mlx_lm")
    parser.add_argument("--sinter-url", default="http://127.0.0.1:8089", help="Base URL for sinter server")
    parser.add_argument("--mlx-url", default="http://127.0.0.1:8088", help="Base URL for mlx_lm server (or 'none' to skip)")
    parser.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit", help="Model ID")
    parser.add_argument("--out", default=None, help="Optional path to save JSON results")
    args = parser.parse_args()

    sinter_base = args.sinter_url.rstrip("/")
    sinter_chat = f"{sinter_base}/v1/chat/completions"
    mlx_chat = None if args.mlx_url.lower() == "none" else f"{args.mlx_url.rstrip('/')}/v1/chat/completions"

    health = http_json(f"{sinter_base}/health")
    print(
        f"sinter health: loaded={health['loaded']} "
        f"weights={health['weight_bytes']/1e9:.3f} GB "
        f"phys={health['phys_footprint_bytes']/1e9:.2f} GB"
    )

    results = {"health_start": health, "workloads": []}

    for p in PROMPTS:
        print(f"\n=== Workload: {p['label']} ===")
        r_spec = run_stream_chat(sinter_chat, args.model, p, {"speculative": True})
        r_base = run_stream_chat(sinter_chat, args.model, p, {"speculative": False})
        r_mlx = None
        if mlx_chat:
            try:
                r_mlx = run_stream_chat(mlx_chat, args.model, p)
            except urllib.error.URLError as exc:
                print(f"  [mlx_lm skipped: {exc}]")

        acc_pct = (100.0 * r_spec["spec_accepted"] / max(r_spec["spec_drafted"], 1))
        exact_vs_base = (r_spec["content"] == r_base["content"]) and (r_spec["reasoning"] == r_base["reasoning"])
        exact_vs_mlx = None
        speedup = None
        if r_mlx:
            exact_vs_mlx = (r_spec["content"] == r_mlx["content"]) and (r_spec["reasoning"] == r_mlx["reasoning"])
            speedup = round(r_spec["wall_decode_tok_s"] / max(r_mlx["wall_decode_tok_s"], 1e-6), 2)

        print(
            f"  sinter spec : {r_spec['wall_decode_tok_s']:5.1f} tok/s wall ({r_spec['decode_tok_s']:5.1f} eng) | "
            f"TTFT {r_spec['ttft_ms']:6.1f} ms | acc {r_spec['spec_accepted']}/{r_spec['spec_drafted']} ({acc_pct:.0f}%)"
        )
        print(
            f"  sinter base : {r_base['wall_decode_tok_s']:5.1f} tok/s wall ({r_base['decode_tok_s']:5.1f} eng) | "
            f"exact_vs_base={exact_vs_base}"
        )
        if r_mlx:
            print(
                f"  mlx_lm      : {r_mlx['wall_decode_tok_s']:5.1f} tok/s wall | "
                f"TTFT {r_mlx['ttft_ms']:6.1f} ms | speedup={speedup:.2f}x | exact_vs_mlx={exact_vs_mlx}"
            )

        results["workloads"].append(
            {
                "name": p["name"],
                "label": p["label"],
                "sinter_spec": {k: v for k, v in r_spec.items() if k not in ("content", "reasoning")},
                "sinter_base": {k: v for k, v in r_base.items() if k not in ("content", "reasoning")},
                "mlx_lm": {k: v for k, v in r_mlx.items() if k not in ("content", "reasoning")} if r_mlx else None,
                "exact_vs_base": exact_vs_base,
                "exact_vs_mlx": exact_vs_mlx,
                "speedup_vs_mlx": speedup,
            }
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved benchmark report: {out_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
