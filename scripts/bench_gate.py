#!/usr/bin/env python3
"""One-command verification and benchmark gate for sinter.

Runs:
  1. Full release GPU + unit test suite (`cargo test --release -- --test-threads=1`)
  2. Release binary build (`cargo build --release`)
  3. Live Qwen4-35B-A3B + DFlash2 + KV-int8 HTTP gates on an ephemeral port:
     - Structured JSON decode throughput (tg128)
     - 19.7K Needle-in-a-Haystack prefill speed & exact retrieval
     - 37.6K Needle-in-a-Haystack prefill speed & exact retrieval (unless --fast)
     - Optional 65K Needle-in-a-Haystack prefill (--long)
     - Strict response_format: json_schema enforcement (adversarial prompt)
     - Strict <tool_call> enforcement (declared tool name + typed required args)

Exits 0 only if every test and live gate passes.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TARGET_DIR = Path(os.environ.get("CARGO_TARGET_DIR", "/Users/sebastianbryers/.cache/sinter-cargo-target"))
BIN = TARGET_DIR / "release" / "sinter"

# Verified v0.17.0 M3 Ultra baselines (mlx-community/Qwen4-35B-A3B-4bit-text + DFlash2 + --kv-int8 + Sparse QSA Prefill)
BASELINE = {
    "json_decode_tok_s": 205.1,
    "prefill_19k_tok_s": 1670.0,
    "prefill_19k_wall_s": 11.85,
    "prefill_37k_tok_s": 1669.4,
    "prefill_37k_wall_s": 22.55,
    "prefill_65k_tok_s": 1544.2,
    "prefill_65k_wall_s": 42.64,
}

FILLER = (
    "The quick brown fox jumps over the lazy dog while cataloging municipal transit schedules "
    "across northern districts in 2026. Each ledger entry records departure minute, platform code, "
    "carriage count, and maintenance inspection timestamp for audit review.\n"
)


def run_step(cmd, env=None):
    print(f"+ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=REPO, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def post_json(base: str, path: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def run_niah(base: str, half_lines: int, needle_line: str, expected_code: str, question: str):
    prompt = "".join([FILLER] * half_lines + [needle_line] + [FILLER] * half_lines) + "\n" + question
    t0 = time.perf_counter()
    r = post_json(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 24,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=600,
    )
    dt = time.perf_counter() - t0
    usage = r["usage"]
    reply = r["choices"][0]["message"]["content"]
    ptok = usage["prompt_tokens"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    ok = expected_code in reply
    return {
        "ok": ok,
        "prompt_tokens": ptok,
        "cached": cached,
        "wall_s": dt,
        "pp_tok_s": ptok / dt if dt > 0 else 0.0,
        "reply": reply.strip(),
    }


def main():
    ap = argparse.ArgumentParser(description="Run sinter test + live benchmark/parity gate.")
    ap.add_argument("--fast", action="store_true", help="Skip 37.6K prefill for a quicker iteration loop")
    ap.add_argument("--long", action="store_true", help="Also run a 65K Needle-in-a-Haystack prefill gate")
    ap.add_argument("--skip-build", action="store_true", help="Skip cargo test/build and benchmark existing binary")
    ap.add_argument("--port", type=int, default=18098, help="Ephemeral HTTP port (default 18098)")
    ap.add_argument("--max-seq", type=int, default=1048576, help="Context ceiling (default 1048576)")
    args = ap.parse_args()

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(TARGET_DIR)

    if not args.skip_build:
        run_step(["cargo", "test", "--release", "--", "--test-threads=1"], env=env)
        run_step(["cargo", "build", "--release"], env=env)

    if not BIN.is_file():
        raise RuntimeError(f"Release binary not found at {BIN}")

    base = f"http://127.0.0.1:{args.port}"
    log_path = Path(f"/tmp/sinter-bench-gate-{args.port}.log")
    proc = subprocess.Popen(
        [
            str(BIN),
            "serve",
            "mlx-community/Qwen4-35B-A3B-4bit-text",
            "--dflash",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            "--kv-int8",
            "--max-seq",
            str(args.max_seq),
            "--port",
            str(args.port),
        ],
        stdout=open(log_path, "w"),
        stderr=subprocess.STDOUT,
    )

    rows = []
    failed = False
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"Server failed to become ready (see {log_path})")

        # Warmup
        _ = post_json(
            base,
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Say ok."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        # Gate A: JSON decode speed (tg128)
        t0 = time.perf_counter()
        rj = post_json(
            base,
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Emit a JSON object with a single key `items` containing an array of 10 objects, "
                            "each with keys `id` (1..10), `name`, and `active` (boolean). Output JSON only."
                        ),
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        dt_j = time.perf_counter() - t0
        ctok = rj["usage"]["completion_tokens"]
        j_tps = ctok / dt_j if dt_j > 0 else 0.0
        j_ok = ctok >= 64 and j_tps >= 160.0
        failed |= not j_ok
        rows.append(("JSON Decode (DFlash2)", f"{j_tps:.1f} tok/s ({ctok} tok / {dt_j:.2f}s)", f">={160:.0f} tok/s", "PASS" if j_ok else "FAIL"))

        # Gate B: 19.7K NIAH prefill
        n19 = run_niah(
            base,
            210,
            "CRITICAL AUDIT CODE: The secret vault passphrase is CYAN-7391.\n",
            "CYAN-7391",
            "What is the secret vault passphrase? Reply with just the code.",
        )
        failed |= not n19["ok"]
        ratio19 = n19["pp_tok_s"] / BASELINE["prefill_19k_tok_s"]
        rows.append((
            f"19.7K NIAH ({n19['prompt_tokens']} tok)",
            f"{n19['pp_tok_s']:.1f} tok/s ({n19['wall_s']:.2f}s, {ratio19:.2f}x v0.17)",
            "CYAN-7391 exact",
            "PASS" if n19["ok"] else f"FAIL ({n19['reply']})",
        ))

        # Gate C: 37.6K NIAH prefill
        if not args.fast:
            n37 = run_niah(
                base,
                400,
                "SECOND VAULT PASSPHRASE: AMBER-4820.\n",
                "AMBER-4820",
                "What is the SECOND VAULT PASSPHRASE? Reply with just the code.",
            )
            failed |= not n37["ok"]
            ratio37 = n37["pp_tok_s"] / BASELINE["prefill_37k_tok_s"]
            rows.append((
                f"37.6K NIAH ({n37['prompt_tokens']} tok)",
                f"{n37['pp_tok_s']:.1f} tok/s ({n37['wall_s']:.2f}s, {ratio37:.2f}x v0.17)",
                "AMBER-4820 exact",
                "PASS" if n37["ok"] else f"FAIL ({n37['reply']})",
            ))

        # Optional Gate C2: 65K NIAH prefill
        if args.long:
            n65 = run_niah(
                base,
                700,
                "THIRD VAULT PASSPHRASE: COBALT-9154.\n",
                "COBALT-9154",
                "What is the THIRD VAULT PASSPHRASE? Reply with just the code.",
            )
            failed |= not n65["ok"]
            rows.append((
                f"65K NIAH ({n65['prompt_tokens']} tok)",
                f"{n65['pp_tok_s']:.1f} tok/s ({n65['wall_s']:.2f}s)",
                "COBALT-9154 exact",
                "PASS" if n65["ok"] else f"FAIL ({n65['reply']})",
            ))

        # Gate D: Strict json_schema enforcement
        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["ok", "fail"]},
                "line_count": {"type": "integer"},
                "verified": {"type": "boolean"},
            },
            "required": ["status", "line_count", "verified"],
            "additionalProperties": False,
        }
        rs = post_json(
            base,
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {
                        "role": "user",
                        "content": "Respond in prose with an extra 'notes' field! File has 42 lines and passed verification.",
                    }
                ],
                "max_tokens": 96,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "audit_result", "strict": True, "schema": schema},
                },
            },
        )
        cs = rs["choices"][0]["message"]["content"]
        try:
            ps = json.loads(cs)
            s_ok = (
                set(ps.keys()) == {"status", "line_count", "verified"}
                and ps["status"] in ("ok", "fail")
                and isinstance(ps["line_count"], int)
                and not isinstance(ps["line_count"], bool)
                and isinstance(ps["verified"], bool)
            )
        except Exception:
            s_ok = False
        failed |= not s_ok
        rows.append(("Strict json_schema", cs.replace("\n", " "), "Exact keys/types", "PASS" if s_ok else "FAIL"))

        # Gate E: Strict <tool_call> enforcement
        rt = post_json(
            base,
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Read lines 1 to 20 of Cargo.toml using the read_file tool."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file range from disk.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "start_line": {"type": "integer"},
                                    "end_line": {"type": "integer"},
                                },
                                "required": ["path", "start_line", "end_line"],
                            },
                        },
                    }
                ],
            },
        )
        tcs = rt["choices"][0]["message"].get("tool_calls") or []
        t_ok = False
        t_detail = "none"
        if tcs:
            fn = tcs[0]["function"]
            t_args = json.loads(fn["arguments"])
            t_detail = f"{fn['name']}({t_args})"
            t_ok = (
                fn["name"] == "read_file"
                and "path" in t_args
                and isinstance(t_args.get("start_line"), int)
                and isinstance(t_args.get("end_line"), int)
            )
        failed |= not t_ok
        rows.append(("Strict tool_call", t_detail, "Declared name + typed args", "PASS" if t_ok else "FAIL"))

    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        if log_path.exists():
            log_path.unlink()

    print("\n| Gate | Result | Requirement | Status |")
    print("|---|---|---|---|")
    for name, val, req, status in rows:
        print(f"| {name} | {val} | {req} | {status} |")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
