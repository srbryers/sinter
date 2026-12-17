# Sinter Architectural Integrity Laws (`SL-01` .. `SL-10`)

**Scope:** Every layer of Sinter (`src/server.rs`, `src/cuda_server.rs`, `src/model.rs`, `src/qwen4.rs`, `src/dense.rs`, `src/moe.rs`, `src/dflash2.rs`, `src/mtp.rs`, `src/speculate.rs`, `src/compact.rs`, `src/schema_guard.rs`, `src/tokenizer.rs`, `src/main.rs`).
**Parent Constitution:** Universal Architectural Integrity Laws (`UL-01` .. `UL-15`)
**Formal Proofs:** `specs/*.spock` (5 core engine specs — bounded exhaustive + 27 can-fail bug controls + 511 unbounded SMT induction obligations)
**Mechanical Gate:** `node scripts/sinter-laws-gate.mjs [--strict | --audit] [--self-test | --canfail] [--root <dir>] [--diff-base <ref>] [--json]`
**Formal Coverage Baseline:** `docs/formal-coverage-baseline.json` (`100.0%` across all 4 dimensions)

Every Sinter change must satisfy all 15 Universal Laws (`UL-01`..`UL-15`) **and** all 10 Sinter Laws (`SL-01`..`SL-10`). Domain laws tighten Universal Laws for persistent GPU inference; they never relax them.

---

## The 10 Sinter Laws

| ID | Law | Rule (Plain English) | Linked Universal Law / Proof |
|---|---|---|---|
| **SL-01** | **KV-Cache & Batch Slot Bounds** | Continuous-batching GPU workers clamp `max_batch`, keep `active + prefilling <= max_batch`, bound every slot's KV cursor to `<= max_seq`, and only idle-unload GPU weights when active and prefilling queues are empty. | `UL-03`, `UL-11` · `specs/sinter_server_batch_and_slots.spock` |
| **SL-02** | **Non-Blocking Atomic Disk Prefix-Cache Persistence** | Background prefix saves (`DiskPrefixCache::save`) enqueue non-blockingly via bounded `try_send` with leak-free `in_flight` deduplication so prefill TTFT never stalls on disk I/O; `StateSnapshot::write_disk_file` writes to a temp file, flushes, and atomically renames to `.spfx` (removing temp files on error), and prunes disk usage to `max_bytes`. | `UL-01`, `UL-11` · `specs/sinter_prefix_cache_lifecycle.spock` |
| **SL-03** | **Ranked Compaction & Salience Monotonicity** | Context compaction (`src/compact.rs`) bounds compacted prompts within `target_tokens` and `top_k`, clamps BM25/embedding/QSA-salience/judge scores within valid ranges, preserves leading system messages and verbatim pinned constraints, and never splits trailing `assistant(tool_calls) -> tool` pairs. | `UL-12`, `UL-15` · `specs/sinter_ranked_compaction.spock` |
| **SL-04** | **Speculative Decode (DFlash2 / MTP) Rollback Soundness** | Lossless speculative decoding keeps `accepted <= drafted` per round and cumulatively, rolls back GPU KV / DeltaNet / DFlash2 ring cursors to exact `committed_pos` after commit, respects `max_seq`, and filters draft prefixes through active schema/tool guards before target verification. | `UL-03`, `UL-12` · `specs/sinter_speculative_decode.spock` |
| **SL-05** | **Metal 4 & CUDA Backend Parity** | Apple Silicon Metal 4 (`src/server.rs`) and NVIDIA CUDA (`src/cuda_server.rs`) uphold identical inference error reporting, prefix-cache isolation, continuous-batching bounds, and tool-call guard enforcement with zero silent backend drift. | `UL-08`, `UL-14` · `specs/sinter_architecture_integrity.spock` |
| **SL-06** | **Zero Silent I/O, Flush, or Response Error Drops** | Production Rust never ships `todo!()`, `unimplemented!()`, or `let _ =` discards on file writes, GPU flushes (`flush_pending_dn_commit`, `flush_mtp_pending`), or stream/reply channel sends; disconnected clients never silently swallow server-side inference errors. | `UL-01` · `specs/sinter_architecture_integrity.spock` |
| **SL-07** | **Zero Hot-Loop Heap Allocation Churn** | Zero `format!()` heap allocations inside hot `render*` or `encode_*` functions; cold error formatting lives in `#[cold] #[inline(never)]` helpers and string assembly uses zero-intermediate pushes. | `UL-11` · `specs/sinter_architecture_integrity.spock` |
| **SL-08** | **Strict OpenAI & Tool-Call Schema Fidelity** | `src/schema_guard.rs` enforces JSON Schema types, enums, required fields, and `additionalProperties`, while `ToolCallGuard` blocks undeclared tools, malformed XML/JSON tool calls, and partial truncated tool execution across both backends. | `UL-08`, `UL-10` · `specs/sinter_architecture_integrity.spock` |
| **SL-09** | **Honest Verification Gates & Zero Unwaived Skips** | Zero unwaived `#[ignore]` tests or net assertion removals against `origin/main`; opt-in GPU profiling harnesses carry explicit `// universal-law:waived(UL-02: <reason>)` markers. | `UL-02` · `specs/sinter_architecture_integrity.spock` |
| **SL-10** | **Mandatory Formal Model Coverage Ratchet (100% Floor)** | Every core Sinter subsystem has a Spock spec with bounded exhaustive checking, can-fail negative controls, unbounded `spock prove` SMT induction, and live Rust `spock_witness_*` code binding, ratcheted at `100.0%` via `docs/formal-coverage-baseline.json`. | `UL-03`, `UL-12` · `specs/sinter_architecture_integrity.spock` |

---

## Formal Specification Inventory

| Spec | Subsystem | Bounded + Can-Fail | Unbounded SMT Proof | Rust Witness Binding |
|---|---|---|---|---|
| `specs/sinter_server_batch_and_slots.spock` | Continuous batching, slot caps, idle-unload | 1 bounded + 4 bug models | `unbounded_server_batch_slots_proof` | `src/server.rs::spock_witness_server_batch_and_slots` |
| `specs/sinter_prefix_cache_lifecycle.spock` | Non-blocking disk & RAM prefix cache | 1 bounded + 4 bug models | `unbounded_prefix_cache_lifecycle_proof` | `src/server.rs::spock_witness_prefix_cache_lifecycle`, `src/model.rs::spock_witness_prefix_cache_atomic_disk_io` |
| `specs/sinter_ranked_compaction.spock` | Ranked recall, salience bounds, tool-pair safety | 1 bounded + 5 bug models | `unbounded_ranked_compaction_proof` | `src/compact.rs::spock_witness_ranked_compaction` |
| `specs/sinter_speculative_decode.spock` | DFlash2 / MTP draft-verify-accept-rollback | 1 bounded + 4 bug models | `unbounded_speculative_decode_proof` | `src/speculate.rs::spock_witness_speculative_decode` |
| `specs/sinter_architecture_integrity.spock` | Sinter Laws `SL-01`..`SL-10` | 1 bounded + 10 bug models | `unbounded_sinter_architecture_integrity_proof` | `src/main.rs::spock_witness_architecture_integrity` |

---

## Verification Commands

```bash
# 1. Self-test Sinter Laws gate (clean baseline + negative controls for every SL-01..SL-10 law)
node scripts/sinter-laws-gate.mjs --self-test

# 2. Strict Sinter + Universal Laws gate
node scripts/sinter-laws-gate.mjs --strict

# 3. Formal Spock verification (bounded + 27 can-fail + unbounded SMT induction)
spock test specs/

# 4. Explicit unbounded SMT induction proofs
spock prove specs/sinter_server_batch_and_slots.spock --model unbounded_server_batch_slots_proof
spock prove specs/sinter_prefix_cache_lifecycle.spock --model unbounded_prefix_cache_lifecycle_proof
spock prove specs/sinter_ranked_compaction.spock --model unbounded_ranked_compaction_proof
spock prove specs/sinter_speculative_decode.spock --model unbounded_speculative_decode_proof
spock prove specs/sinter_architecture_integrity.spock --model unbounded_sinter_architecture_integrity_proof

# 5. Universal Laws 4-dimension formal coverage ratchet (local workstation)
node /Users/sebastianbryers/bin/universal-laws-gate.mjs --root . --formal-coverage --formal-baseline docs/formal-coverage-baseline.json --strict
```
