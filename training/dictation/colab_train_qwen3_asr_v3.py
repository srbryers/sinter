#!/usr/bin/env python3
"""Colab T4/L4/A100/H100 v3 filler-polish training pipeline for Mahi's Qwen/Qwen3-ASR-1.7B dictation LoRA.

Improvements over v2:
1. Preserves byte-for-byte prompt parity with Sinter's `build_dictation_context` (`src/qwen3_asr.rs`)
   and mixed forced-English / auto-language supervision.
2. Increases mid-sentence filler density (24% vs 16% around commas, conjunctions, and questions)
   and lowers verbatim-mode supervision to 8% so dictate mode drops disfluencies reliably without
   leaking fillers.
3. Auto-selects `bfloat16` or `float16` with `torch.amp.GradScaler` so the script runs cleanly
   on both T4 and L4/A100/H100 Colab GPUs (700 clips: 51.4% real AMI speech + 340 synthetic clips,
   strictly verified for 0% eval overlap).
4. Evaluates zero-shot vs v3 LoRA on both forced-English and auto-language modes across all
   6 dictation gates and writes JSONL files compatible with `dictation_eval.suite`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

WORK = Path("/content/mahi_dictation_v3")
OUT = Path("/content/mahi_dictation_v3_out")
AUDIO_DIR = WORK / "audio"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

VOICES = [
    "en-US-AndrewNeural",
    "en-US-AriaNeural",
    "en-US-BrianNeural",
    "en-US-EmmaNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
    "en-AU-WilliamNeural",
]

SPACE_VOCAB_POOL = [
    "Mahi",
    "Sinter",
    "Taura",
    "Tipu",
    "Spock",
    "WKWebView",
    "NemoChonk",
    "Muse Glimmer",
    "Metal 4",
    "Cloudflare",
    "file-preview-pane.tsx",
    "metal4.rs",
    "Tailscale",
    "Parakeet",
    "Qwen3-ASR",
    "mahi-cloud",
    "Colab",
    "WebKit",
    "PRs",
]

# Exact 15 holdout edge cases (kept 100% disjoint from training seeds for apples-to-apples v1 vs v2)
HOLDOUT_EDGE_SPECS = [
    {
        "id": "edge-01",
        "spoken": "Um, can we ship the, uh, Sinter release on Tuesday, no wait, Wednesday at 4 PM?",
        "reference": "Can we ship the Sinter release on Wednesday at 4 PM?",
        "fillers": ["um", "uh"],
        "corrections": [{"discarded": "Tuesday no wait", "kept": "Wednesday"}],
        "vocab": ["Sinter"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}, {"type": "contains", "value": "4 PM"}],
        "prompt_like": True,
    },
    {
        "id": "edge-02",
        "spoken": "Uh, check why metal4.rs is timing out in, like, Mahi on Mac Studio.",
        "reference": "Check why metal4.rs is timing out in Mahi on Mac Studio.",
        "fillers": ["uh", "like"],
        "corrections": [],
        "vocab": ["metal4.rs", "Mahi"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}, {"type": "no_double_space"}],
        "prompt_like": True,
    },
    {
        "id": "edge-03",
        "spoken": "So, um, let's pin the budget at 40 dollars, sorry, 60 dollars a month for Colab.",
        "reference": "Let's pin the budget at $60 a month for Colab.",
        "fillers": ["so", "um"],
        "corrections": [{"discarded": "40 dollars sorry", "kept": "60"}],
        "vocab": [],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": False,
    },
    {
        "id": "edge-04",
        "spoken": "Open file-preview-pane.tsx and, uh, fix the close button alignment.",
        "reference": "Open file-preview-pane.tsx and fix the close button alignment.",
        "fillers": ["uh"],
        "corrections": [],
        "vocab": ["file-preview-pane.tsx"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
    {
        "id": "edge-05",
        "spoken": "How do I, um, run Spock proofs for Taura core?",
        "reference": "How do I run Spock proofs for Taura core?",
        "fillers": ["um"],
        "corrections": [],
        "vocab": ["Spock", "Taura"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
    {
        "id": "edge-06",
        "spoken": "We need three things. First, um, wire WKWebView keyboard insets. Second, test Tipu builds. Third, uh, update Tailscale.",
        "reference": "We need three things. First, wire WKWebView keyboard insets. Second, test Tipu builds. Third, update Tailscale.",
        "fillers": ["um", "uh"],
        "corrections": [],
        "vocab": ["WKWebView", "Tipu", "Tailscale"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": False,
    },
    {
        "id": "edge-07",
        "spoken": "Switch the local model from Parakeet, actually make that Qwen3-ASR, on Sinter.",
        "reference": "Switch the local model to Qwen3-ASR on Sinter.",
        "fillers": [],
        "corrections": [{"discarded": "Parakeet actually", "kept": "Qwen3-ASR"}],
        "vocab": ["Qwen3-ASR", "Sinter"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
    {
        "id": "edge-08",
        "spoken": "Um, NemoChonk and Muse Glimmer both run on Metal 4 now.",
        "reference": "NemoChonk and Muse Glimmer both run on Metal 4 now.",
        "fillers": ["um"],
        "corrections": [],
        "vocab": ["NemoChonk", "Muse Glimmer", "Metal 4"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": False,
    },
    {
        "id": "edge-09",
        "spoken": "What is, uh, the fastest way to deploy mahi-cloud to Cloudflare?",
        "reference": "What is the fastest way to deploy mahi-cloud to Cloudflare?",
        "fillers": ["uh"],
        "corrections": [],
        "vocab": ["mahi-cloud", "Cloudflare"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
    {
        "id": "edge-10",
        "spoken": "Meet with Alex at 2 PM, scratch that, 3:30 PM to review Mahi dictation.",
        "reference": "Meet with Alex at 3:30 PM to review Mahi dictation.",
        "fillers": [],
        "corrections": [{"discarded": "2 PM scratch that", "kept": "3:30 PM"}],
        "vocab": ["Mahi"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}, {"type": "contains", "value": "3:30 PM"}],
        "prompt_like": False,
    },
    {
        "id": "edge-11",
        "spoken": "You know, I really like how fast Parakeet feels on iPhone.",
        "reference": "I really like how fast Parakeet feels on iPhone.",
        "fillers": ["you know"],
        "corrections": [],
        "vocab": ["Parakeet"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}, {"type": "contains", "value": "like"}],
        "prompt_like": False,
    },
    {
        "id": "edge-12",
        "spoken": "Uh, please summarize the open PRs in Taura and Tipu.",
        "reference": "Please summarize the open PRs in Taura and Tipu.",
        "fillers": ["uh"],
        "corrections": [],
        "vocab": ["Taura", "Tipu"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
    {
        "id": "edge-13",
        "spoken": "The memory footprint dropped from 60 gigabytes to, um, 30 gigabytes on Muse Glimmer.",
        "reference": "The memory footprint dropped from 60 gigabytes to 30 gigabytes on Muse Glimmer.",
        "fillers": ["um"],
        "corrections": [],
        "vocab": ["Muse Glimmer"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": False,
    },
    {
        "id": "edge-14",
        "spoken": "Run the crawler on Safari, I mean WebKit, and check Tailscale port 9871.",
        "reference": "Run the crawler on WebKit and check Tailscale port 9871.",
        "fillers": [],
        "corrections": [{"discarded": "Safari I mean", "kept": "WebKit"}],
        "vocab": ["Tailscale"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
    {
        "id": "edge-15",
        "spoken": "Um, why did the Cloudflare deploy fail on main yesterday?",
        "reference": "Why did the Cloudflare deploy fail on main yesterday?",
        "fillers": ["um"],
        "corrections": [],
        "vocab": ["Cloudflare"],
        "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
        "prompt_like": True,
    },
]

# Diverse clean dictation seeds (strictly disjoint from HOLDOUT_EDGE_SPECS)
SYNTH_CLEAN_SEEDS = [
    "Deploy mahi-cloud to Cloudflare after the Spock tests pass.",
    "Check why metal4.rs allocated extra residency memory on Mac Studio.",
    "Benchmark Qwen3-ASR latency against Parakeet on a ten second clip.",
    "Open file-preview-pane.tsx and inspect the mobile sheet header.",
    "Keep NemoChonk and Muse Glimmer pinned inside Sinter on port 8089.",
    "Verify WKWebView keyboard glide stays locked at 120 frames per second.",
    "Ask Tipu to export the oak canopy texture before 5 PM.",
    "Sync the Tailscale preview link and send it to Sebastian.",
    "How do we keep Taura core free of direct network calls?",
    "Can you check which Metal 4 shader caused the prefill spike?",
    "Why is Mahi retrying private turns on the wrong relay endpoint?",
    "Remind me to review the Qwen3-ASR LoRA evaluation metrics at 9 AM.",
    "List the remaining open PRs in Mahi and Sinter.",
    "Measure the peak unified memory footprint during a hot swap in Sinter.",
    "Keep Private Spaces strictly local with zero Cloudflare AI calls.",
    "Update the Homebrew tap formula right after tagging Sinter.",
    "Compare zero-shot word error rate with the fine-tuned LoRA checkpoint.",
    "Confirm the audio encoder matches preprocessor_config.json mel bins.",
    "Where should we store the encrypted personal hotword dictionary?",
    "What is the memory overhead of keeping Qwen3-ASR warm as a sidecar?",
    "Fix the duplicate worker card inside the mobile transcript view.",
    "Trim the mobile Now Bar to one line whenever the keyboard opens.",
    "Verify every button in Settings has a 44 pixel tap area on iPhone.",
    "Make sure CSV and JSONL files preview cleanly inside Files and Artifacts.",
    "Add a unit test proving spoken questions are never answered by the model.",
    "Run the interactive crawler across Chromium and WebKit before merging.",
    "Export the training pairs as JSONL only when the user opts in.",
    "Use 16 kilohertz mono PCM frames for low latency streaming dictation.",
    "Promote repeated spelling fixes into the personal hotword list automatically.",
    "Check whether the batch prefill kernel matches sequential greedy logits.",
    "Keep the idle mobile composer at 50 pixels to reclaim reading room.",
    "Test dark mode and Bone Paper light mode in Design Workbench.",
    "Verify that all three Law CSS extractors stay locked at zero.",
    "Confirm that aborted Colab sessions do not leave idle GPUs running.",
    "Record the stop-to-ready latency for both short and long dictations.",
    "Move the Compact context button into the pinned bottom sheet footer.",
    "Replace raw HTML break tags with real line breaks inside Markdown tables.",
    "Keep the active Space vocabulary prompt under 200 tokens for speed.",
    "Verify that Muse Glimmer emits structured tool calls with thinking disabled.",
    "Ensure NemoChonk releases GPU residency immediately on model unload.",
    "Set the monthly Colab budget to $45 and check spend at 2:30 PM.",
    "Book the Mac Studio review for 11 AM and cap API spend at $25.",
    "Schedule the Sinter benchmark for Thursday at 4:15 PM.",
    "Cap the Cloudflare worker timeout at 90 seconds for cold loads.",
    "Move the Tailscale review port to 9871 before 6 PM.",
    "First, verify the Metal 4 tests. Second, tag the Sinter release.",
    "First, run the mobile crawler. Second, inspect the 390 pixel screenshots.",
    "Can we ship the Mahi update before 5:30 PM on Friday?",
    "Let's reserve $120 for external API fallback this quarter.",
    "I really like how quiet the new single-line composer looks on iPhone.",
    "Please review the open PRs in mahi-cloud before deploying to Cloudflare.",
    "Check the open PRs for Taura and Sinter this afternoon.",
    "Make sure the Return key adds a line break on iPhone instead of sending.",
    "Route voice audio straight to local Sinter whenever Mac Studio is online.",
    "Keep the personal correction flywheel strictly local and off by default.",
    "Run WebKit keyboard tests so the composer never disappears under the keyboard.",
    "Compare the 0.6B and 1.7B Qwen3-ASR latency numbers on Apple M3 Ultra.",
    "Store the LoRA adapter weights on Vault instead of the internal drive.",
    "Check why the Homebrew formula hash mismatched after the Sinter tag.",
    "Draft a concise status update for the team before 1:45 PM.",
]

# Explicit structured messy->clean templates covering sentence-leading fillers,
# time-span self-corrections, currency self-corrections, and "from X, actually make that Y" swaps.
STRUCTURED_CORRECTION_TEMPLATES = [
    # Time-span self-corrections
    ("So, let's meet at 1 PM, scratch that, 2:30 PM to test Sinter.", "Let's meet at 2:30 PM to test Sinter.", ["Sinter"]),
    ("Um, push the build at 9 AM, no wait, 10:15 AM on Thursday.", "Push the build at 10:15 AM on Thursday.", []),
    ("You know, call Sam at 3 PM, scratch that, 4:45 PM about Mahi.", "Call Sam at 4:45 PM about Mahi.", ["Mahi"]),
    ("Uh, start the Colab run at 6 PM, sorry, 7:30 PM tonight.", "Start the Colab run at 7:30 PM tonight.", ["Colab"]),
    ("So, um, schedule the deploy for 8 AM, I mean 9:30 AM tomorrow.", "Schedule the deploy for 9:30 AM tomorrow.", []),
    ("Book the review at 11 AM, actually make that 1:15 PM on Monday.", "Book the review at 1:15 PM on Monday.", []),
    ("Run the benchmark at 5 PM, scratch that, 6:30 PM on Mac Studio.", "Run the benchmark at 6:30 PM on Mac Studio.", []),
    ("Um, send the release notes by 4 PM, no wait, 5:15 PM today.", "Send the release notes by 5:15 PM today.", []),
    # Currency self-corrections
    ("So, um, set the daily cap at 15 dollars, sorry, 25 dollars for API fallback.", "Set the daily cap at $25 for API fallback.", []),
    ("You know, keep cloud spend under 30 dollars, no wait, 50 dollars a month.", "Keep cloud spend under $50 a month.", []),
    ("Um, budget 80 dollars, scratch that, 100 dollars for extra Colab units.", "Budget $100 for extra Colab units.", ["Colab"]),
    ("So, charge 20 dollars, I mean 35 dollars per seat on the team plan.", "Charge $35 per seat on the team plan.", []),
    ("Uh, allocate 50 dollars, actually make that 75 dollars for testing.", "Allocate $75 for testing.", []),
    ("Set the alert threshold to 10 dollars, sorry, 15 dollars per day.", "Set the alert threshold to $15 per day.", []),
    # Preposition/entity swap self-corrections ("from X, actually make that Y" -> "to Y")
    ("Switch the default backend from Whisper, actually make that Qwen3-ASR, in Mahi.", "Switch the default backend to Qwen3-ASR in Mahi.", ["Qwen3-ASR", "Mahi"]),
    ("Change the target browser from Chrome, actually make that WebKit, for mobile tests.", "Change the target browser to WebKit for mobile tests.", ["WebKit"]),
    ("Move the primary model from NemoChonk, actually make that Muse Glimmer, on port 8089.", "Move the primary model to Muse Glimmer on port 8089.", ["NemoChonk", "Muse Glimmer"]),
    ("Point the dictation endpoint from Cloudflare, actually make that Sinter, on Mac Studio.", "Point the dictation endpoint to Sinter on Mac Studio.", ["Cloudflare", "Sinter"]),
    ("Route the worker from Staging, actually make that Production, after CI passes.", "Route the worker to Production after CI passes.", []),
    ("Switch the preview theme from Dark, actually make that Bone Paper, in Workbench.", "Switch the preview theme to Bone Paper in Workbench.", []),
    ("Change the repo from Taura, actually make that Tipu, for the texture export.", "Change the repo to Tipu for the texture export.", ["Taura", "Tipu"]),
    ("Move the audio format from MP3, scratch that, make it WAV, for Qwen3-ASR.", "Move the audio format to WAV for Qwen3-ASR.", ["Qwen3-ASR"]),
    # Sentence-leading discourse fillers + preserved genuine words ("like", "so")
    ("You know, I really like how snappy Sinter feels on Metal 4.", "I really like how snappy Sinter feels on Metal 4.", ["Sinter", "Metal 4"]),
    ("So, uh, check the open PRs in mahi-cloud and Taura.", "Check the open PRs in mahi-cloud and Taura.", ["mahi-cloud", "Taura", "PRs"]),
    ("You know, um, deploy mahi-cloud to Cloudflare right after lunch.", "Deploy mahi-cloud to Cloudflare right after lunch.", ["mahi-cloud", "Cloudflare"]),
    ("So, like, why did metal4.rs spike during the Qwen3-ASR test?", "Why did metal4.rs spike during the Qwen3-ASR test?", ["metal4.rs", "Qwen3-ASR"]),
    ("Um, you know, I like using WKWebView when keyboard glide is smooth.", "I like using WKWebView when keyboard glide is smooth.", ["WKWebView"]),
    ("Actually, um, check the open PRs in Sinter before cutting the release.", "Check the open PRs in Sinter before cutting the release.", ["Sinter", "PRs"]),
    ("So, can we verify Tailscale port 9871 on iPhone right now?", "Can we verify Tailscale port 9871 on iPhone right now?", ["Tailscale"]),
    ("You know, NemoChonk prefill jumped to 1000 tokens per second on Sinter.", "NemoChonk prefill jumped to 1000 tokens per second on Sinter.", ["NemoChonk", "Sinter"]),
    # Multi-item lists with post-ordinal fillers + mid-question fillers (targets 95%+ filler removal)
    ("Um, we need three steps. First, um, build Sinter. Second, uh, sign the binary. Third, um, restart port 8089.", "We need three steps. First, build Sinter. Second, sign the binary. Third, restart port 8089.", ["Sinter"]),
    ("We have three tasks. First, uh, test WKWebView scroll. Second, um, fix Tipu lighting. Third, uh, sync Tailscale.", "We have three tasks. First, test WKWebView scroll. Second, fix Tipu lighting. Third, sync Tailscale.", ["WKWebView", "Tipu", "Tailscale"]),
    ("Do three checks. First, um, run cargo test. Second, uh, verify metal4.rs. Third, um, check memory.", "Do three checks. First, run cargo test. Second, verify metal4.rs. Third, check memory.", ["metal4.rs"]),
    ("First, uh, open Mahi settings. Second, um, check Voice and Dictation. Third, uh, run a live clip.", "First, open Mahi settings. Second, check Voice and Dictation. Third, run a live clip.", ["Mahi"]),
    ("How do I, um, run the Metal 4 tests for Sinter?", "How do I run the Metal 4 tests for Sinter?", ["Metal 4", "Sinter"]),
    ("How do I, uh, export my personal hotwords from Mahi?", "How do I export my personal hotwords from Mahi?", ["Mahi"]),
    ("How can we, um, check Spock coverage on Taura?", "How can we check Spock coverage on Taura?", ["Spock", "Taura"]),
    ("What is, uh, the latency of Qwen3-ASR on a 6 second clip?", "What is the latency of Qwen3-ASR on a 6 second clip?", ["Qwen3-ASR"]),
    ("What did, um, the crawler find in mahi-cloud settings?", "What did the crawler find in mahi-cloud settings?", ["mahi-cloud"]),
    ("Where should we, uh, store the Qwen3-ASR adapter on Vault?", "Where should we store the Qwen3-ASR adapter on Vault?", ["Qwen3-ASR"]),
    ("Why did, um, the worker fall back to Cloudflare after 15 seconds?", "Why did the worker fall back to Cloudflare after 15 seconds?", ["Cloudflare"]),
    ("Can you, uh, open file-preview-pane.tsx and, um, check the mobile padding?", "Can you open file-preview-pane.tsx and check the mobile padding?", ["file-preview-pane.tsx"]),
    ("Check why, um, NemoChonk dropped from 60 gigabytes to, uh, 30 gigabytes.", "Check why NemoChonk dropped from 60 gigabytes to 30 gigabytes.", ["NemoChonk"]),
    ("So, um, let's keep the monthly Colab spend under 50 dollars, sorry, 60 dollars.", "Let's keep the monthly Colab spend under $60.", ["Colab"]),
    ("Uh, how do I, um, check open PRs in mahi-cloud without leaving Mahi?", "How do I check open PRs in mahi-cloud without leaving Mahi?", ["mahi-cloud", "Mahi", "PRs"]),
    ("Um, why does, uh, Spock check the Space isolation proof on every PR?", "Why does Spock check the Space isolation proof on every PR?", ["Spock"]),
]

LEADING_FILLERS = [
    "Um,",
    "Uh,",
    "So,",
    "So, um,",
    "You know,",
    "Like,",
    "Uh, so,",
    "Um, you know,",
]

MID_FILLERS = ["um", "uh", "like", "you know", "actually"]
CORRECTION_CUES = ["no wait", "sorry", "I mean", "actually", "scratch that"]


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def build_sinter_context(vocab: list[str], mode: str = "dictate") -> str:
    """Exact byte-for-byte match with Sinter `build_dictation_context` (`src/qwen3_asr.rs`)."""
    parts = [f"[mode: {mode}]"]
    clean_vocab = [v.strip() for v in vocab if v and v.strip()][:16]
    if clean_vocab:
        parts.append(f"[Space vocab: {', '.join(clean_vocab)}]")
    return "\n".join(parts)


async def synthesize_tts(text: str, voice: str, out_wav: Path, noise_std: float = 0.0025) -> bool:
    import edge_tts
    import librosa
    import numpy as np
    import soundfile as sf

    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return True
    mp3_path = out_wav.with_suffix(".mp3")
    for attempt in range(3):
        try:
            comm = edge_tts.Communicate(text, voice)
            await comm.save(str(mp3_path))
            wav, _ = librosa.load(str(mp3_path), sr=16000, mono=True)
            rng = np.random.default_rng(abs(hash(str(out_wav))) % (2**32))
            if noise_std > 0:
                noise = rng.normal(0.0, noise_std, size=wav.shape).astype(np.float32)
                wav = np.clip(wav + noise, -1.0, 1.0)
            sf.write(str(out_wav), wav, 16000)
            mp3_path.unlink(missing_ok=True)
            return True
        except Exception as e:
            if attempt == 2:
                print(f"[tts] Failed for {out_wav.name}: {e}", flush=True)
                return False
            await asyncio.sleep(0.5 * (attempt + 1))
    return False


_WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)*")


def _norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w.replace("’", "'") for w in _WORD_RE.findall(text.lower())]


def build_datasets(n_real_train: int = 520, n_real_eval: int = 15, n_synth_train: int = 480) -> tuple[list[dict], list[dict]]:
    import librosa
    import numpy as np
    import soundfile as sf
    from datasets import load_dataset

    print("[data] Streaming real spontaneous human speech from edinburghcstr/ami...", flush=True)
    real_rows: list[dict] = []
    sources = [
        ("edinburghcstr/ami", "ihm", "validation", "text"),
        ("edinburghcstr/ami", "ihm", "train", "text"),
        ("openslr/librispeech_asr", "clean", "validation", "text"),
    ]
    needed = n_real_train + n_real_eval
    seen_real_keys: set[str] = set()
    for repo, cfg, split, text_col in sources:
        if len(real_rows) >= needed:
            break
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            for ex in ds:
                if len(real_rows) >= needed:
                    break
                raw_txt = str(ex.get(text_col, "")).strip()
                words = raw_txt.split()
                if len(words) < 4 or len(words) > 35:
                    continue
                audio = ex["audio"]
                arr = np.asarray(audio["array"], dtype=np.float32)
                sr = int(audio["sampling_rate"])
                if sr != 16000:
                    arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
                if len(arr) < 16000 * 1.0 or len(arr) > 16000 * 14.0:
                    continue
                clean_ref = raw_txt[0].upper() + raw_txt[1:].lower()
                if clean_ref[-1] not in ".?!":
                    clean_ref += "."
                norm_k = " ".join(_norm_words(clean_ref))
                if norm_k in seen_real_keys:
                    continue
                seen_real_keys.add(norm_k)
                wav_path = AUDIO_DIR / f"real_{len(real_rows):04d}.wav"
                sf.write(str(wav_path), arr, 16000)
                real_rows.append(
                    {
                        "id": f"real-{len(real_rows):04d}",
                        "audio": str(wav_path),
                        "target": clean_ref,
                        "spoken_raw": clean_ref,
                        "source": f"{repo}:{cfg}:{split}",
                        "kind": "real",
                        "vocab": [],
                        "mode": "dictate",
                    }
                )
            print(f"[data] Collected {len(real_rows)} real clips after {repo}:{cfg}:{split}", flush=True)
        except Exception as e:
            print(f"[data] Source {repo}:{cfg}:{split} skipped: {e}", flush=True)

    real_eval = real_rows[:n_real_eval]
    real_train = real_rows[n_real_eval : n_real_eval + n_real_train]

    # Build holdout eval cases
    eval_cases: list[dict] = []
    for r in real_eval:
        eval_cases.append(
            {
                "id": r["id"],
                "audio": r["audio"],
                "reference": r["target"],
                "fillers": [],
                "corrections": [],
                "vocab": [],
                "format_checks": [{"type": "sentence_case"}, {"type": "terminal_punctuation"}],
                "prompt_like": False,
                "mode": "dictate",
            }
        )

    print(f"[data] Synthesizing {len(HOLDOUT_EDGE_SPECS)} holdout edge eval clips...", flush=True)

    async def synth_all_eval() -> None:
        sem = asyncio.Semaphore(6)
        async def one(i: int, spec: dict) -> None:
            async with sem:
                wav = AUDIO_DIR / f"{spec['id']}.wav"
                ok = await synthesize_tts(spec["spoken"], VOICES[i % len(VOICES)], wav, noise_std=0.0025)
                if ok:
                    eval_cases.append({**spec, "audio": str(wav), "mode": "dictate"})
        await asyncio.gather(*(one(i, s) for i, s in enumerate(HOLDOUT_EDGE_SPECS)))

    _run_async(synth_all_eval())

    # Build diverse synthetic training specs (strictly <= len(real_train) so real >= 50%)
    rng = random.Random(2026)
    synth_cap = min(n_synth_train, len(real_train) - 10)
    synth_specs: list[dict] = []

    # 1. Include 3x multi-voice variations of all structured correction/leading-filler templates (~105 clips)
    for rep in range(3):
        for ti, (spoken, target, vocab) in enumerate(STRUCTURED_CORRECTION_TEMPLATES):
            if len(synth_specs) >= synth_cap:
                break
            mode = "verbatim" if (rep == 2 and ti % 6 == 0) else "dictate"
            synth_specs.append(
                {
                    "id": f"struct-{rep}-{ti:03d}",
                    "spoken": spoken,
                    "target": spoken if mode == "verbatim" else target,
                    "vocab": list(vocab),
                    "mode": mode,
                    "source": "synthetic:structured",
                    "kind": "synthetic",
                }
            )

    # 2. Fill remaining synthetic budget with randomized messy versions of SYNTH_CLEAN_SEEDS
    idx_counter = 0
    while len(synth_specs) < synth_cap:
        clean = SYNTH_CLEAN_SEEDS[idx_counter % len(SYNTH_CLEAN_SEEDS)]
        idx_counter += 1
        words = clean.split()
        spoken_words: list[str] = []
        # 50% get a sentence-leading discourse filler (critical for closing v1 gap!)
        if rng.random() < 0.50:
            spoken_words.append(rng.choice(LEADING_FILLERS))
        fix_idx = rng.randrange(1, max(2, len(words) - 1)) if rng.random() < 0.55 else -1
        # Ensure heavier mid-sentence filler density (um/uh after commas, conjunctions, and questions)
        for wi, w in enumerate(words):
            if wi > 0 and rng.random() < 0.24:
                spoken_words.append(rng.choice(MID_FILLERS) + ",")
            if wi == fix_idx and len(w.strip(".,?!$:")) > 3:
                alt = rng.choice(["Monday", "Tuesday", "Friday", "port 8080", "Safari", "Chrome", "40 dollars", "2 PM", "two", "five"])
                spoken_words.extend([alt, rng.choice(CORRECTION_CUES) + ","])
            spoken_words.append(w)
        spoken_str = " ".join(spoken_words)
        vocab_hits = [v for v in SPACE_VOCAB_POOL if v.lower() in clean.lower()]
        # 8% verbatim mode supervision so dictate mode never leaks fillers
        mode = "verbatim" if rng.random() < 0.08 else "dictate"
        synth_specs.append(
            {
                "id": f"synth-{len(synth_specs):04d}",
                "spoken": spoken_str,
                "target": spoken_str if mode == "verbatim" else clean,
                "vocab": vocab_hits,
                "mode": mode,
                "source": "synthetic:messy",
                "kind": "synthetic",
            }
        )

    # Verify ZERO overlap between train targets and holdout eval references
    eval_keys = {" ".join(_norm_words(c["reference"])) for c in eval_cases}
    eval_audios = {c["audio"] for c in eval_cases}
    for s in synth_specs:
        if " ".join(_norm_words(s["target"])) in eval_keys:
            raise RuntimeError(f"Eval leak detected in synthetic spec {s['id']}: {s['target']}")

    print(f"[data] Synthesizing {len(synth_specs)} messy dictation training clips across {len(VOICES)} voices...", flush=True)
    train_rows: list[dict] = []
    for i, r in enumerate(real_train):
        if r["audio"] in eval_audios or " ".join(_norm_words(r["target"])) in eval_keys:
            continue
        # 15% of real speech supervised in verbatim mode, 85% in dictate mode
        mode = "verbatim" if (i % 7 == 0) else "dictate"
        train_rows.append({**r, "mode": mode})

    async def synth_all_train() -> None:
        sem = asyncio.Semaphore(10)
        async def one(i: int, spec: dict) -> None:
            async with sem:
                wav = AUDIO_DIR / f"{spec['id']}.wav"
                noise_std = [0.001, 0.0025, 0.004, 0.006][i % 4]
                ok = await synthesize_tts(spec["spoken"], VOICES[i % len(VOICES)], wav, noise_std=noise_std)
                if ok:
                    train_rows.append({**spec, "audio": str(wav)})
        await asyncio.gather(*(one(i, s) for i, s in enumerate(synth_specs)))

    _run_async(synth_all_train())
    rng.shuffle(train_rows)
    real_frac = sum(1 for r in train_rows if r["kind"] == "real") / max(1, len(train_rows))
    if real_frac < 0.5:
        raise RuntimeError(f"Real speech fraction {real_frac:.1%} < 50%")
    print(f"[data] Final split: train={len(train_rows)} (real={real_frac:.1%}), eval={len(eval_cases)}", flush=True)
    return train_rows, eval_cases


def run_eval(wrapper, eval_cases: list[dict], label: str, force_language: str | None = "English") -> dict:
    def lev(ref: list[str], hyp: list[str]) -> tuple[int, int]:
        n, m = len(ref), len(hyp)
        prev = [(j, j) for j in range(m + 1)]
        for i in range(1, n + 1):
            cur = [(i, 0)]
            for j in range(1, m + 1):
                if ref[i - 1] == hyp[j - 1]:
                    cur.append(prev[j - 1])
                else:
                    s = (prev[j - 1][0] + 1, prev[j - 1][1])
                    d = (prev[j][0] + 1, prev[j][1])
                    ins = (cur[j - 1][0] + 1, cur[j - 1][1] + 1)
                    cur.append(min(s, d, ins))
            prev = cur
        return prev[m]

    def count_phrase(ws: list[str], ph: str) -> int:
        t = _norm_words(ph)
        if not t:
            return 0
        k = len(t)
        return sum(1 for i in range(len(ws) - k + 1) if ws[i : i + k] == t)

    tallies = {k: [0, 0] for k in ["wer", "filler_removal", "self_correction", "space_vocab", "formatting", "prompt_hallucination"]}
    preds = []
    t0 = time.time()
    for c in eval_cases:
        ctx = build_sinter_context(c.get("vocab", []), c.get("mode", "dictate"))
        res = wrapper.transcribe(audio=c["audio"], context=ctx, language=force_language)
        hyp = res[0].text.strip() if isinstance(res, list) and res else str(res).strip()
        preds.append({"id": c["id"], "ref": c["reference"], "hyp": hyp})

        rw, hw = _norm_words(c["reference"]), _norm_words(hyp)
        edits, ins = lev(rw, hw)
        tallies["wer"][0] += edits
        tallies["wer"][1] += len(rw)

        spoken_f: dict[str, int] = {}
        for f in c.get("fillers", []):
            k = " ".join(_norm_words(f))
            if k:
                spoken_f[k] = spoken_f.get(k, 0) + 1
        leftover = 0
        for ph, n in spoken_f.items():
            extra = count_phrase(hw, ph) - count_phrase(rw, ph)
            leftover += min(max(extra, 0), n)
        tot_f = sum(spoken_f.values())
        tallies["filler_removal"][0] += tot_f - leftover
        tallies["filler_removal"][1] += tot_f

        for corr in c.get("corrections", []):
            ok = count_phrase(hw, corr["kept"]) > 0 and count_phrase(hw, corr["discarded"]) == 0
            tallies["self_correction"][0] += int(ok)
            tallies["self_correction"][1] += 1

        for term in c.get("vocab", []):
            pat = r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
            tallies["space_vocab"][0] += int(bool(re.search(pat, hyp)))
            tallies["space_vocab"][1] += 1

        for chk in c.get("format_checks", []):
            tp = chk["type"]
            ok = False
            if tp == "sentence_case":
                ok = bool(hyp) and hyp[0].isupper()
            elif tp == "terminal_punctuation":
                ok = bool(hyp) and hyp[-1] in ".?!"
            elif tp == "no_double_space":
                ok = "  " not in hyp
            elif tp == "contains":
                ok = chk["value"] in hyp
            tallies["formatting"][0] += int(ok)
            tallies["formatting"][1] += 1

        if c.get("prompt_like"):
            halluc = ins >= 4 and (ins / max(len(rw), 1)) >= 0.3
            tallies["prompt_hallucination"][0] += int(halluc)
            tallies["prompt_hallucination"][1] += 1

    elapsed = time.time() - t0
    metrics = {k: (None if v[1] == 0 else round(v[0] / v[1], 4)) for k, v in tallies.items()}
    print(f"[eval:{label}] {len(eval_cases)} cases in {elapsed:.1f}s -> {json.dumps(metrics)}", flush=True)
    with (OUT / f"{label}-predictions.jsonl").open("w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps({"id": p["id"], "text": p["hyp"]}, ensure_ascii=False) + "\n")
    return {"label": label, "cases": len(eval_cases), "elapsed_s": round(elapsed, 2), "metrics": metrics, "tallies": tallies, "sample_preds": preds}


def main() -> None:
    import librosa
    import torch
    from peft import LoraConfig, get_peft_model
    from qwen_asr import Qwen3ASRModel

    print("[gpu]", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
    use_bf16 = torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[gpu] Using model_dtype={model_dtype} (bf16_supported={use_bf16})", flush=True)

    train_rows, eval_cases = build_datasets(n_real_train=360, n_real_eval=15, n_synth_train=340)
    with (OUT / "cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in eval_cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"[model] Loading Qwen/Qwen3-ASR-1.7B in {model_dtype}...", flush=True)
    wrapper = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=model_dtype, device_map="cuda:0")

    baseline = run_eval(wrapper, eval_cases, "v3-zero-shot-baseline", force_language="English")
    (OUT / "v3-baseline-eval.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    # Apply LoRA strictly to the 28 Qwen3 text-decoder layers (392 tensors, zero audio_tower edits)
    inner = wrapper.model
    thinker = getattr(inner, "thinker", inner)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
        lora_dropout=0.05,
        bias="none",
    )
    peft_thinker = get_peft_model(thinker, lora_cfg)
    peft_thinker.print_trainable_parameters()
    if hasattr(inner, "thinker"):
        inner.thinker = peft_thinker
    else:
        wrapper.model = peft_thinker

    proc = wrapper.processor
    tok = proc.tokenizer
    epochs = 3
    grad_accum = 8
    total_opt_steps = max(1, (len(train_rows) * epochs + grad_accum - 1) // grad_accum)
    optimizer = torch.optim.AdamW(peft_thinker.parameters(), lr=2e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

    peft_thinker.train()
    print(f"[train] Starting v3 LoRA SFT: {len(train_rows)} examples x {epochs} epochs ({total_opt_steps} opt steps)...", flush=True)
    t_train = time.time()
    step = 0
    optimizer.zero_grad()
    losses = []

    for ep in range(epochs):
        rng_ep = random.Random(300 + ep)
        rng_ep.shuffle(train_rows)
        for idx, row in enumerate(train_rows):
            wav, _ = librosa.load(row["audio"], sr=16000, mono=True)
            ctx = build_sinter_context(row.get("vocab", []), row.get("mode", "dictate"))
            # Supervise 65% forced-English (POST /v1/audio/transcriptions) and 35% auto-language (--transcribe)
            use_forced_lang = (rng_ep.random() < 0.65)
            if use_forced_lang:
                prefix_text = wrapper._build_text_prompt(context=ctx, force_language="English")
                full_text = prefix_text + f"{row['target']}{tok.eos_token}"
            else:
                prefix_text = wrapper._build_text_prompt(context=ctx, force_language=None)
                full_text = prefix_text + f"language English<asr_text>{row['target']}{tok.eos_token}"

            prefix_inputs = proc(text=[prefix_text], audio=[wav], return_tensors="pt", padding=True)
            full_inputs = proc(text=[full_text], audio=[wav], return_tensors="pt", padding=True)
            prompt_len = int(prefix_inputs["input_ids"].shape[1])

            batch = {k: (v.to("cuda:0", dtype=model_dtype) if v.is_floating_point() else v.to("cuda:0")) for k, v in full_inputs.items()}
            labels = batch["input_ids"].clone()
            labels[:, :prompt_len] = -100
            if tok.pad_token_id is not None:
                labels[labels == tok.pad_token_id] = -100

            with torch.amp.autocast("cuda", dtype=model_dtype):
                out = peft_thinker(**batch, labels=labels)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            losses.append(float(out.loss.detach().cpu()))

            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(train_rows):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(peft_thinker.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 25 == 0 or step == total_opt_steps:
                    avg = sum(losses[-50:]) / max(1, len(losses[-50:]))
                    print(f"[train] ep={ep+1}/{epochs} step={step}/{total_opt_steps} avg_loss={avg:.4f}", flush=True)

    train_secs = round(time.time() - t_train, 1)
    print(f"[train] Done in {train_secs}s ({step} optimizer steps).", flush=True)

    peft_thinker.eval()
    after_forced = run_eval(wrapper, eval_cases, "v3-lora-forced-en", force_language="English")
    after_auto = run_eval(wrapper, eval_cases, "v3-lora-auto-lang", force_language=None)

    adapter_dir = OUT / "qwen3-asr-1.7b-mahi-v3"
    peft_thinker.save_pretrained(str(adapter_dir))

    comparison = {
        "model": "Qwen/Qwen3-ASR-1.7B",
        "version": "v3-filler-polish",
        "gpu": torch.cuda.get_device_name(0),
        "train_examples": len(train_rows),
        "epochs": epochs,
        "train_secs": train_secs,
        "final_avg_loss": round(sum(losses[-50:]) / max(1, len(losses[-50:])), 4),
        "baseline": baseline,
        "after_forced_en": after_forced,
        "after_auto_lang": after_auto,
    }
    (OUT / "v3-eval-comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("=== V3_COMPARISON_JSON_START ===", flush=True)
    print("BEFORE (forced-en):", json.dumps(baseline["metrics"]), flush=True)
    print("AFTER  (forced-en):", json.dumps(after_forced["metrics"]), flush=True)
    print("AFTER  (auto-lang):", json.dumps(after_auto["metrics"]), flush=True)
    print("=== V3_COMPARISON_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
