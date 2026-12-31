"""Six dictation metrics, stdlib only so they run anywhere (laptop, CI, Colab).

Every metric takes one eval case (see ``schema.py``) plus the model's text and
returns raw counts. Counts are summed across the suite before dividing, so a
long clip weighs more than a short one and an empty category reports ``None``
instead of a fake perfect score.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)*")


def normalize_words(text: str) -> list[str]:
    """Lowercase, strip accents and punctuation, split into words."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w.replace("’", "'") for w in _WORD_RE.findall(text.lower())]


@dataclass(frozen=True)
class Alignment:
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def align(reference: list[str], hypothesis: list[str]) -> Alignment:
    """Levenshtein alignment over words with an S/D/I breakdown."""
    n, m = len(reference), len(hypothesis)
    # cost[i][j] = (total, subs, dels, ins) for reference[:i] vs hypothesis[:j]
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                cur.append(prev[j - 1])
                continue
            s, d, a = prev[j - 1], prev[j], cur[j - 1]
            options = (
                (s[0] + 1, s[1] + 1, s[2], s[3]),
                (d[0] + 1, d[1], d[2] + 1, d[3]),
                (a[0] + 1, a[1], a[2], a[3] + 1),
            )
            cur.append(min(options))
        prev = cur
    total, subs, dels, ins = prev[m]
    assert total == subs + dels + ins
    return Alignment(subs, dels, ins, n)


def _count_phrase(words: list[str], phrase: str) -> int:
    target = normalize_words(phrase)
    if not target:
        return 0
    k = len(target)
    return sum(1 for i in range(len(words) - k + 1) if words[i : i + k] == target)


def _contains_phrase(words: list[str], phrase: str) -> bool:
    return _count_phrase(words, phrase) > 0


# 1. Word error rate -------------------------------------------------------


def wer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (edits, reference words)."""
    a = align(normalize_words(reference), normalize_words(hypothesis))
    return a.edits, a.ref_words


# 2. Filler removal --------------------------------------------------------


def filler_counts(fillers: list[str], reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (fillers removed, fillers spoken).

    ``fillers`` lists each filler spoken in the audio, repeated per occurrence.
    A filler counts as left in when the output contains more of it than the
    clean reference does, so a real "like" in the reference is not penalised.
    """
    spoken: dict[str, int] = {}
    for f in fillers:
        key = " ".join(normalize_words(f))
        if key:
            spoken[key] = spoken.get(key, 0) + 1
    ref_w, hyp_w = normalize_words(reference), normalize_words(hypothesis)
    total = sum(spoken.values())
    leftover = 0
    for phrase, n in spoken.items():
        extra = _count_phrase(hyp_w, phrase) - _count_phrase(ref_w, phrase)
        leftover += min(max(extra, 0), n)
    return total - leftover, total


# 3. Self-corrections ------------------------------------------------------


def correction_counts(corrections: list[dict], hypothesis: str) -> tuple[int, int]:
    """Return (corrections resolved, corrections spoken).

    Each correction is ``{"discarded": "...", "kept": "..."}``: the speaker said
    the discarded words, then corrected to the kept words. Resolved means the
    kept words appear and the discarded words do not.
    """
    hyp_w = normalize_words(hypothesis)
    ok = sum(
        1
        for c in corrections
        if _contains_phrase(hyp_w, c["kept"]) and not _contains_phrase(hyp_w, c["discarded"])
    )
    return ok, len(corrections)


# 4. Space vocabulary ------------------------------------------------------


def vocab_counts(terms: list[str], hypothesis: str) -> tuple[int, int]:
    """Return (terms spelled exactly, terms expected). Case and spelling matter."""
    hits = 0
    for t in terms:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])"
        if re.search(pattern, hypothesis):
            hits += 1
    return hits, len(terms)


# 5. Formatting ------------------------------------------------------------


def _check(check: dict, hypothesis: str) -> bool:
    kind = check["type"]
    text = hypothesis.strip()
    if kind == "sentence_case":
        return bool(text) and text[0].isupper()
    if kind == "terminal_punctuation":
        return bool(text) and text[-1] in ".?!"
    if kind == "no_double_space":
        return "  " not in hypothesis
    if kind == "contains":
        return check["value"] in hypothesis
    if kind == "not_contains":
        return check["value"] not in hypothesis
    if kind == "line_count":
        return len([ln for ln in text.splitlines() if ln.strip()]) == check["value"]
    raise ValueError(f"unknown formatting check type: {kind!r}")


def format_counts(checks: list[dict], hypothesis: str) -> tuple[int, int]:
    """Return (checks passed, checks run)."""
    return sum(1 for c in checks if _check(c, hypothesis)), len(checks)


# 6. Prompt-answering hallucination ----------------------------------------

# Thresholds for "the model answered or added content instead of transcribing".
# A clean transcript of a spoken question has very few inserted words; an answer
# adds a sentence or more. Both thresholds must trip, so one stray word on a
# three-word clip is not flagged.
HALLUCINATION_MIN_INSERTED = 4
HALLUCINATION_INSERT_RATIO = 0.3


def is_hallucinated(reference: str, hypothesis: str) -> bool:
    a = align(normalize_words(reference), normalize_words(hypothesis))
    ratio = a.insertions / max(a.ref_words, 1)
    return a.insertions >= HALLUCINATION_MIN_INSERTED and ratio >= HALLUCINATION_INSERT_RATIO


def hallucination_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (hallucinated, 1) for one prompt-like clip."""
    return int(is_hallucinated(reference, hypothesis)), 1
