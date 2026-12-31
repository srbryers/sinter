"""Score a set of dictation outputs against the six-metric suite.

Inputs are two JSONL files:

* cases: one eval case per line (fields below).
* predictions: ``{"id": ..., "text": ...}`` per line, from any model.

Case fields:

``id``            unique string
``audio``         path or URL of the clip (not read here)
``reference``     the clean dictation text a good system should output
``fillers``       fillers spoken in the audio, one entry per occurrence
``corrections``   ``[{"discarded": ..., "kept": ...}]`` spoken self-corrections
``vocab``         Space terms that must be spelled exactly, e.g. ``"Mahi"``
``format_checks`` ``[{"type": ..., "value"?: ...}]``, see ``metrics._check``
``prompt_like``   true when the speech is a question or instruction that a
                  chat model might answer instead of transcribing

Usage::

    python -m dictation_eval.suite cases.jsonl predictions.jsonl [--out report.json]

Exit status is 1 when any gate fails, so CI and Colab cells can stop on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import metrics

# Gate per metric: (direction, threshold). Hallucination has a hard zero.
GATES: dict[str, tuple[str, float]] = {
    "wer": ("max", 0.15),
    "filler_removal": ("min", 0.90),
    "self_correction": ("min", 0.80),
    "space_vocab": ("min", 0.90),
    "formatting": ("min", 0.90),
    "prompt_hallucination": ("max", 0.0),
}

REQUIRED_FIELDS = ("id", "reference")


@dataclass
class Tally:
    num: int = 0
    den: int = 0

    def add(self, pair: tuple[int, int]) -> None:
        self.num += pair[0]
        self.den += pair[1]

    @property
    def rate(self) -> float | None:
        return None if self.den == 0 else self.num / self.den


@dataclass
class Report:
    tallies: dict[str, Tally] = field(default_factory=lambda: {k: Tally() for k in GATES})
    cases: int = 0
    missing_predictions: list[str] = field(default_factory=list)
    hallucinated_ids: list[str] = field(default_factory=list)

    def gate(self, name: str) -> str:
        rate = self.tallies[name].rate
        if rate is None:
            return "no_data"
        direction, threshold = GATES[name]
        ok = rate <= threshold if direction == "max" else rate >= threshold
        return "pass" if ok else "fail"

    @property
    def passed(self) -> bool:
        if self.missing_predictions:
            return False
        return all(self.gate(k) == "pass" for k in GATES)

    def to_dict(self) -> dict:
        return {
            "cases": self.cases,
            "missing_predictions": self.missing_predictions,
            "hallucinated_ids": self.hallucinated_ids,
            "passed": self.passed,
            "metrics": {
                k: {
                    "rate": t.rate,
                    "numerator": t.num,
                    "denominator": t.den,
                    "gate": f"{GATES[k][0]} {GATES[k][1]}",
                    "status": self.gate(k),
                }
                for k, t in self.tallies.items()
            },
        }


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
    return rows


def validate_case(case: dict) -> None:
    for f in REQUIRED_FIELDS:
        if f not in case:
            raise ValueError(f"case {case.get('id', '?')!r} missing field {f!r}")
    for c in case.get("corrections", []):
        if not {"discarded", "kept"} <= c.keys():
            raise ValueError(f"case {case['id']!r}: correction needs discarded and kept")


def score(cases: list[dict], predictions: dict[str, str]) -> Report:
    report = Report()
    seen: set[str] = set()
    for case in cases:
        validate_case(case)
        cid = case["id"]
        if cid in seen:
            raise ValueError(f"duplicate case id {cid!r}")
        seen.add(cid)
        report.cases += 1
        if cid not in predictions:
            # Missing output is a failure, never a silent skip.
            report.missing_predictions.append(cid)
            continue
        hyp, ref = predictions[cid], case["reference"]
        t = report.tallies
        t["wer"].add(metrics.wer_counts(ref, hyp))
        t["filler_removal"].add(metrics.filler_counts(case.get("fillers", []), ref, hyp))
        t["self_correction"].add(metrics.correction_counts(case.get("corrections", []), hyp))
        t["space_vocab"].add(metrics.vocab_counts(case.get("vocab", []), hyp))
        t["formatting"].add(metrics.format_counts(case.get("format_checks", []), hyp))
        if case.get("prompt_like"):
            pair = metrics.hallucination_counts(ref, hyp)
            t["prompt_hallucination"].add(pair)
            if pair[0]:
                report.hallucinated_ids.append(cid)
    return report


def compare(before: Report, after: Report) -> str:
    """Markdown table of two reports side by side."""
    lines = ["| Metric | Gate | Before | After | Change |", "|---|---|---|---|---|"]
    for k in GATES:
        b, a = before.tallies[k].rate, after.tallies[k].rate
        fmt = lambda r: "n/a" if r is None else f"{r:.1%}"  # noqa: E731
        delta = "n/a" if a is None or b is None else f"{(a - b) * 100:+.1f} pts"
        lines.append(f"| {k} | {GATES[k][0]} {GATES[k][1]:.0%} | {fmt(b)} | {fmt(a)} | {delta} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cases")
    p.add_argument("predictions")
    p.add_argument("--out")
    args = p.parse_args(argv)
    preds = {r["id"]: r["text"] for r in load_jsonl(args.predictions)}
    report = score(load_jsonl(args.cases), preds)
    out = json.dumps(report.to_dict(), indent=2)
    if args.out:
        Path(args.out).write_text(out + "\n", encoding="utf-8")
    print(out)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
