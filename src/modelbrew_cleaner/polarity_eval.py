"""KS-C-3 polarity-judge regression harness.

Loads a labeled JSONL (built from Argilla `argilla/distilabel-intel-orca-dpo-pairs`
filtered by `status`), runs the production POLARITY_PROMPT against each row via
the existing judge backend, and reports precision / recall / F1 on the
`swapped` label plus precision / recall on `tie`.

Used to:
  - Tune the swap threshold (default <= -0.5) against a held-out set.
  - Measure prompt regressions before changing POLARITY_PROMPT.
  - Surface the abstention rate when the ensemble path is enabled.

Output: JSON report at data/regression/polarity_eval_<timestamp>.json.

Ground truth is Argilla's `status` column, itself produced by GPT-4-turbo
labeling — so this is judge-vs-judge agreement, NOT human gold. The internal
provenance doc at .planning/rt_validation_2026_05_01/POLARITY_EVAL_DOC.md
explains why we frame the headline number as "high-confidence inversion
verdicts" rather than recall %.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from modelbrew_cleaner.preference_pairs import (
    POLARITY_PROMPT,
    MAX_CHARS_PER_SIDE,
    _parse_polarity,
)
from modelbrew_cleaner.llm_judge import resolve_provider, _make_client, _call_judge


def _load_labeled(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _swap_invariant_polarity(provider: str, client, prompt: str, chosen: str, rejected: str) -> Optional[float]:
    """Mirror of preference_pairs._score_one's inner swap-invariant scoring,
    minus the per-pair / pass-budget timeout machinery (the harness runs
    sequentially so we don't need it)."""
    def _call(side_a: str, side_b: str) -> Optional[Tuple]:
        p = (POLARITY_PROMPT
            .replace("<<PROMPT>>", (prompt or "(no prompt provided)")[:MAX_CHARS_PER_SIDE])
            .replace("<<SIDE_A>>", side_a[:MAX_CHARS_PER_SIDE])
            .replace("<<SIDE_B>>", side_b[:MAX_CHARS_PER_SIDE])
        )
        try:
            text = _call_judge(provider, client, p, max_tokens=400)
            return _parse_polarity(text)
        except Exception:
            return None

    res1 = _call(chosen, rejected)
    res2 = _call(rejected, chosen)
    polarities: List[float] = []
    if res1 is not None:
        polarities.append(res1[0])
    if res2 is not None:
        polarities.append(-res2[0])
    if not polarities:
        return None
    return sum(polarities) / len(polarities)


def _confusion_at_threshold(scored: List[Tuple[str, Optional[float]]], threshold: float) -> Dict[str, int]:
    """For a given swap threshold, count TP/FP/FN/TN against the labels.

    Positive class = `swapped`. Negative class = anything else (`unchanged`,
    `tie`, `low_quality`, ...). Rows where the judge produced no polarity are
    counted as `abstain` and excluded from precision/recall denominators.
    """
    tp = fp = fn = tn = abstain = 0
    for label, polarity in scored:
        if polarity is None:
            abstain += 1
            continue
        predicted_swapped = polarity <= threshold
        actual_swapped = label == "swapped"
        if predicted_swapped and actual_swapped:
            tp += 1
        elif predicted_swapped and not actual_swapped:
            fp += 1
        elif not predicted_swapped and actual_swapped:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "abstain": abstain}


def _prf(c: Dict[str, int]) -> Dict[str, float]:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _tie_metrics(scored: List[Tuple[str, Optional[float]]]) -> Dict[str, float]:
    """Precision + recall on the `tie` label. We predict tie when |polarity| < 0.5."""
    tp = fp = fn = 0
    for label, polarity in scored:
        if polarity is None:
            continue
        predicted_tie = abs(polarity) < 0.5
        actual_tie = label == "tie"
        if predicted_tie and actual_tie:
            tp += 1
        elif predicted_tie and not actual_tie:
            fp += 1
        elif not predicted_tie and actual_tie:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"tie_precision": round(precision, 4), "tie_recall": round(recall, 4)}


def evaluate(labeled_jsonl_path: str, out_dir: str = "data/regression") -> Dict[str, Any]:
    """Run POLARITY_PROMPT against each labeled row and write a JSON report.

    Returns the report dict.
    """
    provider = resolve_provider()
    if provider is None:
        raise RuntimeError("no judge provider configured (set GEMINI_API_KEY or ANTHROPIC_API_KEY)")
    client = _make_client(provider)

    rows = _load_labeled(labeled_jsonl_path)
    if not rows:
        raise ValueError(f"no rows loaded from {labeled_jsonl_path}")

    scored: List[Tuple[str, Optional[float]]] = []
    started = time.time()
    for i, r in enumerate(rows):
        label = str(r.get("status") or r.get("label") or "").strip().lower()
        prompt = r.get("prompt") or r.get("input") or ""
        chosen = r.get("chosen") or ""
        rejected = r.get("rejected") or ""
        if isinstance(chosen, list):
            chosen = "\n".join(str(m.get("content", "")) for m in chosen if isinstance(m, dict))
        if isinstance(rejected, list):
            rejected = "\n".join(str(m.get("content", "")) for m in rejected if isinstance(m, dict))
        polarity = _swap_invariant_polarity(provider, client, str(prompt), str(chosen), str(rejected))
        scored.append((label, polarity))
        if (i + 1) % 25 == 0:
            print(f"  scored {i + 1}/{len(rows)} ({time.time() - started:.0f}s)")

    # Threshold sweep -1.5 to -0.3 in 0.1 steps
    sweep: List[Dict[str, Any]] = []
    best = None
    t = -1.5
    while t <= -0.299:
        threshold = round(t, 2)
        c = _confusion_at_threshold(scored, threshold)
        prf = _prf(c)
        entry = {"threshold": threshold, **c, **prf}
        sweep.append(entry)
        if best is None or prf["f1"] > best["f1"]:
            best = entry
        t += 0.1

    tie = _tie_metrics(scored)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"polarity_eval_{timestamp}.json")
    report = {
        "timestamp": timestamp,
        "labeled_set": labeled_jsonl_path,
        "n_rows": len(rows),
        "n_scored": sum(1 for _, p in scored if p is not None),
        "n_abstain": sum(1 for _, p in scored if p is None),
        "label_counts": _count_labels(scored),
        "threshold_sweep": sweep,
        "best_threshold": best,
        "tie_metrics": tie,
        "provider": provider,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {report_path}")
    print(f"best F1 threshold = {best['threshold']} (P={best['precision']}, R={best['recall']}, F1={best['f1']})")
    return report


def _count_labels(scored: List[Tuple[str, Optional[float]]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for label, _ in scored:
        counts[label] = counts.get(label, 0) + 1
    return counts


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Polarity judge regression harness (KS-C-3)")
    parser.add_argument("labeled_jsonl", help="path to labeled regression set, e.g. data/regression/polarity_orca_v1.jsonl")
    parser.add_argument("--out-dir", default="data/regression")
    args = parser.parse_args()
    evaluate(args.labeled_jsonl, out_dir=args.out_dir)
