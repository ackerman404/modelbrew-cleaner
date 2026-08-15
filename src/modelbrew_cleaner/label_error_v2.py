"""Label-error detection via judge/rule disagreement.

Inspired by Cleanlab's 'confident learning': when a trained model disagrees
with the human label on a row, the label is more likely wrong than the model.
We apply the same idea to dataset cleaning with two *different* quality
signals: the rule-based `quality_score` (deterministic, 0-100) and the LLM
`judge_score` (semantic, 1-10 → normalized to 0-100). When they disagree
by a threshold, the row is a label-error candidate.

The existing `label_errors.py` module is stub-level (Phase 2 placeholder).
This module is a legitimate V2 — still not as sophisticated as Cleanlab's
cross-validated models, but a real signal users can act on.

This module is FREE: it consumes judge_score that was already computed
during `enable_llm_judge`. No additional LLM calls. Run it once after
`score_rows` completes and you get label-error flags for free.

Public API:
  detect_label_errors_v2(rows, disagreement_threshold: float = 35.0)
    -> list[LabelErrorFinding]

  Mutates row.issues with a `likely_mislabeled` flag when judge and
  quality_score substantially disagree. Also stores the comparison in
  row.metadata['label_error'] for UI drill-down.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LabelErrorFinding:
    row_index: int
    quality_score: float
    judge_score: float       # normalized to 0-100 for apples-to-apples compare
    disagreement: float      # |quality - judge|; 0-100
    direction: str           # "quality_too_high" (judge says bad) or "quality_too_low" (judge says good)


def _normalize_judge_to_100(judge_1_to_10: Optional[float]) -> Optional[float]:
    """Judge emits 1-10. Quality_score is 0-100. Linear map: 1->0, 10->100.
    Preserves relative rank. 1 -> 0, 10 -> 100 means a 5.5 judge => 50 quality.
    """
    if judge_1_to_10 is None:
        return None
    return round((judge_1_to_10 - 1) * (100 / 9), 2)


def detect_label_errors_v2(
    rows,
    disagreement_threshold: float = 35.0,
) -> List[LabelErrorFinding]:
    """Flag rows where LLM judge and rule-based quality_score disagree by at
    least `disagreement_threshold` points on a 0-100 scale. Default threshold
    35 empirically balances precision (few false positives) against recall.

    Returns the list of findings. Mutates rows:
      - appends `likely_mislabeled` issue (severity=suggestion) for each finding
      - writes row.metadata['label_error'] = {...}

    No-op when a row has no judge_score or no quality_score (so this module
    silently does nothing until llm_judge has populated judge_score).
    """
    from modelbrew_cleaner.schemas import Issue, Severity

    findings: List[LabelErrorFinding] = []
    for row in rows:
        qs = getattr(row, "quality_score", None)
        js = getattr(row, "judge_score", None)
        if qs is None or js is None:
            continue
        js_100 = _normalize_judge_to_100(js)
        if js_100 is None:
            continue

        disagreement = abs(qs - js_100)
        if disagreement < disagreement_threshold:
            continue

        direction = "quality_too_high" if qs > js_100 else "quality_too_low"
        finding = LabelErrorFinding(
            row_index=row.row_index,
            quality_score=float(qs),
            judge_score=float(js_100),
            disagreement=round(disagreement, 2),
            direction=direction,
        )
        findings.append(finding)

        if direction == "quality_too_high":
            msg = (
                f"Rule-based quality {qs:.0f}/100 disagrees with judge "
                f"{js:.1f}/10 (≈{js_100:.0f}/100, Δ{disagreement:.0f}). "
                "Rule checks flagged few issues, but the LLM judge sees a "
                "semantic problem — likely mislabeled."
            )
        else:
            msg = (
                f"Rule-based quality {qs:.0f}/100 disagrees with judge "
                f"{js:.1f}/10 (≈{js_100:.0f}/100, Δ{disagreement:.0f}). "
                "Rule checks flagged many issues, but the LLM judge thinks "
                "the row is fine — likely false-positive flags on a good row."
            )

        row.issues.append(Issue(
            code="likely_mislabeled",
            severity=Severity.suggestion,
            message=msg,
            row_index=row.row_index,
            auto_fixable=False,
        ))
        row.metadata["label_error"] = {
            "quality_score": finding.quality_score,
            "judge_score_100": finding.judge_score,
            "judge_score_10": float(js),
            "disagreement": finding.disagreement,
            "direction": finding.direction,
        }

    return findings


def summarize_findings(findings: List[LabelErrorFinding]) -> dict:
    """Aggregate stats for UI cards."""
    if not findings:
        return {
            "total": 0,
            "quality_too_high": 0,
            "quality_too_low": 0,
            "max_disagreement": 0.0,
            "mean_disagreement": 0.0,
        }
    too_high = sum(1 for f in findings if f.direction == "quality_too_high")
    too_low = sum(1 for f in findings if f.direction == "quality_too_low")
    disagreements = [f.disagreement for f in findings]
    return {
        "total": len(findings),
        "quality_too_high": too_high,
        "quality_too_low": too_low,
        "max_disagreement": round(max(disagreements), 2),
        "mean_disagreement": round(sum(disagreements) / len(disagreements), 2),
    }
