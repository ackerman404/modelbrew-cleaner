"""Base-model-aware dataset fit scoring.

Different base models have different sweet spots for training data. A row that's
great data for Gemma-2-9B (long, nuanced prose) may be poor data for TinyLlama
(too long, gets truncated). A terse SQL-answer row is fine for a code model and
wastes a general model.

This module is a LEGIBLE scorer: it returns per-row fit scores with named
reasons, so the UI can surface "28 rows are a poor fit for TinyLlama because
their output exceeds 1024 tokens — consider splitting them."

Not in common competitors — Cleanlab / Lilac / Predibase / OpenPipe treat data
quality as model-agnostic. The base model is a variable only at *training*
time, not cleaning time. Moving this forward to cleaning saves a round-trip.

Public API:
    available_profiles() -> list[str]
    profile_for(model_key: str) -> ModelProfile | None
    score_model_fit(row, base_model: str) -> FitScore  (reasons + [0,1] score)
    score_rows_for_model(rows, base_model: str, flag_threshold: float = 0.4)
        -> {row_index: FitScore}  (also appends 'poor_model_fit' issues to rows)

All scoring is pure-Python; no imports of heavyweight deps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelProfile:
    """Metadata for one base model."""
    key: str
    display_name: str
    param_count_b: float
    context_tokens: int
    # Output length sweet spot (in approx tokens). Rows far outside get flagged.
    min_output_tokens: int
    max_output_tokens: int
    # Preferred domain tags (strings that appear in dataset text)
    preferred_domains: List[str] = field(default_factory=list)
    # Known weaknesses — flagged at scoring time as "not ideal for this model"
    weaknesses: List[str] = field(default_factory=list)
    # One-line practical note shown in UI hovers.
    note: str = ""


# Curated profiles for ModelBrew's active 2026-04 training lineup + a few
# common base models users ask about. Numbers come from the published model
# cards; we intentionally quote conservative values rather than max-theoretical.
_PROFILES: Dict[str, ModelProfile] = {
    "tinyllama-1.1b": ModelProfile(
        key="tinyllama-1.1b",
        display_name="TinyLlama 1.1B",
        param_count_b=1.1,
        context_tokens=2048,
        min_output_tokens=10,
        max_output_tokens=1024,
        preferred_domains=["simple-qa", "classification", "short-summarization"],
        weaknesses=["multi-step reasoning", "long-context retrieval", "code >100 lines"],
        note="Small model — keep rows short and specific. Truncates badly past ~1k-token outputs.",
    ),
    "mistral-7b": ModelProfile(
        key="mistral-7b",
        display_name="Mistral 7B Instruct",
        param_count_b=7.0,
        context_tokens=8192,
        min_output_tokens=20,
        max_output_tokens=2048,
        preferred_domains=["general-qa", "summarization", "rewriting", "rag"],
        weaknesses=["math beyond algebra", "non-English fluency"],
        note="Balanced mid-size model. Good baseline for most SFT tasks.",
    ),
    "saul-7b": ModelProfile(
        key="saul-7b",
        display_name="Saul-7B (legal)",
        param_count_b=7.0,
        context_tokens=8192,
        min_output_tokens=30,
        max_output_tokens=3000,
        preferred_domains=["legal", "case-law", "contracts", "regulatory"],
        weaknesses=["code", "math", "non-legal chit-chat"],
        note="Legal-domain tuned. SFT data should reflect legal register; generic chit-chat dilutes the specialization.",
    ),
    "qwen3-8b": ModelProfile(
        key="qwen3-8b",
        display_name="Qwen3 8B",
        param_count_b=8.0,
        context_tokens=32768,
        min_output_tokens=20,
        max_output_tokens=4000,
        preferred_domains=["multilingual", "reasoning", "code", "math"],
        weaknesses=[],
        note="Strong multilingual + reasoning. Handles longer outputs well.",
    ),
    "gemma-2-9b": ModelProfile(
        key="gemma-2-9b",
        display_name="Gemma 2 9B",
        param_count_b=9.0,
        context_tokens=8192,
        min_output_tokens=20,
        max_output_tokens=2500,
        preferred_domains=["general-qa", "summarization", "analysis"],
        weaknesses=["very long-form creative writing"],
        note="Solid mid-size general model. Keep reasoning chains under ~2500 tokens.",
    ),
    "llama-3.1-8b": ModelProfile(
        key="llama-3.1-8b",
        display_name="Llama 3.1 8B Instruct",
        param_count_b=8.0,
        context_tokens=131072,
        min_output_tokens=20,
        max_output_tokens=4000,
        preferred_domains=["general-qa", "reasoning", "rag", "code", "math"],
        weaknesses=["very-low-resource languages"],
        note="Strong general model with huge context. Most forgiving target in the lineup.",
    ),
}

# Aliases — users often name a base model several ways. Normalize into profile keys.
_ALIASES: Dict[str, str] = {
    "tinyllama": "tinyllama-1.1b",
    "tinyllama-1.1b-chat-v1.0": "tinyllama-1.1b",
    "mistral": "mistral-7b",
    "mistral-7b-instruct-v0.2": "mistral-7b",
    "mistralai/mistral-7b-instruct-v0.2": "mistral-7b",
    "saul": "saul-7b",
    "saulml-7b-instruct": "saul-7b",
    "equall/saul-7b-instruct-v1": "saul-7b",
    "qwen3": "qwen3-8b",
    "qwen": "qwen3-8b",
    "qwen/qwen3-8b": "qwen3-8b",
    "gemma2": "gemma-2-9b",
    "gemma-2-9b-it": "gemma-2-9b",
    "google/gemma-2-9b": "gemma-2-9b",
    "llama3.1": "llama-3.1-8b",
    "llama": "llama-3.1-8b",
    "meta-llama/llama-3.1-8b-instruct": "llama-3.1-8b",
}


def available_profiles() -> List[str]:
    """Return list of canonical profile keys."""
    return list(_PROFILES.keys())


def profile_for(model_key: str) -> Optional[ModelProfile]:
    """Look up a profile by any alias or canonical key. None if unknown."""
    if not model_key:
        return None
    key = model_key.strip().lower()
    resolved = _ALIASES.get(key, key)
    return _PROFILES.get(resolved)


@dataclass
class FitScore:
    """Per-row fit assessment for a given base model."""
    score: float  # [0, 1]; 1 = ideal fit
    reasons: List[str] = field(default_factory=list)  # why not 1.0
    model_key: str = ""


def _token_estimate_from_text(text: str) -> int:
    """Cheap char-based token estimator (≈4 chars/token). Consistent with
    validators' heuristic so the two modules agree on length judgements."""
    return max(1, len(text) // 4)


def _keyword_hit(keyword: str, text_lc: str) -> bool:
    """Whole-word keyword match. Splits multi-word keywords on whitespace and
    requires EVERY token to appear with word boundaries; avoids false positives
    like 'math' matching 'mathematics'."""
    tokens = [t for t in re.split(r"\s+", keyword.lower().strip()) if t]
    if not tokens:
        return False
    return all(re.search(rf"\b{re.escape(tok)}\b", text_lc) for tok in tokens)


def score_model_fit(row, base_model: str) -> FitScore:
    """Score a single row's fit against a target base model.

    Starts at 1.0 and subtracts for known penalties. Penalties:
      - output exceeds max_output_tokens          -0.3
      - output shorter than min_output_tokens      -0.2
      - combined row exceeds context_tokens        -0.5  (cannot train at all)
      - row topic hits a listed weakness           -0.2 per distinct match
      - row touches preferred_domain               +0.1 bonus (capped at 1.0)

    Returns a FitScore with `reasons` listing what triggered each delta.
    """
    profile = profile_for(base_model)
    if profile is None:
        return FitScore(score=0.5, reasons=[f"Unknown base model '{base_model}'"], model_key=base_model)

    from modelbrew_cleaner.text_utils import extract_instruction, extract_output

    instr = (extract_instruction(row) or "")
    out = (extract_output(row) or "")
    instr_tok = _token_estimate_from_text(instr)
    out_tok = _token_estimate_from_text(out)
    total_tok = instr_tok + out_tok

    score = 1.0
    reasons: List[str] = []

    # Context overflow means the row cannot train at all — penalty deep enough
    # to always drop below the default 0.4 flag threshold on its own.
    if total_tok > profile.context_tokens:
        score -= 0.7
        reasons.append(
            f"row ~{total_tok} tokens exceeds {profile.display_name}'s {profile.context_tokens}-token context"
        )

    if out_tok > profile.max_output_tokens:
        score -= 0.3
        reasons.append(
            f"output ~{out_tok} tokens > {profile.display_name} recommended max {profile.max_output_tokens}"
        )
    elif out_tok < profile.min_output_tokens:
        score -= 0.2
        reasons.append(
            f"output ~{out_tok} tokens < {profile.display_name} recommended min {profile.min_output_tokens}"
        )

    # Light-weight topic match via whole-word regex — plain substring matching
    # false-positives on e.g. "math" inside "mathematics" or "aftermath".
    text_lc = (instr + " " + out).lower()
    hit_weaknesses = 0
    for w in profile.weaknesses:
        if _keyword_hit(w, text_lc):
            hit_weaknesses += 1
            reasons.append(f"content appears to involve '{w}' — {profile.display_name} is weak here")
    score -= 0.2 * hit_weaknesses

    preferred_hit = any(_keyword_hit(d, text_lc) for d in profile.preferred_domains)
    if preferred_hit:
        # Small bonus — capped so we don't push above 1.0.
        score = min(1.0, score + 0.1)
        reasons.append(f"content aligns with {profile.display_name}'s preferred domains")

    score = max(0.0, min(1.0, score))
    return FitScore(score=round(score, 3), reasons=reasons, model_key=profile.key)


def score_rows_for_model(
    rows,
    base_model: str,
    flag_threshold: float = 0.4,
) -> Dict[int, FitScore]:
    """Score every row against a base model. Mutates rows to add a
    `poor_model_fit` warning for rows below `flag_threshold` and stores the
    numeric fit score in `row.metadata["model_fit"]` for UI surfacing.

    Returns {row_index: FitScore} for convenience (e.g. unit-test assertions).
    No-op if base_model doesn't resolve to a known profile.
    """
    profile = profile_for(base_model)
    if profile is None or not rows:
        return {}

    from modelbrew_cleaner.schemas import Issue, Severity

    out: Dict[int, FitScore] = {}
    for row in rows:
        fit = score_model_fit(row, base_model)
        out[row.row_index] = fit
        # Persist in metadata — stays out of the pydantic schema (same pattern
        # as the existing `needs_review` flag).
        row.metadata["model_fit"] = {
            "model_key": fit.model_key,
            "score": fit.score,
            "reasons": list(fit.reasons),
        }
        if fit.score < flag_threshold:
            reason_str = "; ".join(fit.reasons[:2]) or "poor fit for target model"
            row.issues.append(Issue(
                code="poor_model_fit",
                severity=Severity.suggestion,
                message=f"Poor fit for {profile.display_name} (score {fit.score:.2f}): {reason_str}",
                row_index=row.row_index,
            ))
    return out
