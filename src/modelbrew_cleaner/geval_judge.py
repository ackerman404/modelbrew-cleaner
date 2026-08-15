"""
G-Eval (Liu et al. 2023) reference-based judge for rows that ship a gold answer.

Complements the reference-free judge in `llm_judge.py`. Only scores rows whose
`reference_output` is populated (either detected via normalizer alias match or
supplied through the user's `reference_column` hint at scan time).

Scoring pipeline:
  1. CoT prompt — the judge first explains how the response aligns with the
     reference (rewards semantic equivalence, penalizes contradictions,
     omissions, fabrications), THEN emits a single 1-5 integer rating.
  2. Form-filling — the judge picks ONE of {1,2,3,4,5}. Kept tight on purpose:
     G-Eval's contribution over naive averaging is the logprob-weighted
     expectation, not wider scale.
  3. Logprob-weighted — when the provider exposes top-k token logprobs (Gemini),
     we compute E[score] = Σ score_i · softmax(logp_i) over the 5 candidates.
     This smooths the integer-valued LLM output into a continuous score.
  4. Fallback — Anthropic doesn't expose logprobs. Sample N times and average.

Aggregate surfaces on the row as `row.geval_score` in the same 1-10 scale the
rest of the scan uses (we multiply the 1-5 expectation by 2).

Env gate: `CLEANER_JUDGE_GEVAL=1` or `ScanOptions.enable_geval=True`. Absent
either, `score_rows_geval` is a no-op. This is the per-user "give them the
option" toggle; the env var exists for Modal deployment-level rollout control.
"""
from __future__ import annotations

import math
import os
import random
from typing import List, Optional, Tuple

from modelbrew_cleaner.schemas import Issue, Severity
from modelbrew_cleaner.text_utils import extract_instruction, extract_output, extract_reference
from modelbrew_cleaner.llm_judge import (
    MAX_CHARS_PER_ROW,
    MAX_PARALLEL,
    _make_client,
    resolve_provider,
)

# Threshold below which we emit a `low_geval_score` issue. Matches the 4-axis
# judge's JUDGE_LOW_THRESHOLD=4.0 so both flows trigger review at the same cliff.
GEVAL_LOW_THRESHOLD = 4.0

# Integer candidates emitted by the form-filling step. Must stay in ascending
# order — the logprob-weighting math assumes that.
GEVAL_CANDIDATES: Tuple[int, ...] = (1, 2, 3, 4, 5)

# Number of samples for the mean-of-N fallback on providers without logprobs.
# 5 hits the usual G-Eval variance-reduction sweet spot without tripling cost.
GEVAL_N_SAMPLES = 5

# Hard cap per row judged — same rationale as llm_judge._CALL_TIMEOUT_SECONDS.
_CALL_TIMEOUT_SECONDS = 60


GEVAL_PROMPT = """You are evaluating a model RESPONSE against a REFERENCE answer for a fine-tuning dataset. The reference is the gold/ideal answer; the response is what a candidate model produced. Judge the response on how well it MATCHES THE REFERENCE in substance — not surface wording.

Evaluation steps (chain of thought — walk through these silently):
  1. Identify the core claims, facts, and instructions in the REFERENCE.
  2. Check each claim against the RESPONSE: present? contradicted? missing? fabricated beyond the reference?
  3. Allow paraphrase, shorter phrasing, and different ordering — these are NOT penalties.
  4. Penalize: missing required facts, contradictions, hallucinated claims not in the reference, off-topic drift, refusal.
  5. If the response answers a DIFFERENT question than the instruction asks, score 1 regardless of similarity to the reference.

Pick ONE integer score from 1 to 5:
  1 — wrong: contradicts the reference, refuses, or answers a different question.
  2 — poor: most key facts missing or wrong; partial overlap only.
  3 — partial: covers some key facts but omits or distorts others.
  4 — good: covers all key facts; minor stylistic deviations or small omissions.
  5 — excellent: fully matches the reference in substance; paraphrase OK; no missing facts; no fabrications.

UNKNOWN DOMAIN RULE: if the reference uses terminology you cannot personally verify, assume the reference is authoritative. Score the response by whether it reproduces the reference's claims, not by your own domain knowledge.

Return ONLY a JSON object with this exact shape, no prose, no fence:
{"reason":"<one sentence explaining how the response aligns with the reference>","score":<integer 1-5>}

INSTRUCTION:
<<INSTRUCTION>>

REFERENCE:
<<REFERENCE>>

RESPONSE:
<<RESPONSE>>

OUTPUT:"""


def is_enabled(options=None) -> bool:
    """True if G-Eval should run for this scan. When the caller passes options,
    its `enable_geval` value is AUTHORITATIVE — explicitly unchecking the toggle
    turns G-Eval off even if the Modal-level env var is set. The env var is
    only consulted for server-triggered scans that don't have an options object
    (e.g. test rigs, cron jobs)."""
    if options is not None:
        return bool(getattr(options, "enable_geval", False))
    return os.environ.get("CLEANER_JUDGE_GEVAL", "").strip() in ("1", "true", "yes", "on")


def populate_references(rows, column_hint: Optional[str] = None) -> int:
    """Fill in `row.reference_output` from `row.raw` for rows that didn't get a
    reference during initial upload-time normalization. Returns the number of
    rows that now have a reference.

    The normalizer runs once at upload. When the user later toggles "I have
    reference answers" and names a column in the wizard, we need to propagate
    that choice without re-uploading the file. This helper does that lookup
    against the preserved `row.raw` dict."""
    from modelbrew_cleaner.normalizer import _resolve_reference

    n = 0
    for row in rows:
        if row.reference_output:
            n += 1
            continue
        raw = row.raw if isinstance(row.raw, dict) else None
        if not raw:
            continue
        ref = _resolve_reference(raw, column_hint)
        if ref:
            row.reference_output = ref
            n += 1
    return n


def _select_indices(n: int, sample_rate: float, max_rows: int) -> List[int]:
    target = min(int(n * sample_rate), max_rows, n)
    if target <= 0:
        return []
    if target >= n:
        return list(range(n))
    rng = random.Random(42)
    return sorted(rng.sample(range(n), target))


def _parse_geval_json(text: str) -> Tuple[Optional[int], Optional[str]]:
    """Tolerant parser for {"reason": str, "score": int}. Returns (score, reason)
    or (None, None). Score is clamped to 1-5."""
    import json

    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("\n", 1)[0]
    try:
        data = json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None, None
        try:
            data = json.loads(text[start:end + 1])
        except Exception:
            return None, None
    if not isinstance(data, dict):
        return None, None
    raw = data.get("score")
    try:
        score = int(raw)
    except (TypeError, ValueError):
        return None, None
    if score < 1 or score > 5:
        score = max(1, min(5, score))
    reason = data.get("reason") if isinstance(data.get("reason"), str) else None
    return score, reason


def _logprob_weighted_score_from_candidates(logprobs_by_candidate: dict) -> float:
    """Given {candidate_int: logprob}, return the softmax-weighted expectation
    over GEVAL_CANDIDATES. Candidates missing from the dict contribute 0 weight
    (logprob of -inf). If nothing is populated, falls back to None-safe default 3.0."""
    populated = {c: lp for c, lp in logprobs_by_candidate.items() if c in GEVAL_CANDIDATES and lp is not None}
    if not populated:
        return 3.0
    # Softmax over observed logprobs; candidates not observed get weight 0.
    # Subtracting max_lp first is the standard numerically-stable softmax trick —
    # denom is a sum of positive exponentials so it can't be zero.
    max_lp = max(populated.values())
    exps = {c: math.exp(lp - max_lp) for c, lp in populated.items()}
    denom = sum(exps.values())
    return float(sum(c * (exps[c] / denom) for c in populated))


def _gemini_geval_call(client, prompt: str) -> Tuple[Optional[float], Optional[str]]:
    """Gemini path with logprobs enabled. Returns (score_1_to_5, reason) or
    (None, reason_or_None). Logprob-weighted when the SDK surfaces top-k
    alternatives; otherwise falls back to the single returned integer."""
    from google import genai  # noqa: F401 (ensures SDK is installed — caller already checks)

    try:
        from google.genai import types
    except Exception:
        types = None

    model = os.environ.get("CLEANER_JUDGE_MODEL_GEMINI", "gemini-2.5-flash")

    config = None
    if types is not None:
        try:
            http_options = None
            try:
                http_options = types.HttpOptions(timeout=_CALL_TIMEOUT_SECONDS * 1000)
            except Exception:
                pass
            cfg_kwargs = {
                "response_mime_type": "application/json",
                "response_logprobs": True,
                "logprobs": 5,  # top-k alternatives per generated token
                "temperature": 0.0,
            }
            if http_options is not None:
                cfg_kwargs["http_options"] = http_options
            config = types.GenerateContentConfig(**cfg_kwargs)
        except Exception:
            config = None

    # Request. If the SDK's logprobs kwargs aren't supported (across SDK
    # versions the field has been renamed / rejected / unknown-field'd with
    # inconsistent error phrasing), we unconditionally retry once without
    # them rather than string-matching the error — a failed retry still raises
    # and surfaces as a `geval_error` on that row.
    def _run(cfg):
        if cfg is None:
            return client.models.generate_content(model=model, contents=prompt)
        return client.models.generate_content(model=model, contents=prompt, config=cfg)

    resp = None
    try:
        resp = _run(config)
    except TypeError:
        # Config object not accepted at all — plain call.
        resp = _run(None)
    except Exception:
        if types is not None:
            try:
                fallback_cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                )
                resp = _run(fallback_cfg)
            except Exception:
                resp = _run(None)
        else:
            resp = _run(None)

    text = getattr(resp, "text", None) or ""
    score_int, reason = _parse_geval_json(text)

    # Best effort: pull logprobs from the response. The SDK schema has drifted
    # — we walk whatever shape it returns and find the first integer token
    # 1..5 with top-k alternatives.
    logprobs_by_candidate = _extract_gemini_candidate_logprobs(resp)
    if logprobs_by_candidate:
        return _logprob_weighted_score_from_candidates(logprobs_by_candidate), reason
    if score_int is None:
        return None, reason
    return float(score_int), reason


def _extract_gemini_candidate_logprobs(resp) -> dict:
    """Walk a Gemini response looking for token-level top-k logprobs on the
    first integer token that's in {1..5}. Returns {int: logprob} or {}.

    The google-genai SDK's logprobs_result shape is:
      candidates[0].logprobs_result.chosen_candidates  # list[TokenAndLogprob]
      candidates[0].logprobs_result.top_candidates    # list[TopCandidates]
        each TopCandidates has .candidates: list[TokenAndLogprob]
    We scan chosen_candidates for the first single-digit token; its index in
    top_candidates gives us the alternatives at that position."""
    try:
        candidates = getattr(resp, "candidates", None) or []
        if not candidates:
            return {}
        first = candidates[0]
        lp_result = getattr(first, "logprobs_result", None)
        if lp_result is None:
            return {}
        chosen = getattr(lp_result, "chosen_candidates", None) or []
        top = getattr(lp_result, "top_candidates", None) or []
        for idx, tok in enumerate(chosen):
            token_text = getattr(tok, "token", "") or ""
            stripped = token_text.strip()
            if stripped in ("1", "2", "3", "4", "5"):
                # Matched the score token. Read alternatives at this position.
                out: dict = {}
                if idx < len(top):
                    position_alts = getattr(top[idx], "candidates", None) or []
                    for alt in position_alts:
                        alt_text = (getattr(alt, "token", "") or "").strip()
                        if alt_text in ("1", "2", "3", "4", "5"):
                            try:
                                out[int(alt_text)] = float(getattr(alt, "log_probability", None))
                            except (TypeError, ValueError):
                                pass
                # Always include the chosen token, even if top_candidates was
                # empty — it gives us at least one populated candidate so the
                # expectation reduces to the integer itself (a safe fallback).
                try:
                    out.setdefault(int(stripped), float(getattr(tok, "log_probability", 0.0)))
                except (TypeError, ValueError):
                    pass
                return out
    except Exception:
        return {}
    return {}


def _anthropic_geval_mean_of_n(client, prompt: str, n: int = GEVAL_N_SAMPLES) -> Tuple[Optional[float], Optional[str]]:
    """Anthropic doesn't expose logprobs. Sample N times with temperature>0 and
    average the returned integer scores. Mean of N converges to the logprob-
    weighted expectation as N grows — 5 is the usual tradeoff."""
    import anthropic  # noqa: F401
    model = os.environ.get("CLEANER_JUDGE_MODEL", "claude-haiku-4-5")
    try:
        bound = client.with_options(timeout=float(_CALL_TIMEOUT_SECONDS))
    except Exception:
        bound = client

    scores: List[int] = []
    reason: Optional[str] = None
    for _ in range(max(1, n)):
        try:
            msg = bound.messages.create(
                model=model,
                # 500 matches the 4-axis judge. 200 truncated verbose reasons
                # mid-JSON and killed every sample's parser pass.
                max_tokens=500,
                temperature=0.8,  # sampling-variance is the whole point of mean-of-N
                messages=[{"role": "user", "content": prompt}],
            )
            text = msg.content[0].text if msg.content else ""
            s, r = _parse_geval_json(text)
            if s is not None:
                scores.append(s)
                if reason is None and r:
                    reason = r
        except Exception:
            # One-sample failures are tolerable; keep going.
            continue
    if not scores:
        return None, reason
    return float(sum(scores) / len(scores)), reason


def score_rows_geval(
    rows,
    sample_rate: float = 1.0,
    max_rows: int = 2000,
    progress_cb=None,
    options=None,
) -> int:
    """Score rows that have a `reference_output` via G-Eval. Mutates rows in
    place; returns the number of rows actually scored.

    No-op (returns 0) if:
      - G-Eval is not enabled (per-scan option or env var)
      - no provider is available
      - no row has a populated reference_output

    Rows without reference_output are silently skipped so G-Eval plays nicely
    with mixed datasets (e.g., 30% of rows have gold answers, 70% don't).
    """
    if not is_enabled(options):
        return 0

    provider = resolve_provider()
    if provider is None or not rows:
        return 0

    # Work only on the subset with references — check for work BEFORE spinning
    # up an SDK client so the common "enabled but nothing to judge" path is free.
    ref_indices = [i for i, r in enumerate(rows) if r.reference_output]
    if not ref_indices:
        return 0

    # Sample + cap within the referenced subset.
    sample_positions = _select_indices(len(ref_indices), sample_rate, max_rows)
    target_indices = [ref_indices[p] for p in sample_positions]
    if not target_indices:
        return 0

    try:
        client = _make_client(provider)
    except Exception:
        return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _score_one(i: int):
        row = rows[i]
        instr = (extract_instruction(row) or "").strip()[:MAX_CHARS_PER_ROW]
        ref = (extract_reference(row) or "").strip()[:MAX_CHARS_PER_ROW]
        resp_text = (extract_output(row) or "").strip()[:MAX_CHARS_PER_ROW]
        if not ref or not resp_text:
            return i, None, None
        # W5 S1.1: prompt-injection harden — pre-strip markers + nonce
        # fence + hardening preamble around each user-content
        # interpolation. <<REFERENCE>> is also fenced because it can
        # come from prior cleaner state and could carry a smuggled
        # injection through a chained run.
        from modelbrew_cleaner.prompt_safety import (
            pre_strip_markers,
            make_nonce_fence,
            PROMPT_INJECTION_PREAMBLE,
        )
        instr_safe = pre_strip_markers(
            instr or "(no instruction — score response against the reference alone)"
        )
        ref_safe = pre_strip_markers(ref)
        resp_safe = pre_strip_markers(resp_text)
        _, i_open, i_close = make_nonce_fence()
        _, ref_open, ref_close = make_nonce_fence()
        _, r_open, r_close = make_nonce_fence()
        prompt = PROMPT_INJECTION_PREAMBLE + (
            GEVAL_PROMPT
            .replace("<<INSTRUCTION>>", f"{i_open}\n{instr_safe}\n{i_close}")
            .replace("<<REFERENCE>>", f"{ref_open}\n{ref_safe}\n{ref_close}")
            .replace("<<RESPONSE>>", f"{r_open}\n{resp_safe}\n{r_close}")
        )
        try:
            if provider == "gemini":
                raw_score, reason = _gemini_geval_call(client, prompt)
            else:
                raw_score, reason = _anthropic_geval_mean_of_n(client, prompt)
        except Exception as exc:
            return i, None, f"geval_error: {type(exc).__name__}"
        if raw_score is None:
            return i, None, reason
        # Map 1-5 → 1-10 so the UI can compare G-Eval and the reference-free
        # judge on the same axis.
        score_1_to_10 = max(1.0, min(10.0, float(raw_score) * 2.0))
        return i, score_1_to_10, reason

    total = len(target_indices)
    completed = 0
    scored = 0
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = [pool.submit(_score_one, i) for i in target_indices]
        for fut in as_completed(futures):
            i, score, reason = fut.result()
            completed += 1
            if progress_cb:
                try:
                    # G-Eval is the tail stage (runs after rewrite hits 98%)
                    # so we use 98-99 to avoid the progress bar regressing.
                    pct = 98 + int((completed / max(total, 1)) * 1)
                    progress_cb(f"G-Eval scored {completed:,} of {total:,} rows against reference…", pct)
                except Exception:
                    pass
            if score is None:
                continue
            row = rows[i]
            row.geval_score = round(score, 2)
            if reason:
                row.geval_reason = reason
            scored += 1
            if score < GEVAL_LOW_THRESHOLD:
                # Distinct issue code so the UI can differentiate
                # "low reference-match" from "low absolute quality".
                row.issues.append(Issue(
                    code="low_geval_score",
                    severity=Severity.warning,
                    message=f"G-Eval {score:.1f}/10 vs reference — {reason or 'response diverges from gold answer'}",
                    row_index=row.row_index,
                    auto_fixable=False,
                ))
    return scored
