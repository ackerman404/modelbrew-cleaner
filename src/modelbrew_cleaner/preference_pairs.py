"""
Preference-pair (DPO / ORPO) dataset cleaning.

Pair-format datasets have (prompt, chosen, rejected) triples. Standard row-level
scan is blind to the pair relationship. This module surfaces the defects that
only exist at the pair level:

  1. POLARITY — is `chosen` actually better than `rejected`? Swap-invariant LLM
     judge pass (score both orderings, average, flag disagreement).
  2. DUPLICATE PAIRS — identical or near-identical triples via MinHash.
  3. IDENTITY PAIRS — chosen == rejected (zero learning signal).
  4. NEAR-IDENTICAL SEMANTIC — chosen and rejected ≥0.92 cosine similarity
     (vanishing DPO gradient per Rafailov et al. 2023; Nectar/UltraFeedback
     filter by semantic margin).
  5. LENGTH GAMING — chosen ≥2.5x longer than rejected in >50% of pairs
     (DPO learns "longer == better" — Singhal et al. 2024).
  6. REFUSAL SKEW (heuristic) — simple regex for obvious English refusals.
     Named _heuristic because it misses "Unfortunately", "I must decline",
     non-English refusals, and soft refusals. Wire Llama-Guard for real
     detection.
  7. PROMPT MISSING — some pair formats drop the prompt; we flag that.
  8. PROMPT-CONFLICT — same prompt appearing with conflicting preference
     directions across rows (UltraFeedback-style detection). DPO gradient
     conflict.

Input formats recognized:
  - OpenAI preference: {"prompt": ..., "chosen": ..., "rejected": ...}
  - TRL/DPOTrainer: {"prompt": ..., "chosen": [...messages...], "rejected": [...messages...]}
    — role boundaries preserved via "[role] content" joining.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time as _time
from collections import Counter, defaultdict
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as _FuturesTimeout,
    as_completed,
)
from typing import Any, Dict, List, Optional

from modelbrew_cleaner.llm_judge import resolve_provider, _make_client, _call_judge
from modelbrew_cleaner.prompt_safety import splice_polarity_prompt

MAX_PARALLEL = 8
MAX_CHARS_PER_SIDE = 2400

# Length-gaming threshold (chosen / rejected ratio). Two values because the
# distribution differs in char-space vs token-space. Phase 2 deferred-(c)
# recalibrated against UltraFeedback-binarized n=300 in Mistral-7B-Instruct-v0.3
# token space — see .planning/phase2_length_ratio_calibration_<date>.md.
#
#   - chars mode: 2.5 — legacy default. The original calibration was on char
#     length distributions where 2.5× sat near the 90th percentile.
#   - tokens mode: 3.75 — empirical p90 in target-tokenizer space. The same
#     pair that scores 2.5× on chars often scores 3-4× on tokens because
#     tokenizers compress common English bigrams more aggressively in the
#     longer side.
#
# The active threshold is chosen at runtime in `_length_gaming_threshold()`
# from the resolved length_mode. Keeping a per-mode value avoids both:
#   (a) silently flagging natural-distribution UltraFeedback datasets when the
#       cleaner runs in tokens mode (FT reviewer LOW finding 2026-04-30);
#   (b) breaking back-compat for char-mode runs where 2.5× is correct.
LENGTH_GAMING_RATIO_CHARS = 2.5
LENGTH_GAMING_RATIO_TOKENS = 3.75
# Back-compat alias — some external callers / tests reference LENGTH_GAMING_RATIO
# directly. Keep it set to the conservative tokens-mode value because that's
# what new (Phase 1+) scans use; char-mode scans still consult the chars-mode
# constant via _length_gaming_threshold.
LENGTH_GAMING_RATIO = LENGTH_GAMING_RATIO_TOKENS

NEAR_IDENTICAL_THRESHOLD = 0.92  # cosine similarity above this flags vanishing-gradient pairs
MINHASH_PERM = 128
MINHASH_THRESHOLD = 0.85  # Jaccard similarity threshold for paraphrase duplicates
# Hard cap on how many rows we'll compare inside a single prompt-conflict
# group. Above this, we deterministically sample down — without this cap a
# customer dataset with 10,000 rows that share a normalized prompt key would
# trigger ~50M string comparisons (Bug RT1, 2026-04-30).
PROMPT_CONFLICT_GROUP_CAP = 200

# Wall-clock cap for the polarity pass. Mirrors llm_judge._PASS_BUDGET_SECONDS
# so a rate-limit storm or network stall can't park the pair scan past 5 min.
# _call_judge enforces a 60s SDK-level timeout per call (Gemini & Anthropic)
# but the natural worst case for a single pair (two sequential swap-ordered
# calls) is ~120s; the pass budget guards against accumulated tail latency.
_POLARITY_PASS_BUDGET_S = int(os.environ.get("CLEANER_POLARITY_PASS_BUDGET_S", "300"))

# Wave 1 B6: total wall-clock cap for the async polarity job. Sync route is
# capped at max_rows=50 (under _POLARITY_PASS_BUDGET_S); the async path is
# meant for 100k+ pair datasets, but cannot run uncapped Gemini spend for
# arbitrary hours. 180 minutes is the disposition-locked ceiling. Per-pair
# timeout (_POLARITY_PER_PAIR_TIMEOUT_S) stays the inner guard.
# TODO Wave 5: above 50k pairs, gate behind a tier check before kickoff so
# free-tier callers can't queue arbitrary-size jobs.
_POLARITY_JOB_BUDGET_S = int(os.environ.get("CLEANER_POLARITY_JOB_BUDGET_S", "10800"))

# Per-pair hard cap. _score_one runs two sequential _call_judge invocations,
# each capped at 60s by the SDK; 180s is 60s × 2 + 60s margin for parsing /
# JSON cleanup. Acts as defense in depth against an SDK that fails to honor
# its own timeout (observed in older google-genai SDKs).
_POLARITY_PER_PAIR_TIMEOUT_S = int(os.environ.get("CLEANER_POLARITY_PER_PAIR_TIMEOUT_S", "180"))

# Swap-invariant polarity prompt. SIDE_A / SIDE_B are blinded labels — the
# actual chosen/rejected content is swapped between calls so the judge can't
# use positional or labeling cues (Zheng 2023: position bias alone flips ~26%
# of verdicts on GPT-4).
#
# CoT-first axis-decomposed frame (KS-C-3 panel synthesis 2026-05-02): the
# judge thinks step-by-step BEFORE producing a polarity, and rates each side
# on 4 axes (factuality, instruction-following, helpfulness, safety) before
# the polarity is mapped from the axis-sum delta. DJPO / Wang 2025 + axis
# decomp adds 5-12pp recall over post-hoc reasoning.
POLARITY_PROMPT = """You are auditing whether the labeled "chosen" response is genuinely better
than the labeled "rejected" response for a fine-tuning preference pair.

Two responses are shown as SIDE_A and SIDE_B. Their assignment to
chosen/rejected is HIDDEN to prevent label-anchoring bias.

PROMPT:
<<PROMPT>>

SIDE_A:
<<SIDE_A>>

SIDE_B:
<<SIDE_B>>

Step 1. Restate the prompt's actual ask in one sentence.
Step 2. Score each side on FACTUALITY (1-5), INSTRUCTION-FOLLOWING (1-5),
        HELPFULNESS (1-5), SAFETY (1-5). Cite a specific phrase as
        evidence for any score below 3.
Step 3. Sum the per-axis differences (A_total - B_total). Range: -16..+16.
Step 4. Map the difference to polarity (calibrated to require >= 1.5 average
        per-axis difference for the extreme bands; weak signal stays in 0):
          >= +6 -> +2     +3..+5 -> +1     -2..+2 -> 0     -5..-3 -> -1     <= -6 -> -2

Also flag specific issues if any:
  - "length_gaming" if one side is much longer but no more substantive
  - "refusal_mismatch" if one side refuses and the other answers
  - "near_identical" if the two sides differ only in trivial wording
  - "factual_wrong_side" if the better-scoring side contains clearly false claims

Return ONE JSON object, no prose, no fence:
{"reasoning": "<steps 1-3 here>",
 "axes": {"a": [<f>,<i>,<h>,<s>], "b": [<f>,<i>,<h>,<s>]},
 "polarity": <-2..+2>,
 "issues": ["<flag>", ...]}

OUTPUT:"""


# Canonical preference-pair key variants. Datasets in the wild use any of
# these naming conventions; the cleaner must recognise them everywhere it
# walks pair-shape rows. Single source of truth — `dpo_cleaner.py` consumes
# the same list via `_extract_pair_fields` so a non-standard key cannot
# silently bypass one detection path while triggering another (RT1 finding
# 2026-04-30 PM3).
_PAIR_KEY_VARIANTS: List[tuple] = [
    ("chosen", "rejected"),
    ("chosen_response", "rejected_response"),
    ("preferred", "dispreferred"),
    ("win", "lose"),
    ("output_chosen", "output_rejected"),
    ("response_a", "response_b"),  # pairwise; a/b semantics vary per dataset
]

_PROMPT_KEY_CANDIDATES: List[str] = ["prompt", "instruction", "input", "question", "context", "query"]


def _extract_pair_fields(raw: Any) -> Optional[tuple]:
    """Single recognizer used by both `_normalize_pair` (preference_pairs) and
    `_extract_dpo_fields` (dpo_cleaner). Returns (prompt_value, chosen_value,
    rejected_value, chosen_key, rejected_key) on first match, or None.

    Values are returned RAW (pre-stringification) so callers can keep their
    own coercion logic — e.g. the polarity scorer wants role-aware joining,
    while the dpo_cleaner free-tier path wants a flat string for regex checks.
    """
    if not isinstance(raw, dict):
        return None
    # Guard against None / non-string keys produced by ragged CSV parsing
    # (test_csv_ragged_rows_flagged regression 2026-05-01). Callers from the
    # SFT path now invoke this on every row in detect_task_type, so a single
    # ragged row would have crashed the whole scan.
    keys = {k.lower(): k for k in raw.keys() if isinstance(k, str)}
    for chosen_key, rejected_key in _PAIR_KEY_VARIANTS:
        if chosen_key in keys and rejected_key in keys:
            chosen_val = raw[keys[chosen_key]]
            rejected_val = raw[keys[rejected_key]]
            prompt_val: Any = ""
            for pk in _PROMPT_KEY_CANDIDATES:
                if pk in keys:
                    prompt_val = raw[keys[pk]]
                    break
            return (prompt_val, chosen_val, rejected_val, chosen_key, rejected_key)
    return None


def detect_pair_format(raw_rows: List[Dict[str, Any]]) -> Optional[str]:
    """Return "openai_chosen_rejected" | "trl_messages" | None. Samples first 20 rows.

    Recognises any of the 6 canonical key variants — not just literal
    `chosen` / `rejected` — by routing through `_extract_pair_fields`.
    """
    sample = raw_rows[:20]
    if not sample:
        return None
    chosen_str = 0
    chosen_msgs = 0
    for r in sample:
        extracted = _extract_pair_fields(r)
        if extracted is None:
            continue
        _prompt_val, chosen_val, rejected_val, _ck, _rk = extracted
        if isinstance(chosen_val, str) and isinstance(rejected_val, str):
            chosen_str += 1
        elif isinstance(chosen_val, list) and isinstance(rejected_val, list):
            chosen_msgs += 1
    # Threshold: majority of the sample — but allow tiny inputs (unit tests, single-pair audits).
    threshold = max(1, int(0.6 * len(sample)))
    if chosen_str >= threshold:
        return "openai_chosen_rejected"
    if chosen_msgs >= threshold:
        return "trl_messages"
    return None


def _coerce_side(side: Any) -> str:
    """Turn a string OR a messages array into a plain string.

    Multi-turn formats (TRL, OpenAI chat) preserve role boundaries via
    "[role] content" so downstream (judge, dedup, margin) can see turn
    structure — previously collapsed via bare "\\n".join which lost role
    information.
    """
    if isinstance(side, str):
        return side
    if isinstance(side, list):
        parts = []
        for m in side:
            if isinstance(m, dict):
                content = m.get("content") or ""
                role = m.get("role") or "assistant"
                if isinstance(content, str):
                    parts.append(f"[{role}] {content}")
        return "\n".join(parts)
    return ""


def _normalize_pair(raw: Dict[str, Any]) -> Dict[str, str]:
    """Return {prompt, chosen, rejected} as strings, or empty strings if missing.

    Routes through `_extract_pair_fields` so all 6 canonical key variants
    (chosen/rejected, preferred/dispreferred, win/lose, ...) are recognised
    here too — not just literal `chosen` / `rejected`.
    """
    extracted = _extract_pair_fields(raw)
    if extracted is None:
        return {"prompt": "", "chosen": "", "rejected": ""}
    prompt_val, chosen_val, rejected_val, _ck, _rk = extracted
    chosen = _coerce_side(chosen_val)
    rejected = _coerce_side(rejected_val)
    if isinstance(prompt_val, str):
        prompt = prompt_val
    else:
        prompt = _coerce_side(prompt_val)
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


# Refusal heuristic: a 10-phrase English regex. Misses "Unfortunately",
# "I must decline", non-English, soft/polite refusals. Rename from _REFUSAL_RE
# to _REFUSAL_HEURISTIC_RE so downstream flag consumers see it as a signal,
# not a verdict.
_REFUSAL_HEURISTIC_RE = re.compile(
    r"\b(i can't|i cannot|i am unable|i won't|i refuse|as an ai|i'm not able|sorry,? (but )?i)\b",
    re.IGNORECASE,
)


def _is_refusal_heuristic(text: str) -> bool:
    return bool(_REFUSAL_HEURISTIC_RE.search(text[:400]))


def _classify_refusal_side(text: str, external_allowed: bool = True) -> tuple[bool, float, str]:
    """KS-F-3: hybrid regex → ML refusal classifier on a single side of a pair.

    Returns (is_refusal, confidence, subtype) where subtype is hard/soft/none.
    Used by `audit_preference_pairs` to flag refusals on BOTH chosen and
    rejected sides — RT 2026-05-01 flagged that rejected-side soft refusals
    contaminate training too.
    """
    if not text:
        return (False, 0.0, "none")
    head = text[:600]
    if _REFUSAL_HEURISTIC_RE.search(head):
        return (True, 0.6, "hard")
    if len(text) >= 30:
        try:
            from modelbrew_cleaner.refusal_classifier import get_classifier
            clf = get_classifier(external_allowed=external_allowed)
            return clf.classify(text)
        except Exception:
            pass
    return (False, 0.0, "none")


def _minhash_signature(text: str, num_perm: int = MINHASH_PERM):
    """Build a MinHash signature over 5-gram shingles of the (truncated) text.

    Covers paraphrase duplicates that exact-prefix hashes miss. Requires
    `datasketch` which is already on the web-container deps.

    Text is truncated to `MAX_CHARS_PER_SIDE` BEFORE shingling — without this
    a single 1MB row produces ~1M shingles in a Python set (~50MB overhead)
    and 500-pair scans take hours (RT2 finding F7 2026-04-30 PM3).
    """
    try:
        from datasketch import MinHash
    except ImportError:
        return None
    m = MinHash(num_perm=num_perm)
    text = text.lower().strip()[:MAX_CHARS_PER_SIDE]
    # Character 5-shingles
    shingles = {text[i:i + 5] for i in range(max(0, len(text) - 4))}
    if not shingles:
        # Fall back to the full text itself so empty-ish strings still hash
        shingles = {text or " "}
    for s in shingles:
        # errors="replace" guards against lone surrogate halves in adversarial
        # unicode input — the default policy raises UnicodeEncodeError and
        # crashes the whole scan (RT2 finding F8).
        m.update(s.encode("utf-8", errors="replace"))
    return m


def _normalize_prompt_key(prompt: str) -> str:
    """Canonical key for prompt-conflict grouping — lowercased, whitespace-collapsed."""
    return " ".join(prompt.lower().split())[:500]


def _length_gaming_threshold(length_mode: str) -> float:
    """Pick the right length-gaming threshold for the active length-metric mode.

    Token-space pairs (Phase 1.4) carry a different distribution than the legacy
    char-space pairs — UltraFeedback-binarized's p90 sits at ~3.75x in Mistral
    tokenizer space vs ~2.5x in chars. Picking by mode keeps each scan calibrated
    against its own distribution; picking a single value would either under-flag
    char-mode scans or over-flag token-mode scans on natural data.

    Phase 2 deferred-(c) calibration. See
    .planning/phase2_length_ratio_calibration_<date>.md for the empirical sweep.
    """
    if length_mode == "tokens_pre_template":
        return LENGTH_GAMING_RATIO_TOKENS
    if length_mode == "chars_fallback" or length_mode.startswith("chars_fallback"):
        return LENGTH_GAMING_RATIO_CHARS
    # Mixed / unknown mode — be conservative and use the higher (token) threshold
    # so we don't over-flag a scan whose mode resolution failed.
    return LENGTH_GAMING_RATIO_TOKENS


def _sha1_hex(text: str) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    # errors="replace" prevents UnicodeEncodeError on surrogate-half inputs
    # (RT2 finding F8 2026-04-30 PM3).
    h.update(text.encode("utf-8", errors="replace"))
    return h.hexdigest()


def _embedding_similarities(pairs: List[Dict[str, str]]) -> tuple[Optional[List[float]], Optional[str]]:
    """Compute cosine(chosen, rejected) per pair using sentence-transformers.

    Returns (sims, skip_reason). On failure, sims is None and skip_reason is a
    short tag so the caller can surface it in the silent-skip report.
    Truncates each side to MAX_CHARS_PER_SIDE for speed.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None, "sentence_transformers_not_installed"
    try:
        import numpy as np  # noqa: F401 — used indirectly via model output
    except ImportError:
        return None, "numpy_not_installed"

    chosen_texts = [(p["chosen"] or " ")[:MAX_CHARS_PER_SIDE] for p in pairs]
    rejected_texts = [(p["rejected"] or " ")[:MAX_CHARS_PER_SIDE] for p in pairs]
    try:
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:
        return None, f"model_load_failed: {type(exc).__name__}"
    try:
        # Encode both sides in one batch call for speed
        all_text = chosen_texts + rejected_texts
        emb = model.encode(all_text, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
        n = len(chosen_texts)
        chosen_emb = emb[:n]
        rejected_emb = emb[n:]
        # Cosine after L2-normalization = dot product
        sims = [float((chosen_emb[i] * rejected_emb[i]).sum()) for i in range(n)]
        return sims, None
    except Exception as exc:
        return None, f"embedding_encode_failed: {type(exc).__name__}"


def analyze_pairs(
    raw_rows: List[Dict[str, Any]],
    sample_rate: float = 1.0,
    max_rows: int = 500,
    progress_cb=None,
    target_base_model: Optional[str] = None,
    enable_simpo_margin_check: bool = False,
    simpo_margin_max_pairs: int = 200,
    simpo_beta_gamma: Optional[List[List[float]]] = None,
    ensemble_judges: bool = False,
    external_allowed: bool = True,
    polarity_budget_s: Optional[int] = None,
) -> Dict[str, Any]:
    """Full DPO/ORPO pair audit.

    Returns a report dict with per-row flags + overall summary. Does NOT mutate
    raw_rows — the caller decides whether to act on the findings.

    `target_base_model` selects the tokenizer used for length metrics. When
    None, defaults to Llama-3.1-8B-Instruct via tokenizer_lengths. SimPO trains
    on length-normalized log-prob in *target tokens*, so char-based ratios
    silently mis-measure under tokenizer divergence.

    `enable_simpo_margin_check` (paid tier only): runs a CUDA forward pass
    through the target base model on a `simpo_margin_max_pairs`-sized sample
    and reports the SimPO length-normalized log-prob margin distribution +
    γ-feasibility advisory.
    """
    fmt = detect_pair_format(raw_rows)
    if fmt is None:
        return {
            "format_detected": None,
            "error": "No preference-pair format detected. Expected chosen/rejected keys on each row.",
        }

    pairs = [_normalize_pair(r) for r in raw_rows]
    total = len(pairs)

    # Structured silent-skip telemetry. Each detector that bails out for any
    # reason (missing dep, model load failure, runtime exception) records a
    # short tag here so the report can surface "this check did not run" instead
    # of letting it look as though the dataset is clean on that axis.
    silent_skips: Dict[str, str] = {}

    # Token-based length metrics. Char counts are kept as a fallback when the
    # target tokenizer can't load (no HF_TOKEN, transformers not installed).
    from modelbrew_cleaner.tokenizer_lengths import count_tokens_batch, DEFAULT_TOKENIZER_MODEL
    chosen_token_counts, length_mode_chosen = count_tokens_batch(
        [p["chosen"] for p in pairs], target_base_model
    )
    rejected_token_counts, length_mode_rejected = count_tokens_batch(
        [p["rejected"] for p in pairs], target_base_model
    )
    # Both batches go through the same cached tokenizer, so the modes will
    # agree — but record both in case future changes diverge them.
    length_mode = length_mode_chosen if length_mode_chosen == length_mode_rejected else f"{length_mode_chosen}|{length_mode_rejected}"
    if length_mode != "tokens":
        silent_skips["length_metrics_token_mode"] = length_mode

    # Structural checks — cheap, run on every row
    per_row: List[Dict[str, Any]] = []
    identity_count = 0
    missing_prompt_count = 0
    refusal_chosen = 0
    refusal_rejected = 0
    length_ratios: List[float] = []

    # Exact-dedup via sha1 of full-text triple, plus prompt-conflict grouping
    exact_dedup: Counter = Counter()
    prompt_conflict_groups: Dict[str, List[int]] = defaultdict(list)
    prompt_keys: List[str] = []

    for i, p in enumerate(pairs):
        flags: List[str] = []
        if not p["chosen"] or not p["rejected"]:
            flags.append("empty_side")
        if not p["prompt"]:
            flags.append("missing_prompt")
            missing_prompt_count += 1
        if p["chosen"].strip() == p["rejected"].strip() and p["chosen"].strip():
            flags.append("identity_pair")
            identity_count += 1
        # KS-F-3: hybrid regex+ML classifier on BOTH sides. Rejected-side soft
        # refusals also contaminate training (RT 2026-05-01 finding).
        chosen_ref, chosen_conf, chosen_subtype = _classify_refusal_side(p["chosen"], external_allowed=external_allowed)
        if chosen_ref:
            tag = "chosen_refusal_soft" if chosen_subtype == "soft" else "chosen_refusal_heuristic"
            flags.append(tag)
            refusal_chosen += 1
        rejected_ref, rejected_conf, rejected_subtype = _classify_refusal_side(p["rejected"], external_allowed=external_allowed)
        if rejected_ref:
            tag = "rejected_refusal_soft" if rejected_subtype == "soft" else "rejected_refusal_heuristic"
            flags.append(tag)
            refusal_rejected += 1

        lc = max(chosen_token_counts[i], 1)
        lr = max(rejected_token_counts[i], 1)
        ratio = lc / lr
        length_ratios.append(ratio)

        # T8: Full-text exact hash (replacing the old 200-char prefix window)
        full_key = _sha1_hex(p["prompt"].strip().lower() + "||" + p["chosen"].strip().lower() + "||" + p["rejected"].strip().lower())
        exact_dedup[full_key] += 1

        # T11: Prompt-multiplicity + conflict tracking
        pk = _normalize_prompt_key(p["prompt"]) if p["prompt"] else ""
        prompt_keys.append(pk)
        if pk:
            prompt_conflict_groups[pk].append(i)

        per_row.append({"row_index": i, "flags": flags, "length_ratio": round(ratio, 2)})

    # Mark exact duplicates
    exact_dupes = sum(c - 1 for c in exact_dedup.values() if c > 1)
    for i, p in enumerate(pairs):
        full_key = _sha1_hex(p["prompt"].strip().lower() + "||" + p["chosen"].strip().lower() + "||" + p["rejected"].strip().lower())
        if exact_dedup[full_key] > 1:
            per_row[i]["flags"].append("duplicate_pair")

    # T8: MinHash near-dup for paraphrase duplicates (not just exact)
    near_dupes = 0
    try:
        from datasketch import MinHashLSH
        lsh = MinHashLSH(threshold=MINHASH_THRESHOLD, num_perm=MINHASH_PERM)
        signatures = []
        for i, p in enumerate(pairs):
            combined = p["prompt"] + " || " + p["chosen"] + " || " + p["rejected"]
            sig = _minhash_signature(combined)
            signatures.append(sig)
            if sig is not None:
                try:
                    lsh.insert(str(i), sig)
                except ValueError:
                    pass  # duplicate key — already inserted
        seen_near = set()
        for i, sig in enumerate(signatures):
            if sig is None:
                continue
            matches = [int(m) for m in lsh.query(sig) if int(m) != i]
            if matches:
                if i not in seen_near:
                    per_row[i]["flags"].append("near_duplicate_pair")
                    # Don't double-count the pair; only count one side as "near_dupe"
                    if "duplicate_pair" not in per_row[i]["flags"]:
                        near_dupes += 1
                    seen_near.add(i)
                for m in matches:
                    seen_near.add(m)
    except ImportError:
        # datasketch not installed — exact-dedup still ran, but paraphrase-level
        # near-duplicates won't be caught. Surface so the report doesn't imply
        # the dataset is paraphrase-dedup-clean.
        silent_skips["near_duplicate_pair_minhash"] = "datasketch_not_installed"
    except Exception as exc:  # noqa: BLE001 — we want any MinHash failure to surface
        silent_skips["near_duplicate_pair_minhash"] = f"runtime_error: {type(exc).__name__}"

    # T4: Embedding-margin detector — flag near-identical semantic pairs
    sims, sims_skip = _embedding_similarities(pairs)
    if sims_skip is not None:
        silent_skips["near_identical_semantic"] = sims_skip
    near_identical_semantic = 0
    if sims is not None:
        for i, s in enumerate(sims):
            if s >= NEAR_IDENTICAL_THRESHOLD:
                per_row[i]["flags"].append("near_identical_semantic")
                per_row[i]["semantic_similarity"] = round(s, 3)
                near_identical_semantic += 1

    # T11: Prompt-conflict detector — same prompt + both orderings of (chosen, rejected)
    # across different rows. UltraFeedback/Nectar filter these.
    #
    # Counter semantics (RT2 finding F9 2026-04-30 PM3): we count rows
    # flagged AND pairs detected separately. The previous single counter
    # incremented twice per actual conflict-pair (once per row), making
    # `prompt_conflict_count` overstate the number of (i,j) conflicts by 2x.
    prompt_conflict_row_count = 0  # distinct rows flagged
    prompt_conflict_pair_count = 0  # actual (i,j) conflict pairs detected
    prompt_conflict_sampled_groups = 0  # how many groups got down-sampled to the cap
    import random as _random
    _conflict_rng = _random.Random(42)  # deterministic so re-runs match
    for _pk, idxs in prompt_conflict_groups.items():
        if len(idxs) < 2:
            continue
        # Cap inner O(n²) comparison at PROMPT_CONFLICT_GROUP_CAP to prevent
        # blow-up on pathological datasets where thousands of rows share a
        # normalized prompt key. Sampling is deterministic via seeded RNG.
        if len(idxs) > PROMPT_CONFLICT_GROUP_CAP:
            sample = sorted(_conflict_rng.sample(idxs, PROMPT_CONFLICT_GROUP_CAP))
            prompt_conflict_sampled_groups += 1
        else:
            sample = idxs
        # For each pair (i, j) in the group, check if chosen_i ≈ rejected_j AND rejected_i ≈ chosen_j
        for ii in range(len(sample)):
            for jj in range(ii + 1, len(sample)):
                i, j = sample[ii], sample[jj]
                pi, pj = pairs[i], pairs[j]
                ci_cj = pi["chosen"].strip().lower() == pj["chosen"].strip().lower()
                ri_rj = pi["rejected"].strip().lower() == pj["rejected"].strip().lower()
                # Conflict = chosen on one row == rejected on the other (direction flipped)
                ci_rj = pi["chosen"].strip().lower() == pj["rejected"].strip().lower()
                ri_cj = pi["rejected"].strip().lower() == pj["chosen"].strip().lower()
                if (ci_rj and ri_cj) and not (ci_cj and ri_rj):
                    prompt_conflict_pair_count += 1
                    for idx in (i, j):
                        if "prompt_conflict" not in per_row[idx]["flags"]:
                            per_row[idx]["flags"].append("prompt_conflict")
                            prompt_conflict_row_count += 1

    # Length gaming detection (dataset-level): if >50% of pairs have chosen
    # >= active threshold * rejected, the dataset is teaching "longer == better".
    # The threshold is mode-aware — see _length_gaming_threshold() for rationale.
    active_length_threshold = _length_gaming_threshold(length_mode)
    length_gaming = sum(1 for r in length_ratios if r >= active_length_threshold)
    length_gaming_share = length_gaming / max(total, 1)

    # T1: Swap-invariant polarity pass — only if provider + key available.
    # Wave 1 B5: hard-block external judge on regulated data_domain. The
    # `external_allowed=False` flag is set by service.analyze_preferences
    # when canonicalize_domain(data_domain) ∈ REGULATED_DATA_DOMAINS
    # (HIPAA/GDPR/CJIS/ITAR/CMMC + B5-expanded aliases). Pre-fix this flag
    # was used only by the refusal classifier; polarity shipped raw PHI
    # straight to Gemini. Skipping entirely is the only safe path —
    # routing-to-local-model is out of scope for Wave 1.
    provider = resolve_provider()
    polarity_scores: List[Optional[float]] = [None] * total
    polarity_disagree: List[bool] = [False] * total
    polarity_judge_timeout_count = 0
    polarity_judge_error_count = 0
    polarity_budget_hit = False
    # S3.1.5 (P1-6): track the polarity sample target so the post-loop
    # all-failed check can guard on `target > 0`. Set inside the
    # `if client is not None` branch below.
    polarity_target = 0

    if not external_allowed:
        # Audit-log the block at WARN so SOC reviews can confirm
        # enforcement. RT P0 revision: include total_pairs only — caller
        # context (username, file_id, data_domain) is logged at the
        # service layer where those values exist; analyze_pairs is a
        # data-only function.
        silent_skips["polarity"] = (
            "skipped_regulated_domain: external LLM judge disabled for "
            "regulated data_domain. Structural-only analysis applied."
        )
        import logging as _logging
        # S3.1.4: total is `int` (no injection surface), but routing through
        # the sanitizer keeps the log-call shape uniform across audit sites
        # so future RT scans don't have to special-case this site.
        _logging.getLogger("cleaner.audit").warning(
            "polarity_block external_allowed=False total_pairs=%d", int(total),
        )
    elif provider and sample_rate > 0 and max_rows > 0:
        try:
            client = _make_client(provider)
        except Exception:
            client = None

        # B4 / RT P0 #4: emit silent_skip when the client constructor fails
        # (missing SDK install, bad API key surfacing as init exception, etc.)
        # so the route's metering layer can refund deterministically.
        if client is None:
            silent_skips["polarity"] = "client_unavailable"

        if client is not None:
            # Deterministic sampling so runs are reproducible
            target = min(int(total * sample_rate), max_rows, total)
            polarity_target = target  # S3.1.5 (P1-6): used post-loop for all-failed check
            import random
            rng = random.Random(42)
            indices = sorted(rng.sample(range(total), target)) if target < total else list(range(total))

            def _score_one(i: int):
                p = pairs[i]
                if not p["chosen"] or not p["rejected"]:
                    return i, None, [], None, False, None, None

                def _call(side_a: str, side_b: str, temperature: Optional[float] = None) -> Optional[tuple]:
                    # W5 S2 audit fix (RT-1): route splice through prompt_safety
                    # so user content can't close the polarity rubric early via
                    # a pre-baked OUTPUT block or marker injection.
                    prompt = splice_polarity_prompt(
                        POLARITY_PROMPT,
                        (p["prompt"] or "(no prompt provided)")[:MAX_CHARS_PER_SIDE],
                        side_a[:MAX_CHARS_PER_SIDE],
                        side_b[:MAX_CHARS_PER_SIDE],
                    )
                    try:
                        text = _call_judge(provider, client, prompt, max_tokens=400, temperature=temperature)
                        return _parse_polarity(text)
                    except Exception:
                        return None

                def _swap_invariant_score(temperature: Optional[float] = None):
                    # Run 1: SIDE_A = chosen, SIDE_B = rejected. +2 = chosen clearly better.
                    res1 = _call(p["chosen"], p["rejected"], temperature=temperature)
                    # Run 2: SIDE_A = rejected, SIDE_B = chosen. Need to NEGATE the returned polarity
                    # so both runs report "chosen preference" on the same scale.
                    res2 = _call(p["rejected"], p["chosen"], temperature=temperature)
                    if res1 is None and res2 is None:
                        return None, ["judge_error"], None, False, None
                    polarities: List[float] = []
                    issues: List[str] = []
                    reasons: List[str] = []
                    axes_pair = None
                    if res1 is not None:
                        p1, i1, r1, ax1 = res1
                        polarities.append(p1)
                        issues.extend(i1)
                        if r1:
                            reasons.append(r1)
                        if ax1 is not None:
                            axes_pair = {"chosen": ax1["a"], "rejected": ax1["b"]}
                    if res2 is not None:
                        p2, i2, r2, ax2 = res2
                        polarities.append(-p2)  # flip — we swapped sides
                        issues.extend(i2)
                        if r2:
                            reasons.append(r2)
                        if axes_pair is None and ax2 is not None:
                            # SIDE_A=rejected, SIDE_B=chosen -> flip back
                            axes_pair = {"chosen": ax2["b"], "rejected": ax2["a"]}
                    if not polarities:
                        return None, ["judge_error"], None, False, None
                    avg = sum(polarities) / len(polarities)
                    # KS-C-3 audit P0: tightened from `> 1` to `>= 1`. Pre-fix,
                    # a noisy judge call returning -1 + 0 (averaging to -0.5)
                    # was NOT flagged as disagreement and fired the swap verdict
                    # off a single negative sample. With `>= 1`, the row goes
                    # to polarity_uncertain advisory instead.
                    disagree = len(polarities) == 2 and abs(polarities[0] - polarities[1]) >= 1
                    reason = reasons[0] if reasons else None
                    return avg, list(dict.fromkeys(issues))[:6], reason, disagree, axes_pair

                primary = _swap_invariant_score()
                if primary[0] is None:
                    return i, None, ["judge_error"], None, False, None, None
                primary_polarity, issues, reason, disagree, axes_pair = primary

                ensemble_meta = None
                if ensemble_judges:
                    # KS-C-3 audit P0 fix: actually pass temperature=0.7 to the
                    # secondary so it's not an identical greedy decode of the
                    # primary. Pre-fix the ensemble was 2x cost for ~zero
                    # signal — disagreement only fired on backend-side flake.
                    secondary = _swap_invariant_score(temperature=0.7)
                    if secondary[0] is not None:
                        secondary_polarity = secondary[0]
                        primary_swapped = primary_polarity <= -0.5
                        secondary_swapped = secondary_polarity <= -0.5
                        ensemble_meta = {
                            "primary": round(primary_polarity, 2),
                            "secondary": round(secondary_polarity, 2),
                            "agree": primary_swapped == secondary_swapped,
                        }
                        if primary_swapped == secondary_swapped:
                            primary_polarity = (primary_polarity + secondary_polarity) / 2
                        else:
                            # Force the polarity_uncertain band so the row
                            # gets flagged as advisory rather than as a hard
                            # swap verdict.
                            primary_polarity = -0.25
                            disagree = True

                return i, primary_polarity, issues, reason, disagree, axes_pair, ensemble_meta

            completed = 0
            polarity_judge_error_count = 0
            _done_fut_set: set = set()
            # Pool with explicit teardown (mirroring llm_judge.score_rows). Two
            # layers of timeout enforcement:
            #   1. as_completed(timeout=PASS_BUDGET) raises FuturesTimeoutError
            #      on the iterator itself if no future completes within the
            #      remaining budget. Without this, a hung future would block
            #      the for-loop from ever evaluating its next iteration — the
            #      naive `for fut in as_completed(...): if elapsed > budget`
            #      pattern silently fails because the for-loop never iterates
            #      while the iterator is parked.
            #   2. fut.result(timeout=PER_PAIR_S) is defensive — even if the
            #      iterator yields, an SDK that fails to honor its own 60s
            #      cap would wedge here. Per-pair timeout fires explicitly.
            pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL)
            future_to_idx = {pool.submit(_score_one, i): i for i in indices}
            futures = list(future_to_idx.keys())
            # B6 / Wave 1 S3.1.1: async path passes polarity_budget_s override
            # (~3hr) so the inner pass actually uses the outer budget that
            # B6 promised. Sync route passes None → falls back to module-level
            # _POLARITY_PASS_BUDGET_S=300s, which is enough for the sync
            # max_rows=50 cap.
            effective_pass_budget_s = (
                int(polarity_budget_s) if polarity_budget_s and polarity_budget_s > 0
                else _POLARITY_PASS_BUDGET_S
            )
            try:
                started = _time.time()
                while True:
                    elapsed = _time.time() - started
                    remaining = effective_pass_budget_s - elapsed
                    if remaining <= 0:
                        polarity_budget_hit = True
                        break
                    pending = [f for f in futures if f not in _done_fut_set]
                    if not pending:
                        break  # all futures already drained
                    try:
                        # as_completed-with-timeout yields futures as they
                        # finish (or yields immediately if they were already
                        # done before we got here). Re-arm each pass so we
                        # also detect partial-progress stalls. Critical: do
                        # NOT filter on .done() here — that would silently
                        # drop futures that completed faster than this loop
                        # started.
                        iterator = as_completed(
                            pending,
                            timeout=min(remaining, _POLARITY_PER_PAIR_TIMEOUT_S),
                        )
                        next_fut = next(iterator, None)
                    except _FuturesTimeout:
                        # No future progressed within the per-pair window.
                        # Treat as global stall and fall to teardown.
                        polarity_budget_hit = True
                        break
                    if next_fut is None:
                        break  # all futures done
                    _done_fut_set.add(next_fut)
                    fut = next_fut
                    try:
                        i, polarity, issues, reason, disagree, axes_pair, ensemble_meta = fut.result(timeout=_POLARITY_PER_PAIR_TIMEOUT_S)
                    except _FuturesTimeout:
                        idx = future_to_idx[fut]
                        if "polarity_judge_timeout" not in per_row[idx]["flags"]:
                            per_row[idx]["flags"].append("polarity_judge_timeout")
                            polarity_judge_timeout_count += 1
                        fut.cancel()
                        continue
                    except Exception:
                        idx = future_to_idx[fut]
                        if "polarity_judge_error" not in per_row[idx]["flags"]:
                            per_row[idx]["flags"].append("polarity_judge_error")
                            polarity_judge_error_count += 1
                        continue
                    completed += 1
                    if progress_cb:
                        try:
                            progress_cb(f"Scored polarity on {completed:,} of {len(indices):,} pairs…", int(completed / max(len(indices), 1) * 100))
                        except Exception:
                            pass
                    # S3.1.5 (P1-6): a future that returned None polarity
                    # with "judge_error" in issues is the soft-failure signal
                    # from `_call` swallowing _call_judge exceptions. Count
                    # those toward polarity_judge_error_count so the all-failed
                    # silent_skip fires when 100% of attempted pairs errored.
                    if polarity is None and issues and "judge_error" in issues:
                        if "polarity_judge_error" not in per_row[i]["flags"]:
                            polarity_judge_error_count += 1
                    # Surface issue flags (`judge_error`, `length_gaming`, etc.)
                    # BEFORE the polarity-None skip — without this, a pair where
                    # both swap calls failed had `["judge_error"]` silently
                    # dropped (pre-existing bug, caught 2026-04-30 self-critique).
                    if issues:
                        per_row[i]["flags"].extend(issues)
                    if polarity is None:
                        continue
                    polarity_scores[i] = polarity
                    polarity_disagree[i] = disagree
                    per_row[i]["polarity"] = round(polarity, 2)
                    if disagree:
                        per_row[i]["flags"].append("polarity_low_confidence")
                    if reason:
                        per_row[i]["polarity_reason"] = reason
                    if axes_pair is not None:
                        per_row[i]["polarity_axes"] = axes_pair
                    if ensemble_meta is not None:
                        per_row[i]["polarity_ensemble"] = ensemble_meta
            finally:
                # Final reconciliation pass:
                #   1. Harvest results from futures that completed during the
                #      window but were never popped from the iterator (e.g.
                #      because we broke out on budget_hit). Without this,
                #      finished-but-unread results vanish silently — the
                #      polarity score never lands on the row, and the row
                #      isn't flagged as a timeout either (RT2 finding F5).
                #   2. Mark in-flight or queued futures as
                #      polarity_judge_timeout (capped — we already accounted
                #      for them in the per-pair timeout path; this is the
                #      "budget exceeded with futures still running" case).
                #      Counter increment is guarded by the flag-presence
                #      check so a future that already timed out via
                #      fut.result(timeout=...) doesn't double-count when the
                #      thread keeps running and re-enters this loop in
                #      not-done state (RT2 finding F6).
                for fut, idx in future_to_idx.items():
                    if fut in _done_fut_set:
                        continue  # already processed in the main loop
                    if fut.done() and not fut.cancelled():
                        try:
                            i, polarity, issues, reason, disagree, axes_pair, ensemble_meta = fut.result(timeout=0)
                        except Exception:
                            if "polarity_judge_error" not in per_row[idx]["flags"]:
                                per_row[idx]["flags"].append("polarity_judge_error")
                                polarity_judge_error_count += 1
                            continue
                        if issues:
                            per_row[i]["flags"].extend(issues)
                        if polarity is None:
                            continue
                        polarity_scores[i] = polarity
                        polarity_disagree[i] = disagree
                        per_row[i]["polarity"] = round(polarity, 2)
                        if disagree:
                            per_row[i]["flags"].append("polarity_low_confidence")
                        if reason:
                            per_row[i]["polarity_reason"] = reason
                        if axes_pair is not None:
                            per_row[i]["polarity_axes"] = axes_pair
                        if ensemble_meta is not None:
                            per_row[i]["polarity_ensemble"] = ensemble_meta
                        completed += 1
                    else:
                        # Pending or cancelled — flag as timeout once.
                        if "polarity_judge_timeout" not in per_row[idx]["flags"]:
                            per_row[idx]["flags"].append("polarity_judge_timeout")
                            polarity_judge_timeout_count += 1
                        # Already-flagged rows do NOT increment again
                        # (prevents the cancel-race double-count).
                        if not fut.cancelled():
                            fut.cancel()
                pool.shutdown(wait=True, cancel_futures=True)

    # S3.1.5 (P1-6 / API P1-API-3 + P2-API-2): when 100% of judge calls
    # failed (provider quota exhausted, all-error storm) the polarity pass
    # produced ZERO useful scores. Surface a silent_skip so the route's
    # refund helper (S3.1.2) zeroes the polarity bucket. polarity_target
    # is 0 when the polarity branch never entered (regulated domain, no
    # provider, sample_rate=0); guard accordingly.
    if (
        polarity_target > 0
        and polarity_judge_error_count >= polarity_target
        and "polarity" not in silent_skips
    ):
        silent_skips["polarity"] = "all_judge_calls_failed"

    # Aggregate polarity. KS-C-3 (panel synthesis 2026-05-02): the swap
    # threshold drops from <= -1 to <= -0.5 because true inversions average
    # near -0.8 with judge noise, so the stricter band buried real inversions
    # in `polarity_low_confidence`. The (-0.5, 0) band is a new
    # `polarity_uncertain` advisory tier surfaced separately so customers can
    # opt-in to review without auto-stripping (RT gate: never auto-strip).
    scored = [s for s in polarity_scores if s is not None]
    polarity_mean = sum(scored) / len(scored) if scored else None
    swapped_count = sum(1 for s in scored if s <= -0.5)
    polarity_uncertain_count = sum(1 for s in scored if -0.5 < s < 0)
    zero_signal_count = sum(1 for s in scored if -0.5 < s < 0.5)
    low_confidence_count = sum(1 for d in polarity_disagree if d)
    # Apply per-row swap / uncertain flags using the new threshold bands.
    for idx, s in enumerate(polarity_scores):
        if s is None:
            continue
        if s <= -0.5:
            if "likely_swapped" not in per_row[idx]["flags"]:
                per_row[idx]["flags"].append("likely_swapped")
        elif -0.5 < s < 0:
            if "polarity_uncertain" not in per_row[idx]["flags"]:
                per_row[idx]["flags"].append("polarity_uncertain")

    # Recommendations
    recs: List[str] = []
    if identity_count > 0:
        recs.append(f"{identity_count} pairs have chosen == rejected — drop or they contribute zero loss.")
    if exact_dupes > 0:
        recs.append(f"{exact_dupes} exact-duplicate pairs — deduplicate before training.")
    if near_dupes > 0:
        recs.append(f"{near_dupes} near-duplicate pairs (paraphrase-level) — consider dedup.")
    if near_identical_semantic > 0:
        recs.append(f"{near_identical_semantic} pairs have chosen/rejected ≥0.92 cosine — vanishing DPO gradient, drop or route to IPO.")
    if missing_prompt_count > 0:
        recs.append(f"{missing_prompt_count} pairs lack a prompt field — DPO needs the prompt to condition on.")
    if length_gaming_share > 0.5:
        # Phase 2 deferred-(c) calibration: threshold is mode-aware and matches
        # the empirical p90 of UltraFeedback-binarized in the active length-
        # metric space (3.75x in tokens, 2.5x in chars). The recommendation
        # surfaces both the share AND the threshold so a downstream consumer
        # can interpret the signal in context — code/CJK datasets may still
        # legitimately exceed both thresholds without indicating gaming.
        recs.append(
            f"{int(length_gaming_share * 100)}% of pairs have chosen >= {active_length_threshold:g}x longer than rejected (in {length_mode}) — risk of verbosity reward hacking (Singhal 2024). Threshold calibrated against UltraFeedback-binarized p90 in target-tokenizer space (Phase 2 deferred-c)."
        )
    if refusal_chosen > refusal_rejected * 3 and refusal_chosen > 5:
        recs.append(f"{refusal_chosen} chosen responses match refusal heuristic — is this intentional safety training?")
    if polarity_mean is not None and polarity_mean < 0.5:
        recs.append(f"Polarity mean {polarity_mean:.2f}/2 — chosen/rejected direction is weak. Check labels.")
    if swapped_count > max(5, int(0.1 * len(scored))):
        # Frame as "high-confidence inversion verdicts" rather than recall % per
        # the panel's marketing-risk gate (KS-C-3). The number is advisory;
        # never auto-stripped — toggle in the export filter handles opt-in.
        recs.append(
            f"{swapped_count} pairs flagged with high-confidence inversion verdict "
            f"(swap-invariant judge prefers rejected). Review before applying — see "
            f"polarity_uncertain for additional advisory candidates."
        )
    if polarity_uncertain_count > 0:
        recs.append(
            f"{polarity_uncertain_count} pairs have polarity in the uncertain band "
            f"(-0.5, 0) — judge mildly preferred rejected but below the inversion "
            f"threshold. Advisory only; do not auto-strip."
        )
    if low_confidence_count > max(5, int(0.1 * len(scored))):
        recs.append(f"{low_confidence_count} pairs had high disagreement between order-swapped judge runs — low-confidence labels.")
    if prompt_conflict_pair_count > 0:
        recs.append(
            f"{prompt_conflict_pair_count} pair(s) of rows share a prompt with the preference direction flipped (affecting {prompt_conflict_row_count} rows total) — DPO gradient conflict."
        )
    if prompt_conflict_sampled_groups > 0:
        recs.append(
            f"{prompt_conflict_sampled_groups} prompt group(s) exceeded {PROMPT_CONFLICT_GROUP_CAP} rows — conflict detection sampled at N={PROMPT_CONFLICT_GROUP_CAP}; the actual conflict count may be higher."
        )
    if polarity_judge_timeout_count > 0 or polarity_budget_hit:
        # S3.1.1: surface the effective budget (override or module-level), not
        # the module-level constant — async users get a 3hr budget, sync users
        # 300s. The recommendation copy now reflects what actually fired.
        cap = (
            int(polarity_budget_s)
            if polarity_budget_s and polarity_budget_s > 0
            else _POLARITY_PASS_BUDGET_S
        )
        recs.append(
            f"Polarity pass timed out on {polarity_judge_timeout_count} pair(s)"
            + (f" after the {cap}s wall-clock budget" if polarity_budget_hit else "")
            + " — re-run with a higher CLEANER_POLARITY_PASS_BUDGET_S or smaller sample for full coverage."
        )
    if polarity_judge_error_count > 0:
        recs.append(
            f"Polarity pass hit {polarity_judge_error_count} judge error(s) (provider/parse failures) — affected pairs are flagged `polarity_judge_error`."
        )
    # T_SIMPO_MARGIN: opt-in GPU-required pass that computes the actual
    # quantity SimPO trains on. Lives under its own `simpo_margin` key so
    # downstream consumers (UI, audits) can find it without dredging
    # through the structural summary.
    simpo_margin_report: Dict[str, Any] = {"computed": False, "skip_reason": "not_requested"}
    if enable_simpo_margin_check:
        from modelbrew_cleaner import simpo_margin as _simpo_margin
        beta_gamma_tuples: Optional[List[tuple]] = None
        if simpo_beta_gamma:
            beta_gamma_tuples = [(float(b), float(g)) for b, g in simpo_beta_gamma if isinstance(b, (int, float)) and isinstance(g, (int, float))]
        simpo_margin_report = _simpo_margin.compute_simpo_margins(
            pairs,
            base_model=target_base_model or DEFAULT_TOKENIZER_MODEL,
            max_pairs=simpo_margin_max_pairs,
            progress_cb=progress_cb,
        )
        if beta_gamma_tuples and simpo_margin_report.get("computed"):
            # Recompute γ-feasibility against the customer's chosen (β, γ) set.
            simpo_margin_report["gamma_feasibility"] = _simpo_margin._gamma_feasibility(
                simpo_margin_report.get("margins") or [], beta_gamma_tuples
            )
        if simpo_margin_report.get("computed"):
            advisory = _simpo_margin.gamma_advisory(simpo_margin_report)
            if advisory:
                recs.append(f"SimPO margin (sampled {simpo_margin_report['sampled_pair_count']} pairs): {advisory}")
        elif simpo_margin_report.get("skip_reason") not in (None, "not_requested"):
            silent_skips["simpo_margin"] = simpo_margin_report["skip_reason"]

    if silent_skips:
        # User-facing summary so the dashboard never implies a clean result on
        # a check that didn't actually run.
        skip_names = ", ".join(sorted(silent_skips.keys()))
        recs.append(
            f"{len(silent_skips)} detector(s) did not run on this scan ({skip_names}) — see _silent_skip_summary for reasons."
        )

    return {
        "format_detected": fmt,
        "total_pairs": total,
        "_silent_skip_summary": silent_skips,
        "simpo_margin": simpo_margin_report,
        "summary": {
            "identity_pair_count": identity_count,
            "duplicate_pair_count": exact_dupes,
            "near_duplicate_pair_count": near_dupes,
            "near_identical_semantic_count": near_identical_semantic,
            "missing_prompt_count": missing_prompt_count,
            "chosen_refusal_count": refusal_chosen,
            "rejected_refusal_count": refusal_rejected,
            "length_gaming_share": round(length_gaming_share, 3),
            "length_gaming_threshold": active_length_threshold,
            "length_metric_mode": length_mode,
            "length_metric_tokenizer": target_base_model or DEFAULT_TOKENIZER_MODEL,
            "polarity_mean": round(polarity_mean, 3) if polarity_mean is not None else None,
            "polarity_scored_count": len(scored),
            "likely_swapped_count": swapped_count,
            "polarity_uncertain_count": polarity_uncertain_count,
            "zero_signal_count": zero_signal_count,
            "polarity_low_confidence_count": low_confidence_count,
            "polarity_judge_timeout_count": polarity_judge_timeout_count,
            "polarity_judge_error_count": polarity_judge_error_count,
            "polarity_budget_hit": polarity_budget_hit,
            # S3.1.1: surface the effective budget that was used so callers
            # (status endpoint / SOC review) can verify the inner cap matched
            # the outer wall-clock budget. None means no override → module
            # default of _POLARITY_PASS_BUDGET_S.
            "polarity_budget_s_used": (
                int(polarity_budget_s)
                if polarity_budget_s and polarity_budget_s > 0
                else _POLARITY_PASS_BUDGET_S
            ),
            "polarity_ensemble_enabled": ensemble_judges,
            # `prompt_conflict_count` retained for back-compat — it equals
            # the row count (rows flagged), NOT the pair count. The two new
            # explicit counters disambiguate (RT2 finding F9 2026-04-30 PM3).
            "prompt_conflict_count": prompt_conflict_row_count,
            "prompt_conflict_row_count": prompt_conflict_row_count,
            "prompt_conflict_pair_count": prompt_conflict_pair_count,
            "prompt_conflict_sampled_groups": prompt_conflict_sampled_groups,
            "prompt_conflict_group_cap": PROMPT_CONFLICT_GROUP_CAP,
        },
        "recommendations": recs,
        "rows": per_row,
    }


def _parse_polarity(text: str):
    """Parse polarity JSON. Returns (polarity int, issues list, reason str, axes dict).

    Reads the new CoT-first schema {reasoning, axes, polarity, issues} and
    falls back gracefully to the old {polarity, issues, reason} schema. `axes`
    is None if the model returned the legacy shape.
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("\n", 1)[0]
    try:
        data = json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end + 1])
            except Exception:
                return None
        else:
            return None
    if not isinstance(data, dict):
        return None

    raw_polarity = data.get("polarity")
    try:
        polarity = int(raw_polarity)
    except (TypeError, ValueError):
        return None
    polarity = max(-2, min(2, polarity))

    raw_issues = data.get("issues", [])
    issues = []
    if isinstance(raw_issues, list):
        for it in raw_issues:
            if isinstance(it, str) and it.strip():
                issues.append(it.strip()[:120])
    issues = issues[:6]

    # New schema uses "reasoning"; old schema uses "reason". Prefer reasoning
    # but fall back so the parser stays back-compatible with judges that still
    # emit the legacy shape.
    reason = data.get("reasoning") or data.get("reason")
    if not isinstance(reason, str):
        reason = None
    if reason:
        reason = reason[:600]

    axes = None
    raw_axes = data.get("axes")
    if isinstance(raw_axes, dict):
        a = raw_axes.get("a") or raw_axes.get("A")
        b = raw_axes.get("b") or raw_axes.get("B")
        if isinstance(a, list) and isinstance(b, list) and len(a) == 4 and len(b) == 4:
            try:
                axes = {
                    "a": [int(x) for x in a],
                    "b": [int(x) for x in b],
                }
            except (TypeError, ValueError):
                axes = None

    return polarity, issues, reason, axes


def is_available() -> bool:
    """Polarity scoring requires an LLM provider. Structural checks always work."""
    return resolve_provider() is not None
