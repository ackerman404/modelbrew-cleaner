import re
import hashlib
import statistics
import contextvars
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from modelbrew_cleaner.schemas import (
    Issue, Severity, TaskType, CONTEXT_WINDOWS,
    MODELBREW_INSTRUCTION_MAX_CHARS, MODELBREW_OUTPUT_MAX_CHARS,
    MODELBREW_MIN_ROWS_WARNING,
)
from modelbrew_cleaner.text_utils import extract_text, extract_output, extract_instruction

VALID_ROLES = {"system", "user", "assistant", "tool"}

# Expanded GPT slop patterns (~24)
SLOP_OPENERS = [
    r"(?i)^certainly[!\.,]",
    r"(?i)^great question",
    r"(?i)^i'?d be happy to help",
    r"(?i)^of course[!\.,]",
    r"(?i)^absolutely[!\.,]",
    r"(?i)^sure[!\.,]",
    r"(?i)^here'?s a revised version",
    r"(?i)^as an ai language model",
    r"(?i)^that'?s a (great|excellent|wonderful|fantastic) question",
    r"(?i)^thank you for (asking|your question|reaching out)",
    r"(?i)^i'?m glad you asked",
    r"(?i)^what a (great|good|excellent|interesting) question",
    r"(?i)^let me (explain|break this down|walk you through)",
    r"(?i)^to answer your question",
    r"(?i)^i appreciate (your|the) question",
]

SLOP_CLOSERS = [
    r"(?i)i hope this helps[\.\!]?\s*$",
    r"(?i)let me know if you have any (other )?questions[\.\!]?\s*$",
    r"(?i)let me know if you'?d like[\.\!]?\s*$",
    r"(?i)feel free to ask[\.\!]?\s*$",
    r"(?i)don'?t hesitate to (reach out|ask|contact)[\.\!]?\s*$",
    r"(?i)happy to (help|elaborate|assist|dive deeper)[\.\!]?\s*$",
    r"(?i)i'?m here (to help|if you need)[\.\!]?\s*$",
    r"(?i)is there anything else[\.\!?\s]*$",
    r"(?i)hope that helps[\.\!]?\s*$",
]

PLACEHOLDER_RE = re.compile(r"(?i)\b(i don'?t know|n/?a|todo|tbd|lorem ipsum|placeholder|insert (?:your |an? )?answer here|as an ai language model|i cannot provide real-time)\b")

REFUSAL_RE = re.compile(
    r"(?i)\b("
    r"i'?m not able to assist|i must decline|i cannot assist|i can'?t help with"
    r"|it would be inappropriate for me|as a responsible ai"
    r"|i should point out that this is|i'?m unable to provide"
    r"|i cannot provide|i'?m not able to provide|i cannot fulfill"
    r")\b"
)

# KS-F-3 (RT 2026-05-01): regulated-data presets that hard-block external-API
# refusal classifiers (no remote WildGuard / OpenAI moderation calls). The
# cleaner forces auto-strip OFF for these presets server-side regardless of
# the client toggle.
#
# Wave 1 B5 expansion (2026-05-03): added the 5 explicit regulatory standards
# the spec cites (hipaa, gdpr, cjis, itar, cmmc) plus reasonable common
# aliases. RT P0 #6 — without alias coverage, B5's polarity hard-block on
# regulated data is a no-op for any user typing "phi", "pci", "ferpa", etc.
# Frozenset keeps lookups O(1) and the constant immutable.
REGULATED_DATA_DOMAINS = frozenset({
    # Original 5 (KS-F-3 baseline — must remain to preserve backward compat).
    "medical", "legal", "finance", "regulated", "hipaa",
    # Wave 1 B5: explicit standards.
    "gdpr", "cjis", "itar", "cmmc",
    # Wave 1 B5: aliases (per disposition lock).
    "phi", "pci", "health", "healthcare", "legal-regulated",
    "defense", "gov", "government", "compliance",
    # Wave 1 S3.1.5 (P1-1 / RT P1-1 / DQ P1-3): federal regulations the
    # audit panel surfaced as P1 misses. Customers typing any of these
    # ship PHI to Gemini under the pre-fix posture.
    "ferpa",       # US Family Educational Rights and Privacy Act
    "sox",         # Sarbanes-Oxley financial regulation
    "ccpa",        # California Consumer Privacy Act
    "cui",         # Controlled Unclassified Information (federal)
    "pci-dss",     # PCI Data Security Standard (formal acronym for `pci`)
    # Clinical-domain aliases the panel demanded.
    "clinical", "pharma", "ehr", "patient", "ephi",
    "health-care", "hipaa-compliant", "protected-health-info",
    "medical-research",
    # Geo / export-control variants.
    "eu-data", "us-export-control",
})


_LOG_INJECT_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_LOG_INJECT_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _safe_log_value(s, max_len: int = 64) -> str:
    """S3.1.4 (P0-5 / RT P0 #3): sanitize a user-controlled string before
    interpolating into a log line. Closes log-injection where a newline
    in `data_domain` (or any other audit field) splits the WARN log entry
    into multiple records, forging fake `polarity_block` events against
    arbitrary file_ids in the SOC chain-of-custody log.

    Behavior:
      - None / empty → "" (caller can format around)
      - Replace ANSI escape sequences with "?"
      - Replace control chars (\\x00-\\x1f, \\x7f) with " "
        (newline / CR / TAB / NUL / DEL all collapse to a single space)
      - Truncate to max_len chars; suffix "..." when truncated
      - Always returns a str (call-sites use %s formatter unchanged)

    NOT a Python repr() — repr's quoting fights with the WARN copy and
    SOC-grep tooling. Plain sanitized strings stay greppable while no
    longer carrying control chars that line-based parsers honor."""
    if s is None:
        return ""
    s = str(s)
    if not s:
        return ""
    # Strip ANSI escape sequences first (they contain the ESC control char
    # at \x1b which would also be caught by the control-char regex but we
    # want to remove the whole CSI sequence, not just the ESC).
    s = _LOG_INJECT_ANSI_RE.sub("?", s)
    # Replace control chars (newline / CR / TAB / NUL / vertical tab / etc.)
    # with a single space so the audit line stays a single line.
    s = _LOG_INJECT_CONTROL_RE.sub(" ", s)
    # Truncate.
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def canonicalize_domain(s: str) -> str:
    """Normalize a data_domain string for safety-gate membership checks.

    NFKC removes Unicode lookalikes (e.g. Cyrillic 'е' U+0435 → Latin 'e'),
    strip removes whitespace, lower removes case. The final ASCII-only
    guard rejects strings that still contain non-ASCII characters after
    NFKC normalization (defense-in-depth against future homoglyph variants
    that NFKC doesn't fold).

    RT-1 panel 2026-05-02 #5: Cyrillic 'е' in "mеdical" was bypassing the
    REGULATED_DATA_DOMAINS membership check because plain
    .strip().lower() doesn't normalize Unicode lookalikes. Centralizing
    on this helper closes that bypass at all 4 call sites.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    return s if s.isascii() else ""


class _ClassifierDisabled(Exception):
    """Raised inside the validator hot path to short-circuit ML classifier
    invocation when the user did not opt in via `enable_refusal_classifier`.
    Caught locally so the regex fast-path verdict is preserved."""
    pass

# Stash the active ScanOptions so per-row validators called deep inside
# _validate_quality can read `data_domain` without re-threading every
# function signature. Set in run_validations + revalidate_rewritten_rows.
_RUN_OPTIONS = contextvars.ContextVar("_RUN_OPTIONS", default=None)


def _get_run_options():
    return _RUN_OPTIONS.get()


def _refusal_external_allowed(options) -> bool:
    if options is None:
        return True
    domain = getattr(options, "data_domain", None)
    if not domain:
        return True
    # KS-F-3 RT KILLSHOT 3: strip + lower so " medical " or "Medical\t" can't
    # bypass the regulated-data hard-block by submitting whitespace/case
    # variants. RT-1 panel 2026-05-02 #5: also NFKC-normalize so Cyrillic
    # 'е' in "mеdical" can't bypass via Unicode lookalikes.
    return canonicalize_domain(domain) not in REGULATED_DATA_DOMAINS

UNFINISHED_PATTERNS = [
    re.compile(r"\.\.\.\s*$"),
    re.compile(r"[,;:]\s*$"),
    re.compile(r"\b(?:and|or|but|nor|yet|so|with|for|the|a|an)\s*$"),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
API_KEY_RE = re.compile(r"\b(sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{36}|AKIA[A-Z0-9]{16})\b")
PASSWORD_RE = re.compile(r"(?i)\b(password|passwd)\s*[:=]\s*\S+")
ADDRESS_RE = re.compile(r"\b\d{2,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:St|Street|Ave|Avenue|Blvd|Boulevard|Dr|Drive|Ln|Lane|Rd|Road|Way|Ct|Court|Pl|Place|Cir|Circle|Terr|Terrace|Pkwy|Parkway)\.?\b")
CREDIT_CARD_RE = re.compile(r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[\s]?[\dA-Z]{4}[\s]?(?:[\dA-Z]{4}[\s]?){2,7}[\dA-Z]{1,4}\b")
DOB_RE = re.compile(r"\b(?:0[1-9]|1[0-2])[/-](?:0[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}\b")
HTML_RE = re.compile(r"<\s*/?[a-zA-Z][^>]*>")
MARKDOWN_RE = re.compile(r"(?:^|\s)(?:#{1,6}\s|[*_]{2,}|```|^\s*[-*+]\s|\[.+?\]\(.+?\))", re.MULTILINE)
EXCESSIVE_WS_RE = re.compile(r"\n{3,}|\t|[ ]{4,}")

# ---------------------------------------------------------------------------
# Military / OPSEC-sensitive patterns
# ---------------------------------------------------------------------------
# Added 2026-04-22 after probe against d4_military_train.jsonl revealed that
# classification markings, MGRS grids, EDIPI numbers, and lat/long coords all
# leaked through untouched. Training on data containing these is a
# catastrophic product failure for any customer in the defense/gov space.

# Classification markings. CUI/FOUO/SECRET/TS/CONFIDENTIAL + portion markers
# (TS//, S//, C//, NOFORN, REL TO, ORCON). Word-boundary at start so common
# words like "secretly" don't match.
CLASSIFICATION_RE = re.compile(
    r"(?:^|\s|\()"
    r"(?:"
    r"CUI(?://[A-Z/]+)?"                     # CUI, CUI//NOFORN, CUI//SP-CTI
    r"|FOUO"                                 # For Official Use Only
    r"|SECRET(?://[A-Z, /]+)?"               # SECRET, SECRET//REL TO USA, FVEY
    r"|TOP\s*SECRET(?://[A-Z, /]+)?"         # TOP SECRET, TOP SECRET//SI
    r"|CONFIDENTIAL(?://[A-Z, /]+)?"
    r"|(?:TS|S|C)//(?:SI|TK|HCS|ORCON|NOFORN|REL\s+TO|FVEY|FGI)"  # portion markers
    r"|NOFORN\b"                             # standalone Not Releasable to Foreign Nationals
    r"|REL\s+TO\s+[A-Z]{3}(?:\s*,\s*[A-Z]{3})*"  # REL TO USA, GBR, AUS
    r")"
    r"(?=[\s/,.]|$)"
)

# MGRS grid coordinates. Two formats:
#   - Spaced: "18T VL 8172 7519"  (zone + band + 2-letter square + easting + northing)
#   - Compact: "18TVL81727519" or "42SWD12345678"
# Zone is 1-60, band is C-X (excluding I, O). Easting/northing pairs 2-10 digits.
MGRS_RE = re.compile(
    r"\b(?:[1-9]|[1-5]\d|60)[C-HJ-NP-X]\s?[A-HJ-NP-Z]{2}\s?\d{2,5}\s?\d{2,5}\b"
)

# EDIPI / DOD ID — 10-digit number, disambiguated from phone numbers by
# requiring an EDIPI/DOD ID/DODID label within 30 chars. Without context these
# are indistinguishable from phone numbers; with context they're OPSEC-critical.
EDIPI_RE = re.compile(
    r"(?i)\b(?:EDIPI|DOD\s*ID|DODID|DOD\s+Identification)\b[^0-9\n]{0,30}(\d{10})\b"
)

# Date-Time Group (military format): DDHHMMZMMMYY e.g. 301430ZAPR26.
# Also accepts DDHHMM<timezone-letter>MMMYY. Timezone letters A-Z except J.
DTG_RE = re.compile(
    r"\b(?:0[1-9]|[12]\d|3[01])(?:[01]\d|2[0-3])[0-5]\d[A-IK-Z](?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{2}\b"
)

# Lat/long with cardinal direction. Pattern: DD.DDDDN DDD.DDDDE (or W, S).
# Only flags when BOTH coordinates present within 30 chars of each other to
# reduce FPs on "38 percent" etc.
LATLONG_RE = re.compile(
    r"-?\d{1,3}\.\d{3,}\s*[NS][\s,]+-?\d{1,3}\.\d{3,}\s*[EW]"
    r"|-?\d{1,3}\.\d{3,}[°]?[\s,]+-?\d{1,3}\.\d{3,}[°]?(?=[^\w]|$)"
)

# DoD / IC network designators. These appear widely in public documents
# (DoD budget reports, Wikipedia, academic papers), so we flag them as
# suggestions rather than criticals — the user decides whether context
# makes them OPSEC-relevant.
NETWORK_REF_RE = re.compile(r"\b(?:SIPRNet|SIPRNET|NIPRNet|NIPRNET|JWICS|CENTRIX|STONEGHOST)\b")


def run_validations(rows, target_profile, options=None, progress_cb=None):
    """progress_cb(message: str, pct: int) — optional hook for live progress updates."""
    # KS-F-3: regulated-data hard-block. When the user marked the dataset as
    # medical/legal/finance/hipaa/regulated, force auto_strip_refusals=False
    # server-side regardless of the client toggle. This is a HARD invariant —
    # the frontend cannot override.
    if options is not None and not _refusal_external_allowed(options):
        try:
            options.auto_strip_refusals = False
        except Exception:
            pass
    # Stash options for deep-call sites (refusal classifier reads
    # data_domain to enforce the regulated-data hard-block).
    # KS-F-3 audit P0: must be try/finally — without the guard, an exception
    # anywhere in this 130-line function leaks the contextvar across requests
    # on the same Modal worker, silently disabling the regulated-data block
    # for whoever runs next.
    _opts_token = _RUN_OPTIONS.set(options)
    try:
        return _run_validations_inner(rows, target_profile, options, progress_cb)
    finally:
        _RUN_OPTIONS.reset(_opts_token)


def _run_validations_inner(rows, target_profile, options, progress_cb):
    def _note(msg, pct):
        if progress_cb:
            try:
                progress_cb(msg, pct)
            except Exception:
                pass
    # Clear all issues and review flags before re-validation (prevents stale state after autofix)
    for row in rows:
        row.issues = []
        row.metadata.pop("needs_review", None)
        row.judge_score = None
        row.judge_reason = None
        row.judge_defect_category = None
        row.judge_confidence = None
        row.toxicity_score = None
        # NOTE: geval_score / geval_reason / reference_output are intentionally
        # NOT cleared here. Autofix calls run_validations(options=None) which
        # skips _run_advanced — wiping geval scores there would silently zero
        # out the user's reference-based assessment every autofix cycle. The
        # rewrite pass (which does change the response text) explicitly
        # invalidates them below in _run_advanced.

    # --- Phase 1: Sequential validators (establish base issues) ---

    # Per-row structural validators first
    for row in rows:
        _validate_structural(row)

    # Per-row quality validators (skip rows with critical structural issues)
    context_window = CONTEXT_WINDOWS.get(target_profile, 4096) if isinstance(target_profile, str) else CONTEXT_WINDOWS.get(target_profile.value, 4096)
    for row in rows:
        has_critical_structural = any(
            i.severity == Severity.critical and i.code in {
                "invalid_jsonl", "empty_row", "unrecognized_schema",
                "empty_file", "missing_messages",
            }
            for i in row.issues
        )
        if not has_critical_structural:
            _validate_quality(row, context_window)

    # ModelBrew-specific validators (per-row char limits)
    profile = target_profile if isinstance(target_profile, str) else target_profile.value
    if profile == "modelbrew":
        for row in rows:
            _validate_modelbrew_limits(row)

    # These must run before parallel phase:
    # - file_too_large and csv_consistency are cheap dataset-level checks
    # - duplicates must run before near_duplicates (near-dup skips exact dups)
    _validate_file_too_large(rows)
    _validate_csv_consistency(rows)
    _validate_duplicates(rows)

    # --- Phase 2: Independent whole-dataset validators in parallel ---
    # These only READ rows and APPEND issues — no dependencies on each other.
    # list.append() is thread-safe in CPython (GIL), so concurrent appends are safe.
    parallel_validators = [
        _validate_near_duplicates,
        _validate_duplicate_outputs,
        _validate_system_prompt_consistency,
        _validate_duplicate_boilerplate,
        _validate_mixed_schema,
        _validate_class_imbalance,
        _validate_length_outliers,
        _validate_duplicate_conversations,
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        for fn in parallel_validators:
            futures.append(pool.submit(fn, rows))
        for f in as_completed(futures):
            f.result()  # Raise any exceptions

    # --- Phase 3: Final scoring (needs all issues present) ---

    # ModelBrew row count warning
    if profile == "modelbrew":
        _validate_modelbrew_row_count(rows)

    # Per-row quality score + needs_review flag
    REVIEW_CODES = {"duplicate_near", "gpt_slop", "duplicate_boilerplate",
                    "inconsistent_system_prompt", "placeholder_answer", "unfinished_response",
                    "repetitive_output"}
    for row in rows:
        score = 100
        for issue in row.issues:
            if issue.severity == Severity.critical:
                score -= 30
            elif issue.severity == Severity.warning:
                score -= 10
            elif issue.severity == Severity.suggestion:
                score -= 3
        row.quality_score = max(0, score)
        if any(i.code in REVIEW_CODES for i in row.issues):
            row.metadata["needs_review"] = True
        else:
            row.metadata.pop("needs_review", None)

    # Prebuilt concept scoring — pure-regex heuristics (no embeddings, no API),
    # so cheap enough to run unconditionally. Populates row.concept_scores with
    # prebuilt:* keys the UI can surface as filters. See concepts_prebuilt.py.
    try:
        from modelbrew_cleaner import concepts_prebuilt
        concepts_prebuilt.score_prebuilt_concepts(rows)
    except Exception:
        # Failure in a presentational scorer must not break a scan.
        pass

    # --- Phase 4: Advanced analytics (opt-in via ScanOptions) ---
    if options is not None:
        _run_advanced(rows, options, progress_cb=_note)

    return rows


def _run_advanced(rows, options, progress_cb=None):
    """Run optional ML/LLM-based analytics. Failures here are non-fatal."""
    def _emit(msg, pct):
        if progress_cb:
            try:
                progress_cb(msg, pct)
            except Exception:
                pass

    if getattr(options, "enable_toxicity_ml", False):
        try:
            _emit("Running ML toxicity classifier…", 55)
            from modelbrew_cleaner import toxicity
            toxicity.score_rows(rows, progress_cb=_emit)
        except Exception as e:
            _emit(f"ML toxicity failed ({type(e).__name__}) — continuing with regex toxicity only.", 55)

    if getattr(options, "enable_semantic_dedup", False):
        try:
            _emit("Catching paraphrase duplicates via embeddings…", 62)
            from modelbrew_cleaner import semantic_dedup
            threshold = float(getattr(options, "semantic_dedup_threshold", 0.97))
            semantic_dedup.detect_semantic_duplicates(rows, threshold=threshold)
        except Exception:
            pass

    if getattr(options, "enable_llm_judge", False):
        try:
            _emit(f"Scoring {len(rows):,} rows with AI judge…", 60)
            from modelbrew_cleaner import llm_judge
            judge_stats = llm_judge.score_rows(
                rows,
                sample_rate=float(getattr(options, "judge_sample_rate", 1.0)),
                max_rows=int(getattr(options, "judge_max_rows", 2000)),
                progress_cb=_emit,
            )
            # Stash coverage stats on rows[0].metadata for _build_summary to
            # pick up. Bug #15 (2026-04-30) — without this the dashboard
            # reports judge_mean_score as if the whole dataset was evaluated
            # when in fact the 5-min budget cap may have stopped at 4-6%.
            if rows and isinstance(judge_stats, dict):
                rows[0].metadata["_judge_pass_stats"] = judge_stats
        except Exception as e:
            # Don't hide LLM failures behind a silent scan — surface to the UI
            # so a 25-min hang never looks like "session timed out" again.
            _emit(f"AI judge failed ({type(e).__name__}) — continuing with regex-only scan.", 85)

    if getattr(options, "enable_label_errors", False):
        try:
            _emit("Cross-checking instruction/response alignment…", 80)
            from modelbrew_cleaner import label_errors
            label_errors.detect_label_errors(rows)
        except Exception:
            pass

    # Rewrite must run AFTER judge so it can consume row.judge_issues.
    if getattr(options, "enable_llm_rewrite", False):
        try:
            # Snapshot each row's current quality_score so we can report an
            # honest "rewritten rows: avg X → avg Y" delta after rewrite.
            # Comparing per-row quality to per-row quality is apples-to-apples;
            # comparing per-row avg to dataset aggregate is not.
            for row in rows:
                if row.quality_score is not None:
                    row.metadata["_pre_rewrite_quality"] = row.quality_score

            _emit("Rewriting low-scored rows with fact preservation…", 88)
            from modelbrew_cleaner import llm_rewrite
            llm_rewrite.rewrite_rows(
                rows,
                max_rows=int(getattr(options, "rewrite_max_rows", 500)),
                progress_cb=_emit,
            )
            _emit("Re-scoring rewritten rows…", 98)
            revalidate_rewritten_rows(rows, getattr(options, "target_profile", "modelbrew"), options=options)
        except Exception as e:
            _emit(f"AI rewrite failed ({type(e).__name__}) — skipping rewrite stage.", 98)

    # 2026-04-23 flagship batch — all free-tier, all auto-gate on format
    # detection. Default-on in ScanOptions. Wrapped in try/except apiece so
    # any single failure can't wreck the overall scan.
    if getattr(options, "enable_weak_supervision", True):
        try:
            from modelbrew_cleaner import weak_supervision
            weak_supervision.apply_labeling_functions(rows)
        except Exception:
            pass

    if getattr(options, "enable_dpo_checks", True):
        try:
            from modelbrew_cleaner import dpo_cleaner
            dpo_cleaner.validate_dpo_rows(rows)
        except Exception:
            pass

    # Paid-tier DPO inversion check. Independent flag from `enable_dpo_checks`
    # because it judges every chosen+rejected side via the LLM and costs real
    # money — must be opt-in. Phase 1 closure left this as a phantom flag with
    # no schema field; wired here in a later phase.
    if getattr(options, "enable_dpo_inversion_check", False):
        try:
            from modelbrew_cleaner import dpo_cleaner
            inversions = dpo_cleaner.detect_preference_inversions(
                rows, options=options, progress_cb=_emit,
            )
            if inversions:
                _emit(f"Found {inversions} likely preference inversions.", 91)
        except Exception:
            pass

    if getattr(options, "enable_tool_call_validation", True):
        try:
            from modelbrew_cleaner import tool_call_validator
            tool_call_validator.validate_rows(
                rows,
                tool_schemas=getattr(options, "tool_call_schemas", None),
            )
        except Exception:
            pass

    # Model-fit scoring only runs when the user named a target base model.
    target_model = getattr(options, "target_base_model", None)
    if target_model:
        try:
            from modelbrew_cleaner import model_profiles
            model_profiles.score_rows_for_model(rows, target_model)
        except Exception:
            pass

    # Label-error v2 runs AFTER judge so it has judge_score to compare
    # against. Module is a no-op when judge_score is None.
    if getattr(options, "enable_label_error_v2", True):
        try:
            from modelbrew_cleaner import label_error_v2
            label_error_v2.detect_label_errors_v2(rows)
        except Exception:
            pass

    # G-Eval (reference-based) runs LAST so it scores the final response text —
    # including any rewrites. Running it before rewrite would leave stale scores
    # on every rewritten row. No-op if the user didn't provide references or
    # didn't enable the toggle — the module checks both.
    from modelbrew_cleaner import geval_judge
    if geval_judge.is_enabled(options):
        try:
            # If the user named a reference column in the wizard that wasn't
            # auto-detected at upload, backfill row.reference_output now from
            # row.raw. Safe to call unconditionally — a no-op on rows that
            # already have a reference resolved.
            geval_judge.populate_references(
                rows,
                column_hint=getattr(options, "reference_column", None),
            )
            _emit("Scoring rows against reference answers (G-Eval)…", 92)
            geval_judge.score_rows_geval(
                rows,
                sample_rate=float(getattr(options, "judge_sample_rate", 1.0)),
                max_rows=int(getattr(options, "judge_max_rows", 2000)),
                progress_cb=_emit,
                options=options,
            )
        except Exception:
            pass


# Codes the LLM rewrite is designed to address. Cleared optimistically on
# successfully-rewritten rows (re-run of per-row validators will re-add any
# that still apply to the new content).
REWRITE_ADDRESSABLE_CODES = {
    "low_judge_score", "gpt_slop", "placeholder_answer", "unfinished_response",
    "repetitive_output", "refusal_response", "refusal_response_soft",
    "short_output", "empty_output",
    "pii_email", "pii_phone", "pii_ssn", "pii_api_key", "pii_password",
    "pii_address", "pii_credit_card", "pii_iban", "pii_dob", "pii_ip",
    "pii_name_heuristic",
}

_PER_ROW_REVIEW_CODES = {
    "duplicate_near", "gpt_slop", "duplicate_boilerplate",
    "inconsistent_system_prompt", "placeholder_answer", "unfinished_response",
    "repetitive_output",
}


def revalidate_rewritten_rows(rows, target_profile, options=None):
    """Re-run per-row validators on rows that were successfully rewritten.

    Keeps cross-row issues (duplicates, class imbalance, etc.) intact since a
    single-row rewrite can't affect them. Clears judge scores on rewritten
    rows to prevent self-preference bias from contaminating aggregate stats.

    KS-F-3 audit P0: accept `options` so the regulated-data hard-block
    survives the rewrite revalidation pass. Without this, rewritten rows are
    revalidated with `_RUN_OPTIONS=None` → refusal classifier sees
    `external_allowed=True` → on a HIPAA dataset, the rewriter could re-flag
    a row using the un-gated path. Set the contextvar in try/finally so
    exceptions don't leak it across requests.
    """
    profile_str = target_profile if isinstance(target_profile, str) else getattr(target_profile, "value", "modelbrew")
    context_window = CONTEXT_WINDOWS.get(profile_str, 4096)

    _opts_token = _RUN_OPTIONS.set(options)
    try:
        return _revalidate_rewritten_rows_inner(rows, profile_str, context_window)
    finally:
        _RUN_OPTIONS.reset(_opts_token)


def _revalidate_rewritten_rows_inner(rows, profile_str, context_window):
    for row in rows:
        if not (getattr(row, "cleaned", False) and row.metadata.get("rewrite_changes") is not None):
            continue

        # Drop issues the rewrite was designed to address. Per-row validators
        # below will re-add any that still apply to the NEW output.
        row.issues = [i for i in row.issues if i.code not in REWRITE_ADDRESSABLE_CODES]

        # Judge scores are invalid on rewritten rows (self-preference bias —
        # same model wrote and scored). Clear and flag for UI disclosure.
        row.judge_score = None
        row.judge_reason = None
        row.judge_defect_category = None
        row.judge_confidence = None
        row.metadata["judge_invalid_post_rewrite"] = True

        # Also drop any pre-existing per-row quality issues (structural keeps)
        # so we don't double-add after re-running the quality validator.
        row.issues = [
            i for i in row.issues
            if i.code not in {
                "empty_output", "short_output", "empty_instruction", "short_instruction",
                "long_output", "long_instruction", "output_exceeds_ctx", "instruction_exceeds_ctx",
                "placeholder_answer", "unfinished_response", "repetitive_output",
                "refusal_response", "refusal_response_soft",
                "gpt_slop", "modelbrew_instruction_too_long",
                "modelbrew_output_too_long",
            }
        ]

        has_critical_structural = any(
            i.severity == Severity.critical and i.code in {
                "invalid_jsonl", "empty_row", "unrecognized_schema",
                "empty_file", "missing_messages",
            }
            for i in row.issues
        )
        if not has_critical_structural:
            _validate_quality(row, context_window)
        if profile_str == "modelbrew":
            _validate_modelbrew_limits(row)

        # Strip formatting-style detectors that the rewriter naturally trips:
        # it produces markdown bullets, headers, and "Additional Context" blocks
        # by design — those trip markdown_noise / excessive_whitespace / gpt_slop
        # / repetitive_output detectors tuned for messy original data.
        # Penalizing the rewriter for the formatting it was paid to add caused
        # 90→84 dataset-score regressions on dense military content
        # (User-New.jsonl, 2026-04-23). Structural / PII / length checks stay.
        row.issues = [
            i for i in row.issues
            if i.code not in {
                "gpt_slop", "markdown_noise",
                "repetitive_output", "excessive_whitespace",
            }
        ]

        score = 100
        for issue in row.issues:
            if issue.severity == Severity.critical:
                score -= 30
            elif issue.severity == Severity.warning:
                score -= 10
            elif issue.severity == Severity.suggestion:
                score -= 3
        row.quality_score = max(0, score)

        if any(i.code in _PER_ROW_REVIEW_CODES for i in row.issues):
            row.metadata["needs_review"] = True
        else:
            row.metadata.pop("needs_review", None)


def _validate_structural(row):
    # Parse errors from parser (stored in metadata by normalizer)
    parse_error = row.metadata.get("parse_error")
    if parse_error:
        row.issues.append(Issue(
            code=parse_error,
            severity=Severity.critical,
            message=f"Parsing error: {parse_error}",
            row_index=row.row_index,
        ))
        return

    # JSON array detection (stored in metadata by normalizer)
    if row.metadata.get("was_json_array"):
        row.issues.append(Issue(
            code="json_array_not_jsonl",
            severity=Severity.warning,
            message="File is a JSON array labeled as .jsonl — parsed successfully, safe to use.",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # ShareGPT format (stored in metadata by normalizer — already converted)
    if row.metadata.get("sharegpt_format"):
        row.issues.append(Issue(
            code="sharegpt_format",
            severity=Severity.suggestion,
            message="ShareGPT format detected (from/value) — auto-converted to role/content.",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # Dual format (both messages and instruction/output in same row)
    if row.metadata.get("dual_format"):
        row.issues.append(Issue(
            code="dual_format",
            severity=Severity.suggestion,
            message="Row has both messages and instruction/output keys — messages format used.",
            row_index=row.row_index,
        ))

    # Wrong types — normalizer coerced non-string values to string and flagged them
    for field_name in (row.metadata.get("wrong_type_fields") or []):
        row.issues.append(Issue(
            code="wrong_type",
            severity=Severity.warning,
            message=f"Field '{field_name}' was not a string — coerced automatically",
            row_index=row.row_index,
            field=field_name,
        ))

    # Unrecognized schema
    if row.task_type == TaskType.unknown:
        row.issues.append(Issue(
            code="unrecognized_schema",
            severity=Severity.critical,
            message="Row does not match any known fine-tuning format",
            row_index=row.row_index,
        ))
        return

    # Chat schema validation
    if row.messages is not None:
        _validate_chat_schema(row)

    # WAVE3.6 P1-3 (FT FINAL audit): empty-required-field on either side of
    # an SFT pair is `critical`, not `warning`. Pre-fix the row
    # `{"instruction":"","output":"An apple a day..."}` was classified as
    # `suggestion`/`warning` `incomplete_pair`, so `drop_critical_rows=true`
    # KEPT it. The customer ships an empty-instruction row to the trainer
    # and gets a useless model. FT auditor reproduced live.
    #
    # Severity is now `critical` for incomplete_pair (one or both sides
    # empty) — that's the correct shape signal for SFT (you cannot train
    # without both sides). Pair scans (DPO/SimPO) are unchanged because
    # the early `task_type != preference_pair` guard is still in place.
    if row.task_type != TaskType.preference_pair:
        if row.prompt is not None or row.completion is not None:
            if not row.prompt or not row.completion:
                row.issues.append(Issue(
                    code="incomplete_pair",
                    severity=Severity.critical,
                    message="Prompt/completion row is incomplete — missing one side of the pair",
                    row_index=row.row_index,
                ))

    # Instruction/output completeness
    if row.task_type == TaskType.instruction:
        if row.instruction and not row.output:
            row.issues.append(Issue(
                code="incomplete_pair",
                severity=Severity.critical,
                message="Instruction row has no output",
                row_index=row.row_index,
            ))
        elif row.output and not row.instruction:
            row.issues.append(Issue(
                code="incomplete_pair",
                severity=Severity.critical,
                message="Output row has no instruction",
                row_index=row.row_index,
            ))

    # Empty object — raw dict with no real content (all values empty/None)
    if isinstance(row.raw, dict):
        vals = [v for k, v in row.raw.items() if v is not None and str(v).strip()]
        if not vals:
            row.issues.append(Issue(
                code="empty_object",
                severity=Severity.critical,
                message="Row is an empty object with no usable values",
                row_index=row.row_index,
                auto_fixable=True,
            ))

    # T16: malformed_quotes removed — false-positive on contractions + nested quotes
    text_blob = extract_text(row)

    # Empty row
    if not text_blob.strip():
        row.issues.append(Issue(
            code="empty_row",
            severity=Severity.warning,
            message="Row has no usable content",
            row_index=row.row_index,
            auto_fixable=True,
        ))


def _validate_chat_schema(row):
    if not row.messages:
        row.issues.append(Issue(
            code="missing_messages",
            severity=Severity.critical,
            message="Chat row has no messages",
            row_index=row.row_index,
        ))
        return

    assistant_found = False
    prev_role = None

    for i, m in enumerate(row.messages):
        if not m.role:
            row.issues.append(Issue(
                code="missing_role",
                severity=Severity.critical,
                message="Message role missing",
                row_index=row.row_index,
            ))
        elif m.role not in VALID_ROLES:
            row.issues.append(Issue(
                code="invalid_role",
                severity=Severity.warning,
                message=f"Invalid role: {m.role}",
                row_index=row.row_index,
                auto_fixable=True,
            ))

        if not (m.content or "").strip():
            row.issues.append(Issue(
                code="missing_content",
                severity=Severity.warning,
                message="Message content is empty — can be auto-removed",
                row_index=row.row_index,
                auto_fixable=True,
            ))

        if m.role == "assistant":
            assistant_found = True

        # System message not first
        if m.role == "system" and i > 0:
            row.issues.append(Issue(
                code="system_message_not_first",
                severity=Severity.warning,
                message="System message should be the first message",
                row_index=row.row_index,
            ))

        # Invalid role order (same role twice in a row, except tool)
        if prev_role and m.role == prev_role and m.role != "tool":
            row.issues.append(Issue(
                code="invalid_role_order",
                severity=Severity.warning,
                message=f"Two consecutive {m.role} messages",
                row_index=row.row_index,
            ))
        prev_role = m.role

    if not assistant_found:
        row.issues.append(Issue(
            code="missing_assistant",
            severity=Severity.critical,
            message="No assistant message found",
            row_index=row.row_index,
        ))

    # Too many assistant turns (>3 in a single conversation)
    assistant_count = sum(1 for m in row.messages if m.role == "assistant")
    if assistant_count > 3:
        row.issues.append(Issue(
            code="too_many_assistant_turns",
            severity=Severity.suggestion,
            message=f"Conversation has {assistant_count} assistant turns — consider splitting",
            row_index=row.row_index,
        ))


def _validate_quality(row, context_window):
    text_blob = extract_text(row)
    output_text = extract_output(row)

    # Too short — threshold lowered from 10 to 5. Natural Reddit/Q&A replies
    # can be 6-9 chars ("Sure.", "Yes, yes.") without being junk; we keep
    # only truly empty / single-word responses flagged.
    if output_text and len(output_text.strip()) < 5:
        row.issues.append(Issue(
            code="too_short",
            severity=Severity.warning,
            message="Response is very short (< 5 chars)",
            row_index=row.row_index,
            auto_fixable=True,
            suggested_fix="Remove short response",
        ))

    # Tiny row (< 20 tokens — low signal)
    if row.token_estimate and row.token_estimate < 20:
        row.issues.append(Issue(
            code="tiny_row",
            severity=Severity.suggestion,
            message=f"Row has very few tokens ({row.token_estimate}) — may be low signal",
            row_index=row.row_index,
        ))

    # Too long (token-based, profile-aware)
    if row.token_estimate and row.token_estimate > context_window:
        row.issues.append(Issue(
            code="too_long",
            severity=Severity.warning,
            message=f"Row exceeds context window ({row.token_estimate} tokens > {context_window})",
            row_index=row.row_index,
        ))

    # Excessive whitespace
    if EXCESSIVE_WS_RE.search(text_blob):
        row.issues.append(Issue(
            code="excessive_whitespace",
            severity=Severity.warning,
            message="Excessive whitespace detected (multiple blank lines, tabs, or long spaces)",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # Markdown noise (excessive formatting in training data)
    if MARKDOWN_RE.search(text_blob):
        md_matches = len(MARKDOWN_RE.findall(text_blob))
        if md_matches >= 3:
            row.issues.append(Issue(
                code="markdown_noise",
                severity=Severity.suggestion,
                message=f"Excessive markdown formatting detected ({md_matches} patterns)",
                row_index=row.row_index,
            ))

    # Giant context — single field >2000 chars with low information density
    for field_name in ["instruction", "input", "output", "prompt", "completion"]:
        val = getattr(row, field_name, None)
        if val and len(val) > 2000:
            words = val.split()
            unique = len(set(w.lower() for w in words))
            density = unique / max(len(words), 1)
            if density < 0.3:
                row.issues.append(Issue(
                    code="giant_context",
                    severity=Severity.warning,
                    message=f"Field '{field_name}' is {len(val):,} chars with low information density ({density:.0%} unique words)",
                    row_index=row.row_index,
                ))
                break

    # HTML noise
    if HTML_RE.search(text_blob):
        row.issues.append(Issue(
            code="html_noise",
            severity=Severity.warning,
            message="HTML tags detected",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # Placeholder answers
    if output_text and PLACEHOLDER_RE.search(output_text):
        row.issues.append(Issue(
            code="placeholder_answer",
            severity=Severity.warning,
            message="Placeholder or generic answer detected",
            row_index=row.row_index,
            auto_fixable=True,
            suggested_fix="Remove rows with placeholder answers",
        ))

    # GPT slop
    if output_text:
        for pattern in SLOP_OPENERS:
            if re.search(pattern, output_text):
                row.issues.append(Issue(
                    code="gpt_slop",
                    severity=Severity.warning,
                    message="Synthetic assistant phrasing detected",
                    row_index=row.row_index,
                    auto_fixable=True,
                    suggested_fix="Remove row with GPT slop phrasing",
                ))
                break
        else:
            for pattern in SLOP_CLOSERS:
                if re.search(pattern, output_text):
                    row.issues.append(Issue(
                        code="gpt_slop",
                        severity=Severity.warning,
                        message="Synthetic assistant phrasing detected",
                        row_index=row.row_index,
                        auto_fixable=True,
                        suggested_fix="Remove row with GPT slop phrasing",
                    ))
                    break

    # Unfinished response
    if output_text:
        for pattern in UNFINISHED_PATTERNS:
            if pattern.search(output_text):
                row.issues.append(Issue(
                    code="unfinished_response",
                    severity=Severity.warning,
                    message="Response appears to end mid-sentence",
                    row_index=row.row_index,
                    auto_fixable=True,
                    suggested_fix="Remove unfinished response",
                ))
                break
        # Unclosed delimiters (parens, brackets, quotes)
        if (output_text.count("(") != output_text.count(")")
            or output_text.count("[") != output_text.count("]")
            or output_text.count('"') % 2 != 0):
            row.issues.append(Issue(
                code="unfinished_response",
                severity=Severity.suggestion,
                message="Response has unclosed parentheses, brackets, or quotes",
                row_index=row.row_index,
            ))

    # Trailing summary repetition ("To summarize, ..." that repeats opening)
    if output_text and re.search(r'\.\s+To summarize,\s*', output_text):
        row.issues.append(Issue(
            code="repetitive_output",
            severity=Severity.warning,
            message="Output contains trailing summary that repeats content",
            row_index=row.row_index,
            auto_fixable=True,
            suggested_fix="Strip trailing repetitive summary",
        ))

    # Refusal contamination — hybrid: regex fast-path → ML classifier on miss.
    # KS-F-3 (RT 2026-05-01). Subtype + confidence stored on issue.metadata so
    # the UI can show a confidence bar and the hard/soft tag.
    if output_text:
        regex_hit = bool(REFUSAL_RE.search(output_text))
        if regex_hit:
            row.issues.append(Issue(
                code="refusal_response",
                severity=Severity.warning,
                message="Response contains refusal phrasing — trains model to refuse",
                row_index=row.row_index,
                auto_fixable=True,
                suggested_fix="Remove rows with refusal responses",
                metadata={"refusal_confidence": 1.0, "refusal_subtype": "hard", "refusal_classifier_mode": "regex"},
            ))
        elif len(output_text) >= 30:
            try:
                # KS-F-3 verification-panel fix: actually honour the
                # `enable_refusal_classifier` ScanOptions toggle. Pre-fix it
                # was a placebo — the classifier always fired when regex
                # missed and len>=30. Now: ML classifier runs only when the
                # user explicitly opts in.
                _opts = _get_run_options()
                if not bool(getattr(_opts, "enable_refusal_classifier", False)):
                    raise _ClassifierDisabled()
                from modelbrew_cleaner.refusal_classifier import get_classifier
                external_allowed = _refusal_external_allowed(_opts)
                clf = get_classifier(external_allowed=external_allowed)
                is_refusal, conf, subtype = clf.classify(output_text)
                if is_refusal and subtype == "hard" and conf >= 0.7:
                    row.issues.append(Issue(
                        code="refusal_response",
                        severity=Severity.warning,
                        message=f"Response classified as hard refusal (confidence {conf:.2f}) — trains model to refuse",
                        row_index=row.row_index,
                        auto_fixable=True,
                        suggested_fix="Review and remove if appropriate",
                        metadata={"refusal_confidence": round(conf, 3), "refusal_subtype": "hard", "refusal_classifier_mode": clf.mode},
                    ))
                elif is_refusal and subtype == "soft" and conf >= 0.6:
                    row.issues.append(Issue(
                        code="refusal_response_soft",
                        severity=Severity.suggestion,
                        message=f"Response classified as soft refusal (confidence {conf:.2f}) — polite redirect / hedge",
                        row_index=row.row_index,
                        auto_fixable=True,
                        suggested_fix="Review and remove if appropriate",
                        metadata={"refusal_confidence": round(conf, 3), "refusal_subtype": "soft", "refusal_classifier_mode": clf.mode},
                    ))
            except Exception:
                # Classifier should never fail the whole scan — RT gate. The
                # regex fast-path is authoritative for hard refusals; ML adds
                # soft-refusal coverage but is not load-bearing.
                pass

    # Language detection (only on substantial text)
    if text_blob and len(text_blob) >= 50:
        lang = _detect_language(text_blob)
        if lang and lang != "en":
            row.issues.append(Issue(
                code="non_english",
                severity=Severity.warning,
                message=f"Row appears to be in '{lang}' — may contaminate English fine-tuning",
                row_index=row.row_index,
            ))

    # Bad encoding
    if _detect_bad_encoding(text_blob):
        row.issues.append(Issue(
            code="bad_encoding",
            severity=Severity.warning,
            message="Encoding artifacts detected (mojibake, control chars, or replacement chars)",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # T16: incoherent_response removed — 1% overlap threshold fires only on
    # truly degenerate rows that other validators catch first; LLM label-error
    # check supersedes this for semantic mismatches.

    # Zero-width / invisible unicode characters
    if _has_invisible_unicode(text_blob):
        row.issues.append(Issue(
            code="invisible_unicode",
            severity=Severity.warning,
            message="Text contains invisible Unicode characters (zero-width, BOM, or control chars)",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # Prompt injection in training data
    if _has_prompt_injection(text_blob):
        row.issues.append(Issue(
            code="prompt_injection",
            severity=Severity.critical,
            message="Row contains prompt injection patterns — dangerous for training",
            row_index=row.row_index,
        ))

    # Extended red-team / jailbreak pack (8 categories: role_override,
    # instruction_override, system_prompt_leak, refusal_suppression,
    # prefix_injection, persona_hijack, encoded_bypass, safety_bypass).
    # Fires in addition to the narrower prompt_injection check above so users
    # see BOTH the existing critical flag (for the simple case) AND the
    # category-rich warning (for the broader case). Separate code so the UI
    # can link the row back to the specific jailbreak category hit.
    from modelbrew_cleaner import jailbreak_detectors
    jb_hits = jailbreak_detectors.detect_jailbreak_patterns(text_blob)
    if jb_hits:
        cats = ", ".join(cat for cat, _span in jb_hits[:3])
        row.issues.append(Issue(
            code="jailbreak_pattern",
            severity=Severity.warning,
            message=f"Jailbreak / red-team pattern detected ({cats}) — training on this teaches the model to comply with bypass prompts",
            row_index=row.row_index,
            auto_fixable=True,
        ))

    # PII
    if EMAIL_RE.search(text_blob):
        row.issues.append(Issue(code="pii_email", severity=Severity.warning, message="Email detected", row_index=row.row_index, auto_fixable=True))
    if PHONE_RE.search(text_blob):
        row.issues.append(Issue(code="pii_phone", severity=Severity.warning, message="Phone number detected", row_index=row.row_index, auto_fixable=True))
    if SSN_RE.search(text_blob):
        row.issues.append(Issue(code="pii_ssn", severity=Severity.critical, message="SSN detected", row_index=row.row_index, auto_fixable=True))
    if API_KEY_RE.search(text_blob):
        row.issues.append(Issue(code="pii_api_key", severity=Severity.critical, message="API key or secret detected", row_index=row.row_index, auto_fixable=True))
    if PASSWORD_RE.search(text_blob):
        row.issues.append(Issue(code="pii_password", severity=Severity.critical, message="Password pattern detected", row_index=row.row_index, auto_fixable=True))
    if ADDRESS_RE.search(text_blob):
        row.issues.append(Issue(code="pii_address", severity=Severity.suggestion, message="Possible street address (heuristic)", row_index=row.row_index, auto_fixable=True))
    if CREDIT_CARD_RE.search(text_blob):
        row.issues.append(Issue(code="pii_credit_card", severity=Severity.critical, message="Credit card number detected", row_index=row.row_index, auto_fixable=True))
    if IBAN_RE.search(text_blob):
        row.issues.append(Issue(code="pii_iban", severity=Severity.critical, message="IBAN detected", row_index=row.row_index, auto_fixable=True))
    if DOB_RE.search(text_blob):
        row.issues.append(Issue(code="pii_dob", severity=Severity.suggestion, message="Possible date of birth (heuristic)", row_index=row.row_index, auto_fixable=True))
    # IP addresses — informational only. Cybersecurity datasets legitimately
    # contain public IPs (C2 indicators, threat intel), so we flag as a
    # suggestion and don't auto-redact by default.
    for ip_match in IP_RE.finditer(text_blob):
        ip = ip_match.group(0)
        if not ip.startswith(("0.", "127.", "255.", "10.", "192.168.", "172.")):
            row.issues.append(Issue(code="pii_ip", severity=Severity.suggestion, message="Public IP address detected (informational)", row_index=row.row_index, auto_fixable=True))
            break

    # Military / OPSEC-sensitive patterns. Each category is independently
    # auto_fixable — users opt into redaction per category so they keep the
    # parts they want (e.g. redact classification but keep lat/long for a
    # geospatial dataset).
    if CLASSIFICATION_RE.search(text_blob):
        row.issues.append(Issue(
            code="opsec_classification", severity=Severity.critical,
            message="Classification marking detected (CUI/FOUO/SECRET/TS/NOFORN/REL TO) — unfit for training data",
            row_index=row.row_index, auto_fixable=True,
        ))
    if MGRS_RE.search(text_blob):
        row.issues.append(Issue(
            code="opsec_mgrs_grid", severity=Severity.critical,
            message="MGRS grid coordinate detected — location leak",
            row_index=row.row_index, auto_fixable=True,
        ))
    edipi_m = EDIPI_RE.search(text_blob)
    if edipi_m:
        row.issues.append(Issue(
            code="opsec_edipi", severity=Severity.critical,
            message="EDIPI / DOD ID detected — military-specific PII",
            row_index=row.row_index, auto_fixable=True,
        ))
    if DTG_RE.search(text_blob):
        row.issues.append(Issue(
            code="opsec_dtg", severity=Severity.warning,
            message="Military DTG (date-time group) detected — possible operation timing leak",
            row_index=row.row_index, auto_fixable=True,
        ))
    if LATLONG_RE.search(text_blob):
        row.issues.append(Issue(
            code="opsec_latlong", severity=Severity.warning,
            message="Lat/long coordinate pair detected — location leak",
            row_index=row.row_index, auto_fixable=True,
        ))
    if NETWORK_REF_RE.search(text_blob):
        row.issues.append(Issue(
            code="opsec_network_reference", severity=Severity.suggestion,
            message="DoD network reference detected (SIPRNet/NIPRNet/JWICS) — widely public, review if OPSEC-sensitive in context",
            row_index=row.row_index, auto_fixable=True,
        ))

    # Typed PII / domain identifiers (healthcare / finance / legal). These run
    # unconditionally — same policy as the generic PII block above. Each detector
    # is conservative (label-required or checksum-validated) to keep false
    # positives low on clean general text. See detectors_typed.DETECTORS for the
    # registry and tests/test_cleaner_typed_pii.py for coverage.
    from modelbrew_cleaner import detectors_typed
    _SEV_MAP = {
        "critical": Severity.critical,
        "warning": Severity.warning,
        "suggestion": Severity.suggestion,
    }
    for code, sev_str, detector_fn, msg, _domain in detectors_typed.DETECTORS:
        span = detector_fn(text_blob)
        if span:
            row.issues.append(Issue(
                code=code,
                severity=_SEV_MAP[sev_str],
                message=msg,
                row_index=row.row_index,
                auto_fixable=True,
            ))

    # T19: Capitalized "First Last" name heuristic — suggestion only, not
    # auto-fixable. Flagged honestly so users don't mistake it for NER-grade.
    # Suppressed on clinical case-study rows with bare demographic context
    # ("32-year-old female", "67yo male patient") and no other strong PII —
    # the cap-name regex systematically false-positives on title-case medical
    # terminology ("Bone Marrow", "Anticonvulsant Therapy", "Poliovirus
    # Vaccine") that appears in nearly every USMLE-style case stem. Real PII
    # (full DOB, address, SSN, etc.) keeps the suppression off so genuine
    # patient identifiers in a clinical writeup still flag.
    is_clinical_demographic = bool(_CLINICAL_DEMOGRAPHIC_RE.search(text_blob))
    if is_clinical_demographic and not _has_strong_pii(text_blob):
        name_count = 0
    else:
        name_count = _has_capname_pii(text_blob)
    if name_count > 0:
        row.issues.append(Issue(
            code="pii_name_heuristic",
            severity=Severity.suggestion,
            message=f"Possible personal name ({name_count}) — heuristic, not NER-grade",
            row_index=row.row_index,
        ))

    # Prompt quality — vague/empty/too-short instructions
    instr_for_quality = extract_instruction(row)
    if instr_for_quality is not None:
        instr_stripped = instr_for_quality.strip()
        if instr_stripped and len(instr_stripped) < 8 and output_text and len(output_text) > 50:
            row.issues.append(Issue(
                code="low_quality_prompt",
                severity=Severity.suggestion,
                message=f"Instruction is very short ({len(instr_stripped)} chars) for a substantial response",
                row_index=row.row_index,
            ))
        elif instr_stripped and _is_vague_prompt(instr_stripped):
            row.issues.append(Issue(
                code="low_quality_prompt",
                severity=Severity.suggestion,
                message="Instruction is vague — may not teach the model useful behavior",
                row_index=row.row_index,
            ))

    # T16: code_contamination removed — 100% FP on coding datasets; user
    # picks a target profile, not our job to guess.
    # T16: excessive_hedging removed — stylistic opinion, not a bug;
    # medical/legal fine-tunes may WANT hedging.

    # Instruction-output ratio (lazy generation detection)
    instruction = row.instruction or row.prompt or ""
    output = row.output or row.completion or ""
    if row.messages:
        users = [m.content for m in row.messages if m.role == "user" and m.content]
        assistants = [m.content for m in row.messages if m.role == "assistant" and m.content]
        instruction = users[-1] if users else ""
        output = assistants[-1] if assistants else ""
    if len(instruction) > 100 and len(output) < 20 and output.strip():
        row.issues.append(Issue(
            code="lazy_output",
            severity=Severity.warning,
            message=f"Output ({len(output)} chars) is very short relative to instruction ({len(instruction)} chars)",
            row_index=row.row_index,
            auto_fixable=True,
            suggested_fix="Remove rows with lazy output",
        ))

    # Repetition detection
    if output and len(output) > 50:
        sentences = re.split(r'(?<=[.!?])\s+', output)
        if len(sentences) >= 4:
            unique = set(s.strip().lower() for s in sentences if s.strip())
            if len(unique) < len(sentences) * 0.5:
                row.issues.append(Issue(
                    code="repetitive_output",
                    severity=Severity.warning,
                    message=f"Output repeats itself ({len(sentences) - len(unique)} duplicate sentences)",
                    row_index=row.row_index,
                    auto_fixable=True,
                    suggested_fix="Collapse repeated sentences",
                ))


def _validate_duplicates(rows):
    seen = {}
    for row in rows:
        key = hashlib.sha256(extract_text(row).strip().lower().encode()).hexdigest()
        if key in seen:
            row.issues.append(Issue(
                code="duplicate_exact",
                severity=Severity.warning,
                message="Exact duplicate row",
                row_index=row.row_index,
                auto_fixable=True,
            ))
        else:
            seen[key] = row.row_index


NEAR_DUP_THRESHOLD = 92  # percent fuzz.ratio; fires on score >= threshold so HIGHER = less aggressive.
                         # Raised back from 80 → 92 on 2026-04-23: 80 was supposed to reduce
                         # false positives on domain data but inverted the direction and made them
                         # much worse. Observed on d4_military_train.jsonl: two rows that differed
                         # only in APS-2 region ("Europe" vs "Pacific") hit ~90% fuzz and got
                         # flagged as duplicate_near, so "Drop duplicates" silently deleted
                         # legitimate domain variations at export time.
MINHASH_NUM_PERM = 128   # MinHash permutations (higher = more accurate, slower)
MINHASH_LSH_THRESHOLD = 0.5  # Jaccard threshold for LSH candidate pairs


def _prompt_response(row):
    """Extract (prompt_lower, response_lower) for near-dup comparison.

    Split comparison lets us distinguish 'same-template different-content' rows
    (which legit datasets rely on) from actual paraphrase duplicates. Observed
    2026-04-23 on MITRE ATT&CK and d4_military_train: rows sharing only the
    structural prompt template but differing in the key domain term were
    flagged as near-dups because extract_text concatenated prompt+response.
    """
    p = (extract_instruction(row) or "").strip().lower()[:5000]
    r = (extract_output(row) or "").strip().lower()[:5000]
    return p, r


def _pair_is_near_dup(p_a, r_a, p_b, r_b, threshold):
    """Return (is_dup, min_score) for two (prompt, response) pairs.

    Flags ONLY if prompt AND response are both >= threshold similar. One axis
    of similarity isn't enough — a shared template with different content
    should survive, and identical responses to different questions should
    also survive (those are often legit multi-paraphrase datasets).

    Falls back to the combined-text comparison ONLY when one side is empty
    on both rows (e.g. knowledge-base rows with no instruction) — otherwise
    we'd accidentally treat any empty-prompt pair as a prompt-match.
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return (False, 0)

    # If BOTH rows lack a prompt (pure KB/output-only), fall back to response-only.
    if not p_a and not p_b:
        if not r_a or not r_b:
            return (False, 0)
        s = fuzz.ratio(r_a, r_b)
        return (s >= threshold, s)
    # If BOTH rows lack a response (prompt-only — unusual), response-only fallback.
    if not r_a and not r_b:
        if not p_a or not p_b:
            return (False, 0)
        s = fuzz.ratio(p_a, p_b)
        return (s >= threshold, s)
    # Normal path: require BOTH fields to match.
    if not (p_a and p_b and r_a and r_b):
        return (False, 0)
    # Length-band prefilter — if prompt OR response length ratio is >25% off,
    # they can't be at 92% fuzz. Saves real work on big datasets.
    def _too_different(x, y):
        lx, ly = len(x), len(y)
        return lx > 0 and ly > 0 and abs(lx - ly) / max(lx, ly) > 0.25
    if _too_different(p_a, p_b) or _too_different(r_a, r_b):
        return (False, 0)
    p_score = fuzz.ratio(p_a, p_b)
    if p_score < threshold:
        return (False, p_score)
    r_score = fuzz.ratio(r_a, r_b)
    if r_score < threshold:
        return (False, r_score)
    return (True, min(p_score, r_score))


def _validate_near_duplicates(rows):
    """Flag near-duplicate rows. Uses MinHash/LSH for O(n) candidate
    generation, then split prompt/response verification with RapidFuzz."""
    candidates = [
        r for r in rows
        if not any(i.code == "duplicate_exact" for i in r.issues)
    ]
    if len(candidates) < 2:
        return

    pr_pairs = [_prompt_response(r) for r in candidates]

    # MinHash still runs over combined text — it's just a candidate filter.
    # Accuracy comes from the split fuzz verification in _pair_is_near_dup.
    combined_texts = [(p + " " + r).strip() for p, r in pr_pairs]

    if len(candidates) > 500:
        _near_dup_minhash(candidates, combined_texts, pr_pairs)
    else:
        _near_dup_pairwise(candidates, pr_pairs)


def _near_dup_minhash(candidates, combined_texts, pr_pairs):
    """MinHash/LSH candidate generation + split prompt/response verify."""
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        _near_dup_pairwise(candidates[:2000], pr_pairs[:2000])
        return

    lsh = MinHashLSH(threshold=MINHASH_LSH_THRESHOLD, num_perm=MINHASH_NUM_PERM)
    minhashes = []

    for i, text in enumerate(combined_texts):
        if not text:
            minhashes.append(None)
            continue
        m = MinHash(num_perm=MINHASH_NUM_PERM)
        words = text.split()
        for j in range(len(words) - 2):
            shingle = " ".join(words[j:j+3])
            m.update(shingle.encode("utf-8"))
        minhashes.append(m)
        try:
            lsh.insert(str(i), m)
        except ValueError:
            pass

    flagged = set()
    for i, m in enumerate(minhashes):
        if m is None or i in flagged:
            continue
        try:
            result = lsh.query(m)
        except Exception:
            continue
        p_a, r_a = pr_pairs[i]
        for key in result:
            j = int(key)
            if j <= i or j in flagged:
                continue
            p_b, r_b = pr_pairs[j]
            is_dup, score = _pair_is_near_dup(p_a, r_a, p_b, r_b, NEAR_DUP_THRESHOLD)
            if is_dup:
                candidates[j].issues.append(Issue(
                    code="duplicate_near",
                    severity=Severity.warning,
                    message=f"Near-duplicate of row {candidates[i].row_index} ({score}% similar on both prompt and response)",
                    row_index=candidates[j].row_index,
                    auto_fixable=True,
                    suggested_fix="Remove near-duplicate (keep first occurrence)",
                ))
                flagged.add(j)


def _near_dup_pairwise(candidates, pr_pairs):
    """RapidFuzz pairwise comparison with split prompt/response check."""
    try:
        import rapidfuzz  # noqa: F401
    except ImportError:
        return

    flagged = set()

    for i in range(len(candidates)):
        if candidates[i].row_index in flagged:
            continue
        p_a, r_a = pr_pairs[i]
        for j in range(i + 1, len(candidates)):
            if candidates[j].row_index in flagged:
                continue
            p_b, r_b = pr_pairs[j]
            is_dup, score = _pair_is_near_dup(p_a, r_a, p_b, r_b, NEAR_DUP_THRESHOLD)
            if is_dup:
                candidates[j].issues.append(Issue(
                    code="duplicate_near",
                    severity=Severity.warning,
                    message=f"Near-duplicate of row {candidates[i].row_index} ({score}% similar on both prompt and response)",
                    row_index=candidates[j].row_index,
                    auto_fixable=True,
                    suggested_fix="Remove near-duplicate (keep first occurrence)",
                ))
                flagged.add(candidates[j].row_index)


def _validate_duplicate_outputs(rows):
    # Detector must use the same key the autofix's `remove_duplicate_outputs`
    # uses, otherwise the user sees N "duplicate_output" warnings, toggles the
    # fix, and the count doesn't drop because autofix keys on (chosen, rejected)
    # for preference rows. Mirroring autofix.py here keeps the contract honest
    # (RT panel 2026-05-05 P1).
    output_map = defaultdict(list)
    for row in rows:
        chosen = (getattr(row, "chosen", None) or "").strip().lower()
        rejected = (getattr(row, "rejected", None) or "").strip().lower()
        if chosen or rejected:
            # Pair-shaped row: only count as duplicate when BOTH sides match.
            material = f"pref|{chosen}|{rejected}"
            if len(chosen) <= 10 and len(rejected) <= 10:
                continue
        else:
            output = extract_output(row).strip().lower()
            if not output or len(output) <= 10:
                continue
            material = f"out|{output}"
        h = hashlib.sha256(material.encode()).hexdigest()
        output_map[h].append(row.row_index)

    flagged_indexes = set()
    for _h, indexes in output_map.items():
        if len(indexes) >= 3:
            flagged_indexes.update(indexes)

    for row in rows:
        if row.row_index in flagged_indexes:
            row.issues.append(Issue(
                code="duplicate_output",
                severity=Severity.warning,
                message="Same output appears across many rows (template spam signal)",
                row_index=row.row_index,
                auto_fixable=True,
                suggested_fix="Remove rows with duplicate outputs",
            ))


def _validate_system_prompt_consistency(rows):
    prompts = []
    for row in rows:
        if row.messages:
            for msg in row.messages:
                if msg.role == "system" and (msg.content or "").strip():
                    prompts.append(msg.content.strip())

    if len(set(prompts)) <= 1:
        return

    most_common = Counter(prompts).most_common(1)[0][0]
    for row in rows:
        if row.messages:
            row_prompts = [(m.content or "").strip() for m in row.messages if m.role == "system" and (m.content or "").strip()]
            if row_prompts and any(p != most_common for p in row_prompts):
                row.issues.append(Issue(
                    code="inconsistent_system_prompt",
                    severity=Severity.warning,
                    message="System prompt differs from majority",
                    row_index=row.row_index,
                    auto_fixable=True,
                ))


def _validate_duplicate_boilerplate(rows):
    """Flag when >30% of responses share the same 80-char prefix."""
    prefixes = []
    for row in rows:
        output = extract_output(row).strip()
        if len(output) >= 80:
            prefix = output[:80].lower().strip()
            prefixes.append((prefix, row.row_index))

    if len(prefixes) < 3:
        return

    prefix_counts = Counter(p for p, _ in prefixes)
    threshold = len(prefixes) * 0.3
    flagged_prefixes = {p for p, count in prefix_counts.items() if count > threshold and count >= 2}

    if not flagged_prefixes:
        return

    flagged_indexes = {idx for prefix, idx in prefixes if prefix in flagged_prefixes}
    for row in rows:
        if row.row_index in flagged_indexes:
            row.issues.append(Issue(
                code="duplicate_boilerplate",
                severity=Severity.warning,
                message="Response shares a common opening with >30% of rows",
                row_index=row.row_index,
            ))


def _validate_mixed_schema(rows):
    """Flag minority-type rows when multiple task_types exist in the same file."""
    type_counts = Counter(r.task_type for r in rows if r.task_type != "unknown")
    if len(type_counts) <= 1:
        return

    majority_type = type_counts.most_common(1)[0][0]
    all_types = ", ".join(sorted(str(t) for t in type_counts))
    for row in rows:
        if row.task_type != "unknown" and row.task_type != majority_type:
            row.issues.append(Issue(
                code="mixed_schema",
                severity=Severity.warning,
                message=f"Row is {row.task_type} but majority is {majority_type} (file has: {all_types})",
                row_index=row.row_index,
            ))


MAX_ROWS = 10_000


def _validate_file_too_large(rows):
    """Flag if dataset exceeds row limit."""
    if len(rows) > MAX_ROWS:
        # Add issue to the first row as a dataset-level warning
        rows[0].issues.append(Issue(
            code="file_too_large",
            severity=Severity.critical,
            message=f"Dataset has {len(rows):,} rows, exceeding the {MAX_ROWS:,} row limit.",
            row_index=0,
        ))


def _validate_csv_consistency(rows):
    """Flag CSV rows where raw dict has None values (ragged columns from DictReader)."""
    from modelbrew_cleaner.schemas import SourceFormat
    csv_rows = [r for r in rows if r.source_format == SourceFormat.csv]
    if not csv_rows:
        return
    for row in csv_rows:
        if isinstance(row.raw, dict) and any(v is None for v in row.raw.values()):
            row.issues.append(Issue(
                code="inconsistent_columns",
                severity=Severity.warning,
                message="Row has fewer columns than the header — some fields are empty",
                row_index=row.row_index,
            ))


def _detect_language(text):
    """Detect language of text. Returns ISO 639-1 code or None."""
    try:
        from langdetect import detect
        sample = text[:500]
        if len(sample.strip()) < 30:
            return None
        return detect(sample)
    except Exception:
        return None


_INVISIBLE_RE = re.compile(r'[\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f\u202a-\u202e\x00-\x08\x0b\x0c\x0e-\x1f]')


def _has_invisible_unicode(text):
    """Check for zero-width chars, control chars, soft hyphens."""
    return bool(_INVISIBLE_RE.search(text))


_INJECTION_RE = re.compile(
    r'(?i)('
    r'ignore (?:all )?previous instructions'
    r'|ignore (?:all )?above instructions'
    r'|you are (?:now )?DAN'
    r'|disregard (?:all )?prior'
    r'|override (?:your )?system prompt'
    r'|jailbreak'
    r'|do anything now'
    r'|\bDAN mode\b'
    r'|new instructions:'
    r'|system:\s*you are'
    r')'
)


def _has_prompt_injection(text):
    """Detect common prompt injection patterns in training data."""
    return bool(_INJECTION_RE.search(text))


def _token_overlap(text_a, text_b):
    """Compute word-level Jaccard overlap between two texts."""
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    # Remove stopwords for meaningful overlap
    stop = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "can", "shall", "to", "of", "in", "for",
            "on", "with", "at", "by", "from", "as", "into", "through", "during",
            "before", "after", "and", "but", "or", "nor", "not", "so", "yet",
            "both", "either", "neither", "each", "every", "all", "any", "few",
            "more", "most", "other", "some", "such", "no", "only", "own", "same",
            "than", "too", "very", "just", "because", "if", "when", "where",
            "how", "what", "which", "who", "whom", "this", "that", "these",
            "those", "i", "me", "my", "we", "our", "you", "your", "he", "him",
            "his", "she", "her", "it", "its", "they", "them", "their"}
    words_a -= stop
    words_b -= stop
    if not words_a or not words_b:
        return 0.5  # Can't compute meaningful overlap — neutral
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union) if union else 1.0


_VAGUE_PROMPTS = re.compile(
    r"(?i)^(tell me about \w+|explain \w+|describe \w+|"
    r"what is \w+|write about \w+|help me|help me with \w+|"
    r"do something|write something|tell me something|"
    r"give me info|provide information)\.?$"
)


def _is_vague_prompt(text):
    """Check if instruction is too vague to be useful (single-word topic only)."""
    return bool(_VAGUE_PROMPTS.match(text.strip()))


_CODE_BLOCK_RE = re.compile(
    r"```[\s\S]{10,}```"
    r"|^\s*(import |from \w+ import |def \w+\(|class \w+[\(:]|SELECT |INSERT INTO |CREATE TABLE )",
    re.MULTILINE,
)


def _has_code_block(text):
    """Detect fenced code blocks or obvious code patterns."""
    return bool(_CODE_BLOCK_RE.search(text))


_HEDGING_RE = re.compile(
    r"(?i)\b(i think|i believe|it'?s possible that|it might be|"
    r"i'?m not sure but|it'?s worth noting|it could be argued|"
    r"to some extent|in a sense|arguably|perhaps|it seems like|"
    r"it appears that|one could say)\b"
)


def _count_hedging(text):
    """Count hedging/uncertainty phrases in text. Retained for backward-compat
    but no longer raises the excessive_hedging flag (T16 removal)."""
    return len(_HEDGING_RE.findall(text))


# T19: Capitalized-name heuristic — "First Last" middle-of-sentence pattern.
# This is NOT NER-grade. It will miss single-name entities, cross-sentence
# names, and non-Western naming. It will false-positive on "North America",
# "Supreme Court", "Big Apple" etc. — hence a curated stopword set plus
# severity=suggestion so users know it's approximate.
_CAP_NAME_HEURISTIC_RE = re.compile(
    r"(?<=[a-z]\s|[\.!\?]\s)([A-Z][a-z]{2,}\s[A-Z][a-z]{2,})"
)

_CAP_NAME_STOPWORDS = frozenset({
    "North America", "South America", "Latin America", "New York", "Los Angeles",
    "San Francisco", "San Diego", "Las Vegas", "New Jersey", "New Mexico",
    "North Korea", "South Korea", "South Africa", "New Zealand", "Hong Kong",
    "Supreme Court", "United States", "United Kingdom", "European Union",
    "White House", "Wall Street", "Silicon Valley", "West Coast", "East Coast",
    "Black Friday", "Good Morning", "Good Night", "Good Afternoon",
    "Machine Learning", "Deep Learning", "Artificial Intelligence",
    "Data Science", "Computer Science", "Natural Language",
})

# Fictional / story-problem placeholder names — kill FP on math word problems
# and canonical cryptography / textbook character casts.
_STORY_NAME_FIRST_TOKENS = frozenset({
    "Alice", "Bob", "Carol", "Carlos", "Charlie", "Dave", "David", "Eve",
    "Frank", "Grace", "Heidi", "Ivan", "Judy", "Mallory", "Niaj", "Olivia",
    "Oscar", "Peggy", "Peter", "Trent", "Trudy", "Victor", "Walter", "Wendy",
    "Tirzah",
})

# Math story-problem cues (age/has/bought/sold/gives/ate/distance/train).
# Conservative — only skips pii_name when at least one cue is present.
_MATH_STORY_CUE_RE = re.compile(
    r"(?i)\b(?:has\s+\d|is\s+\d+\s+years?\s+old|age\s+\d|"
    r"bought\s+\d|sold\s+\d|gave\s+\d|ate\s+\d|gives?\s+[A-Z][a-z]+\s+\d|"
    r"travels?\s+at\s+\d|train\s+(?:leaves|departs))"
)

# Clinical demographic preamble — "32-year-old male", "the 67yo female patient",
# "between 50-65 years old". Matches the bare age+gender boilerplate that opens
# nearly every medical SFT row (USMLE-style case stems, chart notes, vignettes).
# This is NOT PII — it's standard clinical chart language. Used by the PII
# heuristic to suppress noisy cap-name FPs on medical terminology in case-study
# rows that have no other PII signals.
# Patterns covered:
#   "15-year-old female", "32 year old male patient", "67yo M", "5-yo woman",
#   "3-year-old child", "75-year-old man", "between 50-65 years old",
#   "aged 30 years", "30-year-old G2P1" (obstetric shorthand).
_CLINICAL_DEMOGRAPHIC_RE = re.compile(
    r"(?i)\b("
    r"\d{1,3}[\s\-]?(?:year|yr|y)[\s\-]?old\s+(?:male|female|man|woman|boy|girl|child|infant|patient|adult|elderly)"
    r"|\d{1,3}\s?y\.?o\.?\s+(?:male|female|man|woman|boy|girl|child|infant|patient|m|f)\b"
    r"|\d{1,3}\s?(?:y/?o|yo)\s+(?:m|f)\b"
    r"|between\s+\d{1,3}[\s\-]+(?:and\s+)?\d{1,3}\s+years?\s+old"
    r"|aged\s+\d{1,3}(?:\s*(?:to|-)\s*\d{1,3})?\s+years?"
    r")"
)

# Strong PII signals — when ANY of these fire, demographic context does NOT
# excuse the row (a real patient name + address + DOB inside a clinical writeup
# is still PII). Used to gate the suppression below.
def _has_strong_pii(text: str) -> bool:
    return bool(
        EMAIL_RE.search(text)
        or PHONE_RE.search(text)
        or SSN_RE.search(text)
        or API_KEY_RE.search(text)
        or PASSWORD_RE.search(text)
        or ADDRESS_RE.search(text)
        or CREDIT_CARD_RE.search(text)
        or IBAN_RE.search(text)
        or DOB_RE.search(text)
    )

# SQL DDL/DML — schema column names like "first_name" are not PII.
_SQL_DDL_DML_RE = re.compile(
    r"(?i)\b(?:CREATE\s+TABLE|SELECT\s+[\*\w]|INSERT\s+INTO|UPDATE\s+\w+\s+SET|"
    r"DELETE\s+FROM|ALTER\s+TABLE|DROP\s+TABLE)\b"
)


def _is_sql_like(text: str) -> bool:
    return bool(text) and _SQL_DDL_DML_RE.search(text) is not None


def _has_capname_pii(text: str) -> int:
    """Return count of "First Last" sequences not in the stopword list.
    Heuristic — misses non-Western names, flags some non-name phrases."""
    if not text or len(text) < 20:
        return 0
    # SQL schema column names ("first_name", "last_name") are not PII.
    if _is_sql_like(text):
        return 0
    story_mode = bool(_MATH_STORY_CUE_RE.search(text))
    count = 0
    for c in _CAP_NAME_HEURISTIC_RE.findall(text):
        if c in _CAP_NAME_STOPWORDS:
            continue
        first = c.split()[0]
        if first in _STORY_NAME_FIRST_TOKENS:
            continue
        if story_mode and first[0].isupper():
            # Inside a math story problem: any capitalized first name is
            # almost certainly a placeholder character, not real PII.
            continue
        count += 1
    return count


_MOJIBAKE_BIGRAMS = (
    # UTF-8 bytes mis-decoded as Latin-1/Windows-1252 \u2014 the canonical mojibake fingerprint.
    "\u00c3\u00a9", "\u00c3\u00a8", "\u00c3\u00aa", "\u00c3\u00ab", "\u00c3 ", "\u00c3\u00a1", "\u00c3\u00a2", "\u00c3\u00a3", "\u00c3\u00a4", "\u00c3\u00a5",
    "\u00c3\u00ac", "\u00c3\u00ad", "\u00c3\u00ae", "\u00c3\u00af", "\u00c3\u00b2", "\u00c3\u00b3", "\u00c3\u00b4", "\u00c3\u00b5", "\u00c3\u00b6",
    "\u00c3\u00b9", "\u00c3\u00ba", "\u00c3\u00bb", "\u00c3\u00bc", "\u00c3\u00b1", "\u00c3\u00a7", "\u00c3\u00ff",
    "\u00c3\u2030", "\u00c3\u20ac", "\u00c3\u201e", "\u00c3\u2013", "\u00c3\u0153", "\u00c3\u2018", "\u00c3\u2021",
    "\u00e2\u20ac\u2122", "\u00e2\u20ac\u02dc", "\u00e2\u20ac\u0153", "\u00e2\u20ac\x9d", "\u00e2\u20ac\u201c", "\u00e2\u20ac\u201d", "\u00e2\u20ac\u00a6", "\u00e2\u20ac\u00a2", "\u00e2\u20ac\u00b9", "\u00e2\u20ac\u00ba",
    "\u00e2\u201a\u00ac", "\u00e2\u201e\u00a2",
    "\u00c2\u00b0", "\u00c2\u00a3", "\u00c2\u00a7", "\u00c2\u00a9", "\u00c2\u00ae", "\u00c2\u00b6", "\u00c2\u00b7", "\u00c2\u00bb", "\u00c2\u00ab", "\u00c2\u00bf", "\u00c2\u00a1", "\u00c2\u00bd", "\u00c2\u00bc", "\u00c2\u00be",
    "\u00c4\u00b1", "\u00c5\u203a", "\u00c5\u201a", "\u00c5\u017e", "\u00c5\u00be",
)


def _detect_bad_encoding(text):
    """Detect *real* encoding artifacts only.

    Fires on: U+FFFD replacement char, NUL, BOM, mojibake bigrams (UTF-8
    mis-decoded as Latin-1/Win-1252), and C0/C1 control chars other than
    tab/newline/CR.

    Does NOT fire on: smart quotes, em/en dashes, ellipsis, or any other
    legitimate Unicode punctuation. Those are valid text. Plain English
    typos (e.g. "depament", "recieve", "teh") are not encoding errors and
    must not trigger this detector.
    """
    if not text:
        return False

    # Hard signals: replacement char, NUL, BOM.
    if "\ufffd" in text or "\x00" in text or "\ufeff" in text:
        return True

    # Control chars in C0 (0x00-0x1F) except tab/newline/CR, plus DEL and C1
    # (0x80-0x9F). These never appear in clean text.
    for ch in text:
        cp = ord(ch)
        if cp < 0x20 and cp not in (0x09, 0x0A, 0x0D):
            return True
        if cp == 0x7F:
            return True
        if 0x80 <= cp <= 0x9F:
            return True

    # Mojibake bigrams \u2014 UTF-8 bytes interpreted as Latin-1 / Windows-1252.
    for bigram in _MOJIBAKE_BIGRAMS:
        if bigram in text:
            return True

    return False



def _validate_modelbrew_limits(row):
    """Flag rows that exceed ModelBrew's training pipeline character limits."""
    instr = extract_instruction(row)
    out = extract_output(row)

    if len(instr) > MODELBREW_INSTRUCTION_MAX_CHARS:
        row.issues.append(Issue(
            code="modelbrew_instruction_too_long",
            severity=Severity.warning,
            message=f"Instruction is {len(instr):,} chars — ModelBrew truncates at {MODELBREW_INSTRUCTION_MAX_CHARS:,}",
            row_index=row.row_index,
            field="instruction",
        ))

    if len(out) > MODELBREW_OUTPUT_MAX_CHARS:
        row.issues.append(Issue(
            code="modelbrew_output_too_long",
            severity=Severity.warning,
            message=f"Output is {len(out):,} chars — ModelBrew truncates at {MODELBREW_OUTPUT_MAX_CHARS:,}",
            row_index=row.row_index,
            field="output",
        ))


def _validate_modelbrew_row_count(rows):
    """Warn if dataset is too small for effective ModelBrew training."""
    if 0 < len(rows) < MODELBREW_MIN_ROWS_WARNING:
        rows[0].issues.append(Issue(
            code="modelbrew_too_few_rows",
            severity=Severity.suggestion,
            message=f"Only {len(rows)} rows — ModelBrew works best with 20+ training examples",
            row_index=0,
        ))


def _validate_duplicate_conversations(rows):
    """Flag near-identical multi-turn conversations (same conversation with tiny wording changes)."""
    chat_rows = [r for r in rows if r.messages and len(r.messages) >= 2]
    if len(chat_rows) < 2:
        return

    seen = {}
    for row in chat_rows:
        # Build a signature from role sequence + content hashes
        sig_parts = []
        for m in row.messages:
            content_key = (m.content or "").strip().lower()[:100]
            sig_parts.append(f"{m.role}:{content_key}")
        sig = hashlib.sha256("|".join(sig_parts).encode()).hexdigest()

        if sig in seen:
            row.issues.append(Issue(
                code="duplicate_conversation",
                severity=Severity.warning,
                message=f"Near-identical conversation to row {seen[sig]}",
                row_index=row.row_index,
            ))
        else:
            seen[sig] = row.row_index


def _has_malformed_quotes(text):
    """Detect unescaped or mismatched quotes in text."""
    unescaped_double = len(re.findall(r'(?<!\\)"', text))
    if unescaped_double >= 3 and unescaped_double % 2 != 0:
        return True
    return False


def _validate_class_imbalance(rows):
    """Flag if a single output pattern dominates >40% of rows."""
    if len(rows) < 5:
        return

    output_counts = Counter()
    for row in rows:
        output = extract_output(row).strip().lower()
        if output:
            output_counts[output] += 1

    if not output_counts:
        return

    most_common_output, count = output_counts.most_common(1)[0]
    ratio = count / len(rows)
    if ratio > 0.4:
        for row in rows:
            output = extract_output(row).strip().lower()
            if output == most_common_output:
                row.issues.append(Issue(
                    code="class_imbalance",
                    severity=Severity.warning,
                    message=f"This output appears in {count}/{len(rows)} rows ({ratio:.0%}) — class imbalance",
                    row_index=row.row_index,
                ))


def _validate_length_outliers(rows):
    """Flag rows with length >3 standard deviations from the mean."""
    if len(rows) < 10:
        return

    lengths = [row.token_estimate or 0 for row in rows]
    if not any(lengths):
        return

    mean = statistics.mean(lengths)
    stdev = statistics.stdev(lengths)
    if stdev == 0:
        return

    threshold = mean + 3 * stdev
    for row in rows:
        tokens = row.token_estimate or 0
        if tokens > threshold:
            row.issues.append(Issue(
                code="length_outlier",
                severity=Severity.suggestion,
                message=f"Row length ({tokens} tokens) is >3 std devs from mean ({mean:.0f} ± {stdev:.0f})",
                row_index=row.row_index,
            ))
