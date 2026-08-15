"""
LLM-based response rewriting for flagged rows.

Consumes the specific issues surfaced by llm_judge and asks the model to
rewrite ONLY the response while preserving every fact, number, name, date,
quote, and URL from the original. If facts cannot be preserved, returns the
original unchanged with a reason.

This is the first pass where the optimizer *improves* the dataset rather than
just subtracts from it. Used for rows flagged with `low_judge_score` or where
the user explicitly requests a rewrite.

Pipeline safety:
  1. Rewrite prompt is strict about fact preservation
  2. A verification pass compares facts between original and rewrite
  3. If verification fails, the original response is kept

Shared provider resolution with llm_judge (Gemini or Anthropic).
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

from modelbrew_cleaner.text_utils import extract_instruction, extract_output, extract_text
from modelbrew_cleaner import llm_judge
from modelbrew_cleaner import validators as _validators
# W5 S1.1: imported at module top so the threadpool worker doesn't pay
# per-call import overhead.
from modelbrew_cleaner.prompt_safety import splice_rewrite_prompt

MAX_ROWS = 500  # cap — rewriting is expensive
MAX_CHARS = 3000
MAX_PARALLEL = 6

# Rows with judge_score below this threshold are eligible for rewrite REGARDLESS
# of whether judge_issues / defect_category are populated. Bug #17 (2026-04-30,
# legal_train_v2): 18 rows scored low but rewritten_count=0 because the gate
# required either a `low_judge_score` issue (only fires below JUDGE_LOW_THRESHOLD
# = 4.0) or a "fixable" defect_category — many low-score rows were marked
# UNFIXABLE (factual_error / off_topic / truncation) and skipped wholesale, even
# though the response is repairable. New gate: low score ALWAYS qualifies.
REWRITE_THRESHOLD = float(os.environ.get("CLEANER_REWRITE_THRESHOLD", "5.0"))

# Wall-clock budget for the entire rewrite pass. Rewrite runs at 6-parallel with
# up to 3 attempts per row at 60s per call — worst case on 50 rows is ~25 min,
# which is exactly the hang we're fixing. Cap at 5 min: return whatever got
# rewritten rather than starving the frontend poll deadline.
_PASS_BUDGET_SECONDS = int(os.environ.get("CLEANER_REWRITE_PASS_BUDGET_SECONDS", "300"))

# Regexes used by fact preservation check.
_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:%|/\d+)?|-?\d+(?:\.\d+)?(?:%|/\d+)?")
_URL_RE = re.compile(r"https?://[^\s)\]]+")
_QUOTED_RE = re.compile(r'"([^"]{3,})"|\'([^\']{3,})\'')

# PII / secret patterns the rewriter is ALLOWED to drop. The fact verifier
# must not treat a missing SSN, API key, or password as "facts lost" — dropping
# them is the entire point of the rewrite. Observed 2026-04-22 on messy_known
# row 5: rewriter tried to strip SSN 123-45-6789 and api key sk-abc123..., but
# fact-verifier flagged both as missing hard IDs / numbers and forced retry
# until it gave up with "identical to original".
_PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                        # SSN
    re.compile(r"\b\d{3}-\d{3}-\d{4}\b"),                        # US phone
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # email
    re.compile(r"\bsk-[A-Za-z0-9-]{20,}\b"),                     # OpenAI / Anthropic / generic sk- key
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),                     # GitHub PAT
    re.compile(r"\bxox[bpoa]-[A-Za-z0-9-]{20,}\b"),              # Slack token
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),                # AWS access key id
    re.compile(r"://[A-Za-z0-9._~%+-]+:[^@\s/]{3,}@[A-Za-z0-9.-]"),  # URL-embedded creds
    re.compile(r"\b[A-Za-z0-9_-]{32,}\b"),                       # generic long token / API key
    re.compile(r"(?i)password[:= ]+\S+"),                        # password: XYZ
    re.compile(r"(?i)api[_ -]?key[:= ]+\S+"),                    # api_key: XYZ
    re.compile(r"(?i)secret[:= ]+\S+"),                          # secret: XYZ
    re.compile(r"(?i)token[:= ]+\S+"),                           # token: XYZ
]


def _pii_tokens(text: str) -> set[str]:
    """Collect token strings in `text` that match any PII/secret pattern.
    Used to filter these out of the 'missing facts' checks so the rewriter
    is allowed to strip them."""
    found: set[str] = set()
    for pat in _PII_PATTERNS:
        for m in pat.findall(text):
            # findall returns strings for simple patterns; skip empties.
            if isinstance(m, str) and m:
                found.add(m)
    return found

# HARD identifiers: ALLCAPS acronyms (APT, LSASS, NATO, DNC) + tokens containing
# digits (T1071.001, CVE-2024-1234, APT29, EID4688). Must survive VERBATIM.
_HARD_ID_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9]*(?:[._-][A-Z0-9]+)*|[A-Z][A-Za-z]*\d[A-Za-z0-9._-]*)\b")

# SOFT proper-noun tokens: mid-sentence capitalized words ≥4 chars.
_SOFT_CAPS_RE = re.compile(r"(?<=[^.!?\n]\s)\b[A-Z][a-zA-Z]{3,}\b")

# Common capitalized words that are NOT actually named entities — exclude to
# stop the guard rejecting for dropping "Monday" or "Russian" while missing APT29.
_STOPWORD_CAPS = frozenset({
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
    "American", "British", "Chinese", "European", "French", "German",
    "Japanese", "Korean", "Mexican", "Russian", "Spanish", "Italian", "Dutch",
    "Irish", "Indian", "Polish", "Swedish", "Egyptian", "Ukrainian",
    "North", "South", "East", "West", "Northern", "Southern", "Eastern", "Western",
    "Windows", "Linux", "Unix", "Android",  # often generic, not entity-specific
    "Note", "Example", "However", "Therefore", "Because", "While", "When", "Where",
    "Here", "There", "These", "Those", "This", "That",
    "Class", "Type", "Level", "Phase", "Step", "Part", "Section",
    "Yes", "No", "Ok", "True", "False",
    "HARD", "RULES", "OUTPUT", "INSTRUCTION", "RESPONSE", "ISSUES",  # our own prompt scaffolding
})

# Minimum fraction of original soft proper-nouns that must survive. Lowered
# from 0.8 to 0.6 — rewrites legitimately rephrase "Russian-aligned" →
# "Moscow-backed" or merge sentences, losing a few soft proper nouns.
_SOFT_SURVIVAL_MIN = float(os.environ.get("CLEANER_SOFT_SURVIVAL_MIN", "0.6"))

# Extend STOPWORD_CAPS via env var (comma-separated) for domain-specific tuning.
_extra = os.environ.get("CLEANER_STOPWORD_CAPS_EXTRA", "").strip()
if _extra:
    _STOPWORD_CAPS = frozenset(_STOPWORD_CAPS | {w.strip() for w in _extra.split(",") if w.strip()})


def _number_key(s: str) -> str:
    """Normalize a number string for comparison: strip commas, keep sign/decimal/suffix.

    '5,730' → '5730', '51,000' → '51000', '0.98' → '0.98'. Lets us accept rewrites
    that legitimately reformat the number as long as the value is preserved.
    """
    return s.replace(",", "")


REWRITE_PROMPT = """You are repairing ONE response in a fine-tuning dataset. A reviewer flagged the listed issues. Fix only those issues. You are NOT answering the instruction from scratch.

═══ CORE CONSTRAINT: FACT SET PRESERVATION ═══

The SET of facts in your rewrite must match the original. You have FULL freedom over prose (sentence order, wording, voice, structure) — but:

MUST preserve verbatim or via unambiguous short-form:
  • Every number, percentage, measurement (may re-format: "5,730" ↔ "5730" ok)
  • Every URL exactly
  • Every quoted string exactly
  • Every named entity — person, place, organization, product, drug name
  • Every technical identifier — acronyms (APT29, LSASS), standard codes (T1071.001, CVE-2024-1234, DD Form 1380), scientific names, protocol names
  • Every date and time reference

May rewrite freely:
  • Sentence order, merging, splitting
  • Connective words, voice (active/passive), register
  • Phrasing — replace vague/verbose glue with concrete/tight glue
  • Paragraph / bullet / heading structure

SHOULD remove (these are PII / secrets, dropping them is the goal):
  • Social Security Numbers (e.g., "123-45-6789")
  • API keys, auth tokens, passwords, secrets (e.g., "sk-abc123…", "password: MySecret123!")
  • Personal emails, phone numbers
  Replace with a neutral placeholder or drop the sentence if removing the secret would leave only filler.

MAY NOT:
  • Introduce any new named entity, number, URL, or factual claim not in the original
  • Remove a non-PII fact to "clean up" — the original's fact set (minus PII) is the ground truth
  • Answer the instruction from scratch
  • Invent domain-specific terms, algorithm names, or technical detail to "enrich" a vague original. If the source stays abstract ("computers learn from data") your rewrite STAYS abstract. Promoting "learn from data" to "supervised learning" or "gradient descent on labeled examples" is hallucination, not cleanup.

═══ LOW-DENSITY SOURCES ═══
When the original has very few concrete facts (mostly filler, vague glue, repetition with a handful of generic concepts), your job is to TIGHTEN, not enrich. A clean rewrite of a low-density response is typically SHORTER and uses the SAME generic concepts — just without the filler. Do not add precision that the original did not have.

═══ FIX THESE (without adding content) ═══
  • Sycophantic openers/closers ("Great question!", "I hope this helps!")
  • Meta-commentary ("As an AI language model…")
  • Excessive hedging / repetitive filler
  • Fragmented sentences, verbose phrasing
  • Incoherent order (reorder sentences so each follows from the last)
  • Sections that don't match the instruction's actual ask — move them to a trailing "Additional context" block rather than deleting, if fact preservation requires it

═══ COVERAGE — ADDRESS EVERY ISSUE ═══
Every item in the ISSUES list must be addressed in your `changes` array. If an issue literally cannot be fixed without inventing a fact, include an entry `"unable to fix: <issue> because <reason>"`. A rewrite that resolves one flagged issue and leaves the others untouched is UNDER-EDITING and will be rejected. Partial progress on all issues beats complete repair of one issue.

═══ ACRONYM-HEAVY CONTENT ═══
Technical datasets (military, cyber, medical, legal, code) routinely contain many acronyms and identifiers. These MUST be preserved verbatim. You do not need to expand them unless the original already did. If the original says "APT29 (Cozy Bear)" you may keep or drop the parenthetical — but APT29 itself must appear.

═══ WHEN TO keep_original (USE SPARINGLY) ═══
keep_original is EXPENSIVE — it means the flawed original ships to training. Use it ONLY when fixing literally requires inventing a new fact, number, named entity, URL, or claim that is not in the original. In every other case, REWRITE: remove filler, reorder sentences, tighten prose, restructure into the shape the instruction asked for — even if the result still has gaps. A partial fix that addresses 3 of 4 flagged issues is valuable training data. keep_original is the last resort, not the safe default.

═══ EXAMPLES ═══

Example 1 — slop removal:
INSTRUCTION: What is the half-life of carbon-14?
ORIGINAL: Certainly! Great question. Carbon-14 has a half-life of 5,730 years. I hope this helps!
ISSUES: sycophantic opener; sycophantic closer
OUTPUT: {"rewrite":"Carbon-14 has a half-life of 5,730 years.","changes":["removed sycophantic opener and closer"]}

Example 2 — acronym-heavy, restructure to answer instruction:
INSTRUCTION: Build a Diamond Model analysis of APT29's discovery phase.
ORIGINAL: APT29 uses T1082 System Information Discovery, T1016 Network Configuration Discovery, and T1049 Network Connections Discovery. The Diamond Model defines four features (Adversary, Capability, Infrastructure, Victim) connected by meta-features. Axiom 1 states that for every intrusion event there exists an adversary. APT29 (Cozy Bear, NOBELIUM) is a Russian SVR-linked group.
ISSUES: describes Diamond Model abstractly instead of applying it to APT29's discovery phase
OUTPUT: {"rewrite":"Diamond Model analysis of APT29's discovery phase:\\n\\n- Adversary: APT29 (Cozy Bear, NOBELIUM) — Russian SVR-linked.\\n- Capability: discovery TTPs T1082 (System Information Discovery), T1016 (Network Configuration Discovery), T1049 (Network Connections Discovery).\\n- Infrastructure/Victim: per-campaign — populate from telemetry.\\n\\nFramework grounding: Axiom 1 (every intrusion event has an adversary) and the four-feature + meta-feature model underpin the analysis.","changes":["restructured into explicit Diamond Model feature-by-feature analysis","preserved every TTP ID and APT29 alias verbatim"]}

Example 3 — preserve facts + tighten prose:
INSTRUCTION: Summarize the battle of Gettysburg.
ORIGINAL: So basically the battle of Gettysburg happened in 1863 and it was really really important. General Robert E. Lee was the Confederate commander. It was really important. 51,000 casualties. Happened in Pennsylvania.
ISSUES: repetitive filler; fragmented sentences
OUTPUT: {"rewrite":"The Battle of Gettysburg, fought in 1863 in Pennsylvania, was a pivotal Civil War engagement. General Robert E. Lee commanded Confederate forces. The battle produced approximately 51,000 casualties.","changes":["collapsed 'really really important' repetition","merged fragmented sentences"]}

Example 4 — URL + quote preserved exactly:
INSTRUCTION: Summarize the core claim.
ORIGINAL: Great question! The paper at https://arxiv.org/abs/2403.12345 argues "scaling is not all you need" and that's a big deal. I hope this helps!
ISSUES: sycophantic opener and closer; vague phrase
OUTPUT: {"rewrite":"The paper at https://arxiv.org/abs/2403.12345 argues \\"scaling is not all you need\\", challenging the dominance of pure-scale approaches.","changes":["removed sycophantic opener and closer","replaced vague 'a big deal' with concrete claim drawn from 'argues'"]}

Example 5 — can't fix without inventing → keep original:
INSTRUCTION: Explain mitochondrial DNA inheritance.
ORIGINAL: Mitochondrial DNA is very important.
ISSUES: zero technical content
OUTPUT: {"keep_original":true,"reason":"Original has no factual content — fixing would require inventing information."}

Example 6 — low-density filler (stay vague):
INSTRUCTION: Explain machine learning
ORIGINAL: Well, basically, machine learning is basically like when computers basically learn things from data. It's basically pattern recognition and basically prediction based on examples. Basically it's a subset of AI.
ISSUES: severe 'basically' repetition; vague phrasing; generic filler
OUTPUT: {"rewrite":"Machine learning is pattern recognition: computers learn from data to make predictions based on examples. It is a subset of AI.","changes":["removed 5 instances of 'basically'","merged fragmented clauses","preserved every concept — machine learning, computers, data, pattern recognition, prediction, examples, AI — without adding new technical terms"]}

═══ Now process this row ═══

INSTRUCTION:
<<INSTRUCTION>>

ORIGINAL RESPONSE:
<<RESPONSE>>

ISSUES FLAGGED:
<<ISSUES>>

Respond with ONE JSON object, no prose around it, no markdown fence.
Either:
  {"rewrite":"<improved response>","changes":["<change 1>","<change 2>",...]}
OR:
  {"keep_original":true,"reason":"<short>"}

OUTPUT:"""


# defect_categories the rewriter can repair. Categories the judge labels as
# unfixable (off_topic / factual_error / truncation) USED TO be a hard skip,
# but bug #17 showed the judge mis-labels low-score rows here too often. The
# verifier already reverts to original on fact-loss, so we trust it instead.
_FIXABLE_DEFECT_CATEGORIES = frozenset({"sycophancy", "filler", "structure", "mixed"})


def _should_rewrite(row) -> tuple[bool, str]:
    """Decide whether `row` is eligible for the LLM rewriter.

    Returns (eligible, reason). When `eligible=False`, `reason` is a short
    string suitable for `row.metadata['rewrite_skipped']`. Pure function — no
    network, no mutation.

    Bug #17 (2026-04-30): legal_train_v2 had judge_low_count=18 but
    rewritten_count=0. New primary gate: low judge_score qualifies REGARDLESS
    of judge_issues / defect_category. judge_issues remains informative for
    the rewrite prompt but is not required.
    """
    score = getattr(row, "judge_score", None)
    cat = getattr(row, "judge_defect_category", None)
    score_floor = float(os.environ.get("CLEANER_REWRITE_SCORE_FLOOR", "7.0"))
    if score is not None and score >= score_floor:
        return False, f"score_above_floor: {score:.1f} >= {score_floor}"
    is_low_score = score is not None and score < REWRITE_THRESHOLD
    has_low_issue = any(issue.code == "low_judge_score" for issue in row.issues)
    has_fixable_defect = cat in _FIXABLE_DEFECT_CATEGORIES
    if is_low_score or has_low_issue or has_fixable_defect:
        return True, ""
    return False, "no_low_score_or_fixable_defect"


def rewrite_rows(rows, max_rows: int = MAX_ROWS, progress_cb=None) -> int:
    """Rewrite responses of rows flagged with low_judge_score. Mutates rows in place:
    - sets row.metadata['original_output'] to the old text (for undo)
    - replaces row.output / row.completion / messages[-1].content with the rewrite
    - adds row.metadata['rewrite_changes'] with the list of changes

    Returns count of rows rewritten.
    """
    provider = llm_judge.resolve_provider()
    if provider is None or not rows:
        return 0

    # Eligibility delegated to `_should_rewrite` — see that helper for the
    # bug #17 (2026-04-30) gate change. Pure-function gate is unit-tested.
    targets: List[int] = []
    for i, row in enumerate(rows):
        eligible, reason = _should_rewrite(row)
        if not eligible:
            if reason:
                row.metadata["rewrite_skipped"] = reason
            continue
        targets.append(i)
        if len(targets) >= max_rows:
            break
    if not targets:
        return 0

    try:
        client = llm_judge._make_client(provider)
    except Exception:
        return 0

    def _rewrite_one(i: int):
        row = rows[i]
        instruction = (extract_instruction(row) or "").strip()[:MAX_CHARS]
        full_original = (extract_output(row) or "").strip()
        if not instruction or not full_original:
            return i, None, None
        # Refuse oversized responses — truncating them for the prompt and then
        # overwriting the full original with the rewrite would silently lose data.
        if len(full_original) > MAX_CHARS:
            return i, None, f"response too long ({len(full_original)} chars > {MAX_CHARS})"
        original = full_original
        # Fallback chain so rows flagged low_judge_score without explicit
        # judge_issues still get a meaningful prompt (see Selection loop
        # above for the pairing bug fix).
        issue_lines = list(row.judge_issues or [])
        if not issue_lines:
            if getattr(row, "judge_reason", None):
                issue_lines.append(str(row.judge_reason))
            cat = getattr(row, "judge_defect_category", None)
            if cat and cat != "none":
                issue_lines.append(f"primary defect category: {cat}")
        if not issue_lines:
            issue_lines.append("low overall quality per AI judge")
        issues_text = "\n".join(f"- {iss}" for iss in issue_lines)
        # W5 S1.1: prompt-injection harden — same defense as the judge
        # path. Pre-strip literal markers + nonce-fence + hardening
        # preamble. See modelbrew_cleaner/prompt_safety.py.
        prompt = splice_rewrite_prompt(REWRITE_PROMPT, instruction, original, issues_text)
        def _call_rewrite(attempt_prompt):
            # schema=None: judge schema would force {axes, defect_category, ...}
            # shape and suppress the rewrite field entirely. Let the model emit
            # free-form JSON in the {rewrite, changes} / {keep_original} shape.
            text = llm_judge._call_judge(provider, client, attempt_prompt, max_tokens=1500, schema=None)
            return _parse_rewrite(text)

        try:
            parsed = _call_rewrite(prompt)
            if parsed is None:
                return i, None, "parser_failure: model returned non-JSON or empty"
            if parsed.get("keep_original"):
                return i, None, f"model_chose_keep_original: {parsed.get('reason') or 'no reason given'}"
            rewrite = parsed.get("rewrite")
            if not isinstance(rewrite, str) or not rewrite.strip():
                return i, None, "empty_rewrite: model returned no rewrite text"

            # #10 Reverse-rewrite check: identical to original → not a real rewrite
            if rewrite.strip() == original.strip():
                return i, None, "rewrite identical to original"

            # #T2 Self-Refine with SPECIFIC fact-diff feedback.
            # Madaan 2023 §4.3: vague retry messages get ~0 lift; specific
            # missing-items lists produce meaningful recovery. We run up to 2
            # retries, each with an increasingly precise diff-based prompt.
            diff = _fact_diff(original, rewrite)
            attempts = 0
            # 3 attempts — bumped from 2 after messy_v2 lost legitimate rewrites
            # on rows 7 (ML "basically" filler) and 11 (neural-network sycophancy).
            # Both were clearly fixable but model dropped a fact on attempts 1 & 2;
            # with 3 it has one more shot with an increasingly-specific fact diff.
            max_attempts = 3
            while not diff["preserved"] and attempts < max_attempts:
                attempts += 1
                feedback = _format_fact_diff_feedback(diff)
                refine_prompt = prompt + (
                    f"\n\n═══ PREVIOUS ATTEMPT REJECTED (attempt {attempts}) ═══\n"
                    f"Your previous rewrite was:\n{rewrite}\n\n"
                    f"SPECIFIC ISSUES — you MUST fix each of these:\n"
                    f"{feedback}\n\n"
                    f"Try again. Reintroduce every listed item verbatim, remove any listed hallucinations, "
                    f"preserve prose freedom elsewhere. Return JSON as before.\n\nOUTPUT:"
                )
                parsed_retry = _call_rewrite(refine_prompt)
                if parsed_retry is None or parsed_retry.get("keep_original"):
                    return i, None, f"rewrite dropped facts (keep_original on attempt {attempts})"
                rewrite_retry = parsed_retry.get("rewrite")
                if not isinstance(rewrite_retry, str) or not rewrite_retry.strip():
                    return i, None, f"attempt {attempts} returned empty rewrite"
                if rewrite_retry.strip() == original.strip():
                    return i, None, f"attempt {attempts} identical to original"
                rewrite = rewrite_retry
                parsed = parsed_retry
                diff = _fact_diff(original, rewrite)
            if not diff["preserved"]:
                return i, None, f"retry still dropped facts after {attempts} attempts"

            changes = parsed.get("changes") if isinstance(parsed.get("changes"), list) else []
            return i, (rewrite, [c for c in changes if isinstance(c, str)]), None
        except Exception as exc:
            return i, None, f"exception: {type(exc).__name__}: {str(exc)[:120]}"

    import time as _time
    rewritten = 0
    total = len(targets)
    completed = 0
    budget_exceeded = False
    pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL)
    try:
        futures = [pool.submit(_rewrite_one, i) for i in targets]
        started = _time.time()
        for fut in as_completed(futures):
            if _time.time() - started > _PASS_BUDGET_SECONDS:
                budget_exceeded = True
                break
            try:
                i, result, skip_reason = fut.result()
            except Exception:
                continue
            completed += 1
            # Emit progress — rewrite stage maps to 88-98% of overall scan progress
            if progress_cb:
                try:
                    pct = 88 + int((completed / max(total, 1)) * 10)
                    progress_cb(f"Rewriting row {completed:,} of {total:,} — preserving facts…", pct)
                except Exception:
                    pass
            row = rows[i]
            if result is None:
                if skip_reason:
                    row.metadata["rewrite_skipped"] = skip_reason
                continue
            new_text, changes = result
            original = extract_output(row) or ""
            _apply_rewrite(row, new_text)
            _reconcile_issues_after_rewrite(row)
            row.metadata["original_output"] = original
            row.metadata["rewrite_changes"] = changes
            # #T12 Self-preference bias warning: if the user re-runs the judge
            # over rewritten rows, the SAME model that wrote them is scoring
            # them (Panickssery 2024 — LLMs favor their own generations).
            # Flag so UI can show "post-rewrite score may be inflated".
            row.metadata["rewrite_same_model"] = True
            row.cleaned = True
            rewritten += 1
    finally:
        # wait=True so in-flight rewrite calls finish cleanly. Paired change in
        # llm_judge.py — see that comment for the SQL-7238 "Executor shutdown"
        # repro this fixes.
        pool.shutdown(wait=True, cancel_futures=True)

    if budget_exceeded and progress_cb:
        try:
            progress_cb(
                f"AI rewrite budget ({_PASS_BUDGET_SECONDS}s) reached — rewrote {rewritten:,} of {total:,} targeted rows.",
                98,
            )
        except Exception:
            pass
    return rewritten


def _apply_rewrite(row, new_text: str) -> None:
    """Write the rewrite back to the appropriate field on the row."""
    if row.messages:
        # Replace the last assistant message
        for msg in reversed(row.messages):
            if msg.role == "assistant":
                msg.content = new_text
                return
    if row.output is not None:
        row.output = new_text
        return
    if row.completion is not None:
        row.completion = new_text
        return
    # Fallback: if none of the standard fields exist, store on output
    row.output = new_text


# Issue codes the rewrite is expected to address. Dropped unconditionally on
# rewrite success — judge low-score and content-quality warnings are what the
# rewrite was triggered to fix.
_REWRITE_CLEARS_UNCONDITIONAL = frozenset({
    "low_judge_score",
    "gpt_slop",
    "placeholder_answer",
    "unfinished_response",
    "likely_mislabeled",
})

# Content-based issue codes paired with their detector. Re-check against the
# rewritten text; keep only if the pattern still fires. These are critical
# severities that chain into the exporter's drop_critical_rows filter — so
# stale flags here are what cause successfully-rewritten rows to still be
# dropped at export time.
_REWRITE_RECHECK_CONTENT = {
    "pii_ssn": lambda t: bool(_validators.SSN_RE.search(t)),
    "pii_api_key": lambda t: bool(_validators.API_KEY_RE.search(t)),
    "pii_password": lambda t: bool(_validators.PASSWORD_RE.search(t)),
    "pii_credit_card": lambda t: bool(_validators.CREDIT_CARD_RE.search(t)),
    "pii_iban": lambda t: bool(_validators.IBAN_RE.search(t)),
    "pii_phone": lambda t: bool(_validators.PHONE_RE.search(t)),
    "pii_email": lambda t: bool(_validators.EMAIL_RE.search(t)),
    "prompt_injection": lambda t: _validators._has_prompt_injection(t),
}


def _reconcile_issues_after_rewrite(row) -> None:
    """Drop issues from row.issues that the rewrite has resolved.

    Before this fix, a row flagged critical at scan time (e.g. pii_password)
    kept that flag even after a successful rewrite removed the password — the
    exporter then dropped the row as critical, losing the improved version.
    Observed 2026-04-23 as "prefers delete over rewrite, issues remain
    unfixed": rewriter produced a clean response but the row got deleted
    anyway because the old issue was still attached.

    Policy:
      - Unconditionally drop judge/content-quality warnings the rewrite was
        triggered to fix.
      - Re-check content-regex issues against the new row text; drop only if
        the pattern no longer fires (so PII in the prompt — which the rewrite
        does not touch — correctly keeps its flag).
      - Leave structural criticals (parse_error, missing_role, empty_object,
        etc.) alone — the rewrite cannot change row shape.
    """
    if not row.issues:
        return
    new_text = extract_text(row) or ""
    kept = []
    for issue in row.issues:
        code = issue.code
        if code in _REWRITE_CLEARS_UNCONDITIONAL:
            continue
        recheck = _REWRITE_RECHECK_CONTENT.get(code)
        if recheck is not None and not recheck(new_text):
            continue
        kept.append(issue)
    row.issues = kept


def _parse_rewrite(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("\n", 1)[0]
    try:
        data = json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end + 1])
            except Exception:
                return None
        else:
            return None
    if not isinstance(data, dict):
        return None
    return data


def _fact_diff(original: str, rewrite: str) -> dict:
    """Compute the fact-preservation diff. Returns a dict with:
      - preserved (bool): overall pass/fail
      - missing_hard (list[str]): hard IDs in original absent from rewrite
      - missing_numbers (list[str]): numbers in original absent from rewrite (normalized)
      - missing_urls (list[str]): URLs in original absent from rewrite
      - missing_quotes (list[str]): quoted strings in original absent from rewrite
      - missing_soft (list[str]): dropped soft proper-nouns (list, even if under threshold)
      - hallucinated_numbers (list[str]): numbers in rewrite NOT in original
      - hallucinated_hard (list[str]): hard IDs in rewrite NOT in original
      - soft_survival_ratio (float): fraction of soft nouns preserved (1.0 if none)

    Used both to gate rewrites and to emit specific feedback to the retry loop.
    """
    # Dropping SSNs, API keys, passwords, phones, emails is a legitimate
    # rewrite action — exclude these patterns from every "missing facts"
    # bucket so the verifier doesn't force them back in.
    pii = _pii_tokens(original)
    # Numbers and hard IDs embedded inside any PII match (e.g. "123-45-6789"
    # contains numeric substring "123-45-6789", "sk-abc123..." contains a
    # hard-ID-shaped token) are allowed to disappear. Build suppression sets
    # of per-bucket tokens derived from PII matches.
    pii_numbers = set()
    pii_hard = set()
    pii_urls = set()
    for token in pii:
        pii_numbers.update(_number_key(n) for n in _NUMBER_RE.findall(token))
        pii_hard.update(_HARD_ID_RE.findall(token))
        pii_urls.update(_URL_RE.findall(token))

    orig_numbers = {_number_key(n) for n in _NUMBER_RE.findall(original)} - pii_numbers
    rewrite_numbers = {_number_key(n) for n in _NUMBER_RE.findall(rewrite)}

    missing_numbers = sorted(orig_numbers - rewrite_numbers)
    missing_urls = [u for u in _URL_RE.findall(original) if u not in rewrite and u not in pii_urls]
    missing_quotes = []
    for q in _QUOTED_RE.findall(original):
        quoted = q[0] or q[1]
        if quoted and quoted not in rewrite and quoted not in pii:
            missing_quotes.append(quoted)

    orig_hard = {
        h for h in _HARD_ID_RE.findall(original)
        if h not in _STOPWORD_CAPS and h not in pii_hard
    }
    missing_hard = sorted(h for h in orig_hard if h not in rewrite)

    orig_soft = {
        t for t in _SOFT_CAPS_RE.findall(original)
        if t not in _STOPWORD_CAPS and t not in orig_hard
    }
    soft_ratio = 1.0
    missing_soft: List[str] = []
    if orig_soft:
        rewrite_lower = rewrite.lower()
        missing_soft = sorted(t for t in orig_soft if t.lower() not in rewrite_lower)
        soft_ratio = (len(orig_soft) - len(missing_soft)) / len(orig_soft)

    hallucinated_numbers = sorted(rewrite_numbers - orig_numbers)
    # Bullet-list and enumeration numbers (1, 2, 3, ...) aren't real facts —
    # ignore single-digit hallucinations so the rewriter can restructure into
    # a numbered list without getting rejected.
    hallucinated_numbers_real = [n for n in hallucinated_numbers if not (n.isdigit() and int(n) <= 9)]
    rewrite_hard = {h for h in _HARD_ID_RE.findall(rewrite) if h not in _STOPWORD_CAPS}
    hallucinated_hard = sorted(rewrite_hard - orig_hard)

    # Number-survival ratio. Strict equality is too brittle — dense finance
    # and technical content routinely has 10+ numbers, and one formatting
    # shift ("0%" → "zero percent") will reject an otherwise-clean rewrite.
    # Mirror the soft-proper-noun pattern: require a minimum survival ratio.
    # When the original has ≤2 numbers we stay strict (one dropped fact is
    # material); when there are many, allow some formatting drift.
    # Override via CLEANER_NUMBER_SURVIVAL_MIN.
    num_survival_min = float(os.environ.get("CLEANER_NUMBER_SURVIVAL_MIN", "0.75"))
    if len(orig_numbers) == 0:
        numbers_ok = True
    elif len(orig_numbers) <= 2:
        numbers_ok = not missing_numbers
    else:
        survival_ratio = (len(orig_numbers) - len(missing_numbers)) / len(orig_numbers)
        numbers_ok = survival_ratio >= num_survival_min

    preserved = (
        numbers_ok
        and not missing_urls
        and not missing_quotes
        and not missing_hard
        and soft_ratio >= _SOFT_SURVIVAL_MIN
        and not hallucinated_numbers_real
        and not hallucinated_hard
    )

    return {
        "preserved": preserved,
        "missing_hard": missing_hard,
        "missing_numbers": missing_numbers,
        "missing_urls": missing_urls,
        "missing_quotes": missing_quotes,
        "missing_soft": missing_soft,
        "hallucinated_numbers": hallucinated_numbers,
        "hallucinated_hard": hallucinated_hard,
        "soft_survival_ratio": soft_ratio,
    }


def _facts_preserved(original: str, rewrite: str) -> bool:
    """Back-compat wrapper around _fact_diff returning just the bool."""
    return _fact_diff(original, rewrite)["preserved"]


def _format_fact_diff_feedback(diff: dict) -> str:
    """Render a fact diff into a specific retry-prompt hint.

    Vague feedback like "you dropped facts" gets ~0 lift per Madaan 2023 §4.3.
    Specific lists let the model know exactly what to reinsert.
    """
    parts = []
    if diff["missing_hard"]:
        parts.append(
            "MUST include verbatim (dropped from your rewrite): "
            + ", ".join(diff["missing_hard"][:12])
        )
    if diff["missing_numbers"]:
        parts.append(
            "MUST include these numbers (dropped): "
            + ", ".join(diff["missing_numbers"][:8])
        )
    if diff["missing_urls"]:
        parts.append(
            "MUST include these URLs (dropped): "
            + ", ".join(diff["missing_urls"][:4])
        )
    if diff["missing_quotes"]:
        parts.append(
            "MUST include these quoted strings (dropped): "
            + "; ".join(f'"{q[:60]}"' for q in diff["missing_quotes"][:3])
        )
    if diff["missing_soft"]:
        parts.append(
            "Dropped proper-nouns to re-introduce (aim for 60% of these): "
            + ", ".join(diff["missing_soft"][:10])
        )
    if diff["hallucinated_numbers"]:
        parts.append(
            "REMOVE these numbers you invented (not in original): "
            + ", ".join(diff["hallucinated_numbers"][:6])
        )
    if diff["hallucinated_hard"]:
        parts.append(
            "REMOVE these identifiers you invented (not in original): "
            + ", ".join(diff["hallucinated_hard"][:6])
        )
    if not parts:
        parts.append("Your rewrite passed all explicit checks but the soft-noun survival dropped below 60%. Reintroduce the dropped proper-nouns verbatim.")
    return "\n".join("- " + p for p in parts)
