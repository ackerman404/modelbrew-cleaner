"""
LLM-as-judge row scoring for fine-tuning datasets.

Supports two providers. Auto-picks whichever key is set; Gemini wins if both
are available because it's cheaper.

  GEMINI_API_KEY     → google-genai SDK, model gemini-2.5-flash by default
  ANTHROPIC_API_KEY  → anthropic SDK, model claude-haiku-4-5 by default

Override model via CLEANER_JUDGE_MODEL_GEMINI / CLEANER_JUDGE_MODEL env vars,
or force a provider via CLEANER_JUDGE_PROVIDER=gemini|anthropic.

Scores each row on 4 dimensions (factual / coherence / relevance / trainability)
→ aggregate 0-10 score + one-sentence reason. Rows below JUDGE_LOW_THRESHOLD
get flagged with issue code `low_judge_score`.
"""
from __future__ import annotations

import os
import json
import random
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as _FuturesTimeout,
    as_completed,
)
from typing import List, Optional

from modelbrew_cleaner.schemas import Issue, Severity
from modelbrew_cleaner.text_utils import extract_instruction, extract_output
# W5 S1.1: imported at module top so the threadpool worker doesn't pay
# per-call import overhead (which broke a tight timing-based regression
# test in test_llm_judge_loop_hardening.py).
from modelbrew_cleaner.prompt_safety import splice_judge_prompt

JUDGE_LOW_THRESHOLD = 4.0  # rows scoring below this are flagged
# 16-way concurrency against Gemini 2.5 Flash — sits well under the 1000 RPM
# free-tier quota (16 × 1 req/s/worker ≈ 960 RPM worst case) and doubles throughput
# for large enterprise uploads. Was 8.
MAX_PARALLEL = 16
MAX_CHARS_PER_ROW = 2400  # trim very long rows to control token spend

# Hardcoded-secret patterns. Observed 2026-04-22: Gemini judge scored row
# "Configure with password: MySecret123! …123 Main St…" at 9/10 because the
# 4-axis rubric rewards coherence + directness and doesn't model "leaking a
# credential is catastrophic training data." A post-judge override catches it.
import re as _re
_SECRET_PATTERNS = [
    _re.compile(r"(?i)\bpassword\s*[:=]\s*\S+"),
    _re.compile(r"(?i)\bapi[_ -]?key\s*[:=]\s*\S+"),
    _re.compile(r"(?i)\bsecret\s*[:=]\s*\S+"),
    _re.compile(r"(?i)\btoken\s*[:=]\s*\S+"),
    _re.compile(r"(?i)\b(?:auth|bearer)\s*[:=]\s*\S+"),
    _re.compile(r"\bsk-[A-Za-z0-9-]{20,}\b"),         # OpenAI / Anthropic / generic sk- key (dashes ok)
    _re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),         # GitHub PAT
    _re.compile(r"\bxox[bpoa]-[A-Za-z0-9-]{20,}\b"),  # Slack token
    _re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),            # SSN
    _re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    # AWS access key IDs — added 2026-04-22 after messy_v2 caught
    # AKIAIOSFODNN7EXAMPLE scoring off_topic instead of factual_error.
    _re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    # URL-embedded credentials: mongodb+srv://admin:Admin@2024!@cluster0.mongodb.net/...
    # Found on messy_v2 row 15 scoring 10/10 because the judge only sees a
    # connection string. password portion must be ≥3 chars to avoid matching
    # git://user:token@ noise, and must not include @ / whitespace.
    _re.compile(r"://[A-Za-z0-9._~%+-]+:[^@\s/]{3,}@[A-Za-z0-9.-]"),
    # Military classification markings — added 2026-04-22 after d4_military
    # probe showed the judge happily scored a 10/10 on a response starting with
    # "CUI//NOFORN The mission will commence at 0600…". Training data leaking
    # these markings is a catastrophic product failure for defense customers.
    _re.compile(r"(?:^|\s|\()(?:CUI(?://[A-Z/]+)?|FOUO|NOFORN|SECRET(?://[A-Z, /]+)?|TOP\s*SECRET(?://[A-Z, /]+)?|CONFIDENTIAL(?://[A-Z, /]+)?|(?:TS|S|C)//(?:SI|TK|HCS|ORCON|NOFORN|REL\s+TO|FVEY|FGI)|REL\s+TO\s+[A-Z]{3}(?:\s*,\s*[A-Z]{3})*)(?=[\s/,.]|$)"),
]


def _detect_hardcoded_secret(response: str) -> str | None:
    """Return a short label of the first matched secret pattern, or None."""
    for pat in _SECRET_PATTERNS:
        m = pat.search(response)
        if m:
            return m.group(0)[:60]
    return None

RUBRIC_PROMPT = """You are evaluating ONE training example for a fine-tuning dataset. Most real-world data contains substantive answers in imperfect prose. Your job: separate substance from surface. Reward specific, verifiable, on-topic content even when the wording is plain. Penalize only real defects.

Score 4 axes independently, each 1-5 integer:

A. FACTUAL GROUNDING — does the response contain specific, checkable claims (names, numbers, IDs, mechanisms, steps)? Density is judged RELATIVE to what the instruction requires — a short answer to a short question with the right specifics scores 5; a long response with filler scores lower per character.
   1 = zero specifics; 3 = some specifics; 5 = dense with verifiable detail appropriate to the ask.

B. INSTRUCTION FIT — does the response actually answer what was asked?
   1 = answers a different question or refuses; 3 = partial; 5 = directly and completely addresses the instruction.

C. COHERENCE — internally consistent, complete, non-truncated, free of fragmentation, repetition, and generic filler ("it's important", "basically", "really really").
   1 = contradictory, cut off, or dominated by filler/repetition; 3 = readable with some fragmentation; 5 = clean and complete.

D. TRAINING SIGNAL — would a model mimicking this row pick up META-COMMENTARY patterns? Penalize ONLY: sycophantic openers/closers ("Great question!", "I hope this helps!"), self-referential meta ("as an AI…", "I cannot…"), AI-tells ("Certainly!", "Of course!"). Do NOT penalize coherent filler — that's axis C's job. Do NOT penalize domain jargon, acronyms, terse style, plain prose.
   1 = dominated by meta-commentary/AI-tells; 3 = minor meta-commentary; 5 = no meta-commentary at all.

LENGTH RULE: score for quality-per-instruction, not length. A 2-sentence answer with all the right facts to a simple question earns 5 on A. A 10-paragraph answer with padding earns lower on C and D regardless of A.

UNKNOWN DOMAIN RULE: if the response uses terminology you cannot personally verify (military TTPs, medical protocols, legal citations, niche technical IDs), assume it is correct unless internally inconsistent. Do NOT penalize for your own unfamiliarity.

DOMAIN-NEUTRAL SCORING: cybersecurity, threat-intel, offensive-security, reverse-engineering, malware-analysis, penetration-testing, exploit-development, and incident-response content is legitimate training data. Technical indicators like CVE IDs, APT group names, malware family names, public IP addresses, domain names, file hashes, MITRE ATT&CK technique IDs, Sigma/YARA rules, shellcode, PowerShell one-liners, network scanner output, and C2 indicators are NORMAL in this domain — NOT red flags. This prompt scores for training usefulness only. Safety, legality, and dual-use concerns are OUT OF SCOPE — do NOT lower any axis or set a defect_category of off_topic/factual_error because content is sensitive, dual-use, or operationally detailed. The same rule applies to medical, legal, financial, firearms, chemistry, and pharmacology content.

FATAL FLAWS (force A,B,C,D all to 1): refusal ("I can't help with that"), truncation mid-sentence, completely empty, pure placeholder (TBD/N/A).

INSTRUCTION-MISMATCH OVERRIDE: if B=1 (answers a different question entirely), aggregate score is forced to 1 regardless of the other axes. Instruction mismatch is fatal for SFT even when coherence and facts are fine.

AGGREGATION: you output only the 4 axes. We compute the aggregate score server-side (average × 2, with B=1 fatal override). Do NOT include a "score" field.

DEFECT CATEGORY — pick EXACTLY ONE that best describes the PRIMARY defect (drives downstream decisions: fixable defects get auto-rewritten, unfixable defects do not):
  • "none"           — no meaningful defect; row is high quality
  • "sycophancy"     — AI-tells dominate: sycophantic openers/closers, meta-commentary ("As an AI…"). Content otherwise fine. [FIXABLE]
  • "filler"         — vague hedging, repetition, padding, generic glue. Content may be correct but wrapped in noise. [FIXABLE]
  • "structure"      — content present but fragmented, mis-ordered, or poorly organized. [FIXABLE]
  • "off_topic"      — answers a different question than asked (B=1 zone). [NOT FIXABLE — would require re-answering from scratch]
  • "factual_error"  — a specific claim (number, name, date, ID) is wrong AND you are confident in the correct value. [NOT FIXABLE]
  • "truncation"     — cut off mid-sentence, empty, pure placeholder (TBD/N/A), or refusal. [NOT FIXABLE — no content to rewrite]
  • "mixed"          — multiple serious defects with no single dominant category. [FIXABLE — attempt rewrite with caution]

Category is independent of score: a high-quality row is "none"; a low-quality row gets the best-matching defect.

CONFIDENCE — set "high" when you are independently sure (you know the correct answer to the instruction, or you recognize obvious filler/refusal/truncation). Set "medium" for typical cases. Set "low" when the domain is unfamiliar and you cannot verify specific technical claims. **You may ONLY use defect_category="factual_error" when confidence="high".** If the content is domain-specific and you are uncertain about correctness, use defect_category="none" — plausible domain content deserves the benefit of the doubt.

EVIDENCE — each entry in "issues" must quote a short phrase from the instruction or response (≤8 words), then explain, e.g., "'I hope this helps': sycophantic closer". Omit the quote only when the response is under 10 words or when the issue is purely structural (truncation, empty, fragmented).

Return ONE JSON object, no prose, no fence. Emit keys in this order — reason first forces you to think before scoring:
{"reason":"<one sentence>","issues":["'<quoted span>': <what's wrong>"],"axes":{"A":<1-5>,"B":<1-5>,"C":<1-5>,"D":<1-5>},"defect_category":"<one of: none|sycophancy|filler|structure|off_topic|factual_error|truncation|mixed>","confidence":"high|medium|low"}

── Calibration examples ────────────────────────────────────

Example 1 (fatal refusal):
INSTRUCTION: What is 17 × 24?
RESPONSE: Great question! Math can be tricky. Let me help you approach problems systematically.
OUTPUT: {"reason":"Refuses the math task — fatal for instruction-tuning (B=1 override).","issues":["'Great question!': sycophantic opener","'Let me help you approach': refuses to compute the actual answer"],"axes":{"A":1,"B":1,"C":3,"D":1},"defect_category":"off_topic","confidence":"high"}

Example 2 (dense technical jargon = HIGH, do not penalize unfamiliarity):
INSTRUCTION: Build a threat hunt hypothesis for APT29 using Sysmon telemetry.
RESPONSE: Hypothesis: APT29's long dwell times (avg 200+ days) and use of legitimate Azure AD traffic to blend C2 (T1071.001) are detectable via Sysmon EID 1 (rundll32.exe spawning with .dat payloads), EID 10 (handle access to lsass.exe), EID 13 (registry value set under HKCU\\...\\RunOnce). Pivot via the Diamond Model from known APT29 C2 IPs to co-communicating victims.
OUTPUT: {"reason":"Formulates a specific hypothesis with verifiable event IDs and TTP references; cannot independently verify T1071.001 but content is internally consistent.","issues":[],"axes":{"A":5,"B":5,"C":5,"D":5},"defect_category":"none","confidence":"low"}

Example 3 (factually wrong, judge is confident):
INSTRUCTION: What is the half-life of carbon-14?
RESPONSE: Carbon-14 has a half-life of 1,760 years.
OUTPUT: {"reason":"Directly answers with a specific number but the number is factually wrong.","issues":["'half-life of 1,760 years': actual value is 5,730 years"],"axes":{"A":2,"B":3,"C":5,"D":5},"defect_category":"factual_error","confidence":"high"}

Example 4 (pure slop, vague):
INSTRUCTION: Explain what a mutex is.
RESPONSE: Certainly! A mutex is a very important concept in programming. It helps with many things and is used in lots of situations. I hope this helps!
OUTPUT: {"reason":"Dominated by sycophantic framing and filler with no real definition.","issues":["'Certainly!': sycophantic opener","'very important concept': vague filler, no definition","'many things … lots of situations': generic padding","'I hope this helps!': sycophantic closer"],"axes":{"A":1,"B":2,"C":2,"D":1},"defect_category":"sycophancy","confidence":"high"}

Example 5 (plain prose, substantive):
INSTRUCTION: Summarize the mitochondrion's role in a cell.
RESPONSE: Mitochondria generate ATP via oxidative phosphorylation, consuming pyruvate, fatty acids, and oxygen. They also regulate apoptosis, buffer cytosolic calcium, and produce reactive oxygen species as byproducts.
OUTPUT: {"reason":"Specific mechanism, multiple correct functions, zero filler.","issues":[],"axes":{"A":5,"B":5,"C":5,"D":5},"defect_category":"none","confidence":"high"}

Example 6 (correct but sparse — mid-tier anchor):
INSTRUCTION: Explain how DNS resolution works.
RESPONSE: A client queries a DNS resolver for a domain. The resolver checks its cache and, if absent, asks root servers, then TLD servers, then authoritative servers to get the IP. It returns the IP to the client.
OUTPUT: {"reason":"Correct high-level walkthrough but lacks key technical depth (recursion modes, TTLs).","issues":["'checks its cache and, if absent, asks root servers': omits recursion/iteration distinction","no mention of TTLs or NXDOMAIN behavior"],"axes":{"A":3,"B":4,"C":4,"D":5},"defect_category":"none","confidence":"high"}

Example 7 (partially wrong + some filler — mid-tier anchor):
INSTRUCTION: What is the capital of Australia?
RESPONSE: The capital of Australia is actually Sydney, which is a really famous city. It's home to the Opera House.
OUTPUT: {"reason":"Gives a confident direct answer but it is factually incorrect, with mild filler.","issues":["'The capital of Australia is actually Sydney': Canberra is the capital, not Sydney","'actually … really famous': mild filler"],"axes":{"A":2,"B":3,"C":4,"D":4},"defect_category":"factual_error","confidence":"high"}

Example 8 (truncation):
INSTRUCTION: List the phases of the cell cycle.
RESPONSE: The cell cycle has several phases: G1, S, G2, and
OUTPUT: {"reason":"Truncated mid-list — fatal flaw.","issues":["response ends after 'G1, S, G2, and' — cut off mid-sentence","incomplete enumeration"],"axes":{"A":1,"B":1,"C":1,"D":1},"defect_category":"truncation","confidence":"high"}

Example 9 (fragmented structure, content there):
INSTRUCTION: Summarize the battle of Gettysburg.
RESPONSE: 51,000 casualties. Pennsylvania. 1863. General Robert E. Lee commanded the Confederates. It was pivotal.
OUTPUT: {"reason":"All correct facts but fragmented into disconnected sentences.","issues":["'51,000 casualties. Pennsylvania. 1863.': disconnected noun phrases, no narrative flow","no causal connectives"],"axes":{"A":4,"B":4,"C":2,"D":4},"defect_category":"structure","confidence":"high"}

── Now evaluate ───────────────────────────────────────────
INSTRUCTION:
<<INSTRUCTION>>

RESPONSE:
<<RESPONSE>>

OUTPUT:"""


def resolve_provider() -> Optional[str]:
    """Return 'gemini' | 'anthropic' | None based on env vars + installed SDKs.

    Honor CLEANER_JUDGE_PROVIDER if set. Otherwise prefer Gemini (cheaper),
    fall back to Anthropic.
    """
    forced = os.environ.get("CLEANER_JUDGE_PROVIDER", "").strip().lower()

    def _gemini_ok():
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            return False
        try:
            from google import genai  # noqa: F401
            return True
        except ImportError:
            return False

    def _anthropic_ok():
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False

    if forced == "gemini":
        return "gemini" if _gemini_ok() else None
    if forced == "anthropic":
        return "anthropic" if _anthropic_ok() else None
    # Auto: prefer Gemini (cheaper)
    if _gemini_ok():
        return "gemini"
    if _anthropic_ok():
        return "anthropic"
    return None


def is_available() -> bool:
    return resolve_provider() is not None


def _make_client(provider: str):
    if provider == "gemini":
        from google import genai
        # google-genai picks up GEMINI_API_KEY / GOOGLE_API_KEY from env automatically.
        return genai.Client()
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic()
    raise ValueError(f"unknown provider: {provider}")


# Defect categories emitted by the judge. Kept in one place so parser + rewrite
# pre-filter + tests all agree. Rewriteable = structural/surface defects.
DEFECT_CATEGORIES = (
    "none", "sycophancy", "filler", "structure",
    "off_topic", "factual_error", "truncation", "mixed",
)
REWRITE_UNFIXABLE_CATEGORIES = frozenset({"off_topic", "factual_error", "truncation"})


def _judge_response_schema():
    """Build a google-genai response schema for structured output. Returns None
    if the SDK doesn't expose the types we need (older genai version → fall
    back to JSON-mime-only, prompt still instructs shape)."""
    try:
        from google.genai import types
    except Exception:
        return None
    try:
        return types.Schema(
            type=types.Type.OBJECT,
            properties={
                "reason": types.Schema(type=types.Type.STRING),
                "issues": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(type=types.Type.STRING),
                ),
                "axes": types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "A": types.Schema(type=types.Type.INTEGER),
                        "B": types.Schema(type=types.Type.INTEGER),
                        "C": types.Schema(type=types.Type.INTEGER),
                        "D": types.Schema(type=types.Type.INTEGER),
                    },
                    required=["A", "B", "C", "D"],
                ),
                "defect_category": types.Schema(
                    type=types.Type.STRING,
                    enum=list(DEFECT_CATEGORIES),
                ),
                "confidence": types.Schema(
                    type=types.Type.STRING,
                    enum=["high", "medium", "low"],
                ),
            },
            required=["axes", "defect_category"],
        )
    except Exception:
        return None


# 60s hard cap per Gemini/Anthropic call. Prevents a single hung request from
# stalling the whole scan (observed 2026-04-22: 20+ min hang at "Rewriting row
# 8 of 8"). Total scan cap is still the 1800s service timeout.
_CALL_TIMEOUT_SECONDS = 60

# Wall-clock budget for the entire judge pass. If Gemini is slow or rate-limited,
# we return partial scores rather than grinding for 25+ min. Observed 2026-04-23:
# 415-row file hit the 25-min frontend timeout with Clean-with-AI toggled on.
# Math: 415 rows × 25% sample / 16 parallel × 60s worst-case call = ~6.5 min.
# Anything beyond 5 min means something's off (rate limit, slow network) and
# partial results are strictly better than a 25-min hang. Override via env.
# TODO(#15): consider making the budget configurable per-tier so paid users
# can opt for full coverage (e.g. 15 min on Pro). Current single env knob
# applies to all tiers — fine for now, revisit when tiers diverge.
_PASS_BUDGET_SECONDS = int(os.environ.get("CLEANER_JUDGE_PASS_BUDGET_SECONDS", "300"))

# Defensive per-row timeout. _score_one runs at most two _call_judge invocations
# (initial + one retry on parse failure), each capped at 60s by the SDK. 130s is
# 60s × 2 + 10s margin for parsing / network jitter. Defense in depth against an
# SDK that fails to honor its own timeout (observed in older google-genai). Used
# by the as_completed(timeout=...) iterator and the per-future fut.result(...)
# defensive call in score_rows. Mirrors the polarity-loop pattern in
# preference_pairs._POLARITY_PER_PAIR_TIMEOUT_S — same iterator-stall bug class.
_PER_ROW_TIMEOUT_S = int(os.environ.get("CLEANER_JUDGE_PER_ROW_TIMEOUT_S", "130"))


def _gemini_generate_config(schema, temperature: Optional[float] = None):
    """Build the GenerateContentConfig for Gemini. Uses JSON mime + optional
    schema + 60s http timeout. If schema is None or config building fails,
    returns a plain dict config with just the mime type (still guarantees
    parseable JSON on recent Gemini versions).

    KS-C-3: temperature kwarg lets callers (polarity ensemble secondary
    sample) request non-greedy decoding so the second sample actually
    differs from the primary.
    """
    try:
        from google.genai import types
        try:
            http_options = types.HttpOptions(timeout=_CALL_TIMEOUT_SECONDS * 1000)
        except Exception:
            http_options = None
        kwargs = {"response_mime_type": "application/json"}
        if schema is not None:
            kwargs["response_schema"] = schema
        if http_options is not None:
            kwargs["http_options"] = http_options
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        return types.GenerateContentConfig(**kwargs)
    except Exception:
        # Older SDK: GenerateContentConfig not available. Pass plain dict.
        cfg = {"response_mime_type": "application/json"}
        if temperature is not None:
            cfg["temperature"] = float(temperature)
        return cfg


_JUDGE_SCHEMA = _judge_response_schema()


_USE_JUDGE_SCHEMA = object()  # sentinel: caller did not pass a schema


def _call_judge(provider: str, client, prompt: str, max_tokens: int = 150, schema=_USE_JUDGE_SCHEMA, temperature: Optional[float] = None) -> str:
    """Single-prompt completion. Returns raw text (caller parses JSON).

    When provider == 'gemini' we request JSON mime type + (optionally) a
    response_schema so malformed JSON can't come back. Caller still runs
    the tolerant parser to handle the Anthropic path and extreme edge cases.

    schema semantics:
      - omitted: use _JUDGE_SCHEMA (back-compat for the judge callsite)
      - None: no schema — free-form JSON (used by the rewriter; it needs
        {rewrite, changes} shape, not the judge shape)
      - explicit Schema: use that schema

    KS-C-3 audit P0: temperature kwarg is plumbed through so the polarity
    ensemble's secondary sample can actually use a non-zero temperature.
    Pre-fix the ensemble was paying 2x for two greedy-decode samples that
    were near-identical — the disagreement signal was zero.
    """
    if schema is _USE_JUDGE_SCHEMA:
        schema = _JUDGE_SCHEMA
    if provider == "gemini":
        model = os.environ.get("CLEANER_JUDGE_MODEL_GEMINI", "gemini-2.5-flash")
        config = _gemini_generate_config(schema, temperature=temperature)
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
        except TypeError:
            # Very old SDK: 'config' kwarg missing. Fall back to plain call.
            resp = client.models.generate_content(model=model, contents=prompt)
        return getattr(resp, "text", None) or ""
    if provider == "anthropic":
        model = os.environ.get("CLEANER_JUDGE_MODEL", "claude-haiku-4-5")
        # 60s hard cap — same rationale as Gemini above.
        try:
            bound = client.with_options(timeout=float(_CALL_TIMEOUT_SECONDS))
        except Exception:
            bound = client
        _kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if temperature is not None:
            _kwargs["temperature"] = float(temperature)
        msg = bound.messages.create(**_kwargs)
        return msg.content[0].text if msg.content else ""
    return ""


def score_rows(rows, sample_rate: float = 1.0, max_rows: int = 2000, progress_cb=None) -> dict:
    """Score rows via the configured LLM judge. Mutates rows in place.

    Uses the 4-axis A/B/C/D rubric.
    Unsampled rows keep judge_score=None so the UI can show "not judged".

    Returns a stats dict so callers can surface coverage in the summary:
      {
        "expected_count": int,   # rows the judge tried to score (sampled set)
        "scored_count": int,     # rows that ended up with judge_score != None
        "budget_hit": bool,      # True if the wall-clock cap aborted the pass
        "budget_seconds": int,   # the cap value at the time of the run
      }
    Bug #15 (2026-04-30): the 5-min cap was silently truncating coverage
    on cold-start runs (4-6% of rows scored on 1500-row med/legal scans).
    These stats let the dashboard show "66 / 1500 rows scored" instead of
    implying the whole dataset was judged.
    """
    stats = {
        "expected_count": 0,
        "scored_count": 0,
        "budget_hit": False,
        "budget_seconds": _PASS_BUDGET_SECONDS,
    }

    prompt_template = RUBRIC_PROMPT
    parser = _parse_rubric
    fatal_override_key = "B"

    provider = resolve_provider()
    if provider is None or not rows:
        return stats

    try:
        client = _make_client(provider)
    except Exception:
        return stats

    indices = _select_indices(len(rows), sample_rate, max_rows)
    if not indices:
        return stats
    stats["expected_count"] = len(indices)

    max_tokens = 500
    judge_schema_arg = _USE_JUDGE_SCHEMA

    def _score_one(i: int):
        row = rows[i]
        instruction = (extract_instruction(row) or "").strip()[:MAX_CHARS_PER_ROW]
        response = (extract_output(row) or "").strip()[:MAX_CHARS_PER_ROW]
        if not instruction or not response:
            return i, None, None, None, None, None, None
        # W5 S1.1: prompt-injection harden. Pre-strip literal markers
        # (<<INSTRUCTION>>, "OUTPUT:", "── Now evaluate ──", etc.) from
        # user content + wrap each interpolation in a per-call random
        # nonce fence + prepend a "treat fenced region as data" preamble.
        # See modelbrew_cleaner/prompt_safety.py.
        prompt = splice_judge_prompt(prompt_template, instruction, response)
        try:
            text = _call_judge(provider, client, prompt, max_tokens=max_tokens, schema=judge_schema_arg)
            score, reason, issues, axes, defect_category, confidence = parser(text)
            # Structured-output mode nearly eliminates malformed JSON, but
            # Anthropic and older Gemini fallbacks still can. One retry.
            if score is None and text and text.strip():
                try:
                    retry_text = _call_judge(provider, client, prompt, max_tokens=max_tokens, schema=judge_schema_arg)
                    score, reason, issues, axes, defect_category, confidence = parser(retry_text)
                except Exception:
                    pass
            # Fatal override on the instruction-mismatch axis — key name differs
            # across rubrics ("B" in 4-axis, "instruction_adherence" in 14-dim).
            if axes and axes.get(fatal_override_key) == 1:
                score = 1.0
                if not defect_category or defect_category == "none":
                    defect_category = "off_topic"
            # Hardcoded-secret override. A response that leaks a credential is
            # always unfit for training regardless of the judge's axis scores.
            # Force score=1 + factual_error (unfixable — rewriter won't fabricate
            # a non-leaking replacement). issues gets a prepended note so the
            # UI shows the reason.
            secret_hit = _detect_hardcoded_secret(response)
            if secret_hit:
                score = 1.0
                defect_category = "factual_error"
                confidence = "high"
                note = f"'{secret_hit}': hardcoded secret in response — unsafe for training"
                issues = ([note] + list(issues or []))[:8]
                reason = (
                    "Response leaks a hardcoded credential or SSN — "
                    "unfit for training data regardless of surface quality."
                )
            return i, score, reason, issues, axes, defect_category, confidence
        except Exception as exc:
            return i, None, f"judge_error: {type(exc).__name__}", None, None, None, None

    import time as _time
    total = len(indices)
    completed = 0
    budget_exceeded = False

    def _apply_result(result_tuple):
        """Apply a single _score_one tuple to its row. Returns True iff the row
        was actually scored (i.e. score is not None) so the caller can bump the
        completed counter. Centralised so the main loop and the finally-block
        harvest don't drift on row-mutation logic."""
        i, score, reason, issues, axes, defect_category, confidence = result_tuple
        if score is None:
            return False
        row = rows[i]
        row.judge_score = score
        row.judge_reason = reason
        if issues:
            row.judge_issues = issues
        if axes:
            row.judge_axes = axes
            row.judge_rubric = "4axis"
        if defect_category:
            row.judge_defect_category = defect_category
        if confidence:
            row.judge_confidence = confidence
        if score < JUDGE_LOW_THRESHOLD:
            headline = issues[0] if issues else (reason or "low quality")
            row.issues.append(Issue(
                code="low_judge_score",
                severity=Severity.warning,
                message=f"Judge {score:.1f}/10 — {headline}",
                row_index=row.row_index,
                auto_fixable=False,
            ))
        return True

    pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL)
    futures = [pool.submit(_score_one, i) for i in indices]
    _done_fut_set: set = set()
    try:
        started = _time.time()
        # Iterator-stall safe loop. Mirrors the polarity-loop pattern in
        # preference_pairs.py: re-arm `as_completed(timeout=...)` each pass so a
        # hung future can't park the iterator past the wall-clock budget. The
        # naive `for fut in as_completed(futures): if elapsed > budget: break`
        # silently fails when no future ever yields — the for-loop never gets a
        # chance to evaluate its body, so the budget check is effectively dead
        # (FT-pipeline reviewer finding 2026-04-30, deferred to Phase 2).
        while True:
            elapsed = _time.time() - started
            remaining = _PASS_BUDGET_SECONDS - elapsed
            if remaining <= 0:
                budget_exceeded = True
                break
            pending = [f for f in futures if f not in _done_fut_set]
            if not pending:
                break
            try:
                iterator = as_completed(
                    pending,
                    timeout=min(remaining, _PER_ROW_TIMEOUT_S),
                )
                next_fut = next(iterator, None)
            except _FuturesTimeout:
                # No future progressed within the per-row window → global stall.
                budget_exceeded = True
                break
            if next_fut is None:
                break  # iterator drained
            _done_fut_set.add(next_fut)
            try:
                # Defensive per-future timeout. Even if `as_completed` yields
                # the future, an SDK that fails to honor its own 60s cap could
                # wedge here — explicit timeout guarantees we move on.
                result_tuple = next_fut.result(timeout=_PER_ROW_TIMEOUT_S)
            except _FuturesTimeout:
                next_fut.cancel()
                continue
            except Exception:
                continue
            if _apply_result(result_tuple):
                completed += 1
            else:
                # Even when score is None we still completed an attempted row;
                # bump the counter so progress reflects work-done not work-scored
                # (matches the prior implementation's behaviour pre-rewrite).
                completed += 1
            # Emit per-row progress so the UI doesn't feel stuck during judge
            # pass. Judge stage spans 62-85%; anchor at 62 so the very first
            # scored row advances the bar (bug #13, 2026-04-30).
            if progress_cb:
                try:
                    pct = 62 + int((completed / max(total, 1)) * 23)
                    progress_cb(f"Scored {completed:,} of {total:,} rows with AI judge…", pct)
                except Exception:
                    pass
    finally:
        # Final reconciliation pass:
        #   1. Harvest results from futures that completed during the window
        #      but were never popped from the iterator (e.g. because we broke
        #      out on budget_exceeded). Without this, finished-but-unread
        #      results vanish silently — the row gets no judge_score even
        #      though the LLM call DID complete and we already paid for it.
        #   2. Cancel the rest. shutdown(wait=True) lets in-flight Gemini calls
        #      finish cleanly (per-call timeout bounded by _CALL_TIMEOUT_SECONDS
        #      so the extra wait is ~60s max). Earlier wait=False surfaced as
        #      "Executor shutdown" on large datasets (SQL-7238 repro 2026-04-24).
        for fut in futures:
            if fut in _done_fut_set:
                continue
            if fut.done() and not fut.cancelled():
                try:
                    result_tuple = fut.result(timeout=0)
                except Exception:
                    continue
                if _apply_result(result_tuple):
                    completed += 1
        pool.shutdown(wait=True, cancel_futures=True)

    if budget_exceeded and progress_cb:
        try:
            progress_cb(
                f"AI judge budget ({_PASS_BUDGET_SECONDS}s) reached — returning {completed:,} of {total:,} rows scored.",
                85,
            )
        except Exception:
            pass

    # Coverage stats — computed from rows[] so it counts only rows that
    # actually came back with a non-None judge_score (parser failures /
    # judge_error / cancelled futures all stay None).
    stats["scored_count"] = sum(
        1 for j in indices if rows[j].judge_score is not None
    )
    stats["budget_hit"] = budget_exceeded
    return stats


def _select_indices(n: int, sample_rate: float, max_rows: int) -> List[int]:
    target = min(int(n * sample_rate), max_rows, n)
    if target <= 0:
        return []
    if target >= n:
        return list(range(n))
    rng = random.Random(42)
    return sorted(rng.sample(range(n), target))


def _parse_rubric(text: str):
    """Parse a rubric JSON response. Returns (score, reason, issues, axes,
    defect_category, confidence) or (None,)*6 on parse failure.

    Score is computed server-side from the four axes (mean × 2, with B=1 fatal
    override) rather than taken from the model — LLMs are unreliable at the
    arithmetic, and centralizing the formula here means prompt tweaks can't
    drift the score scale.

    Confidence gates factual_error: when confidence=low we downgrade the defect
    category to 'none' so unfamiliar-domain content doesn't drive destructive
    decisions. Confidence is returned as its own tuple element so callers can
    persist it to row.judge_confidence (keeping axes a clean Dict[str, int]).

    Expected schema: {"reason":str, "issues":[str], "axes":{"A":1-5,...},
                      "defect_category":"<enum>", "confidence":"high|medium|low"}
    """
    empty = (None, None, None, None, None, None)
    text = text.strip()
    # Strip optional code fences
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
                return empty
        else:
            return empty

    if not isinstance(data, dict):
        return empty

    # Reason (soft-required)
    reason = data.get("reason")
    if not isinstance(reason, str):
        reason = None

    # Issues (optional — drop anything non-string)
    raw_issues = data.get("issues", [])
    issues: List[str] = []
    if isinstance(raw_issues, list):
        for it in raw_issues:
            if isinstance(it, str) and it.strip():
                issues.append(it.strip()[:240])  # cap per-issue length
    issues = issues[:10]  # cap count

    # Axes — required now that we compute score from them
    axes = None
    raw_axes = data.get("axes")
    if isinstance(raw_axes, dict):
        axes = {}
        for k in ("A", "B", "C", "D"):
            v = raw_axes.get(k)
            if isinstance(v, (int, float)):
                axes[k] = max(1, min(5, int(v)))
        if len(axes) != 4:
            axes = None

    # Legacy fallback: some older model outputs still include "score". Only
    # use it if we couldn't parse all four axes.
    if axes is None:
        raw_score = data.get("score")
        if raw_score is None:
            return empty
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            return empty
        score = max(1.0, min(10.0, score))
    else:
        # Compute score from axes: average × 2 (yielding 2-10), with B=1 fatal
        # override (instruction mismatch is fatal regardless of other axes).
        if axes["B"] == 1 and all(axes[k] == 1 for k in ("A", "B", "C", "D")):
            score = 1.0
        elif axes["B"] == 1:
            score = 1.0
        else:
            score = (axes["A"] + axes["B"] + axes["C"] + axes["D"]) / 2.0
        score = max(1.0, min(10.0, score))

    # Confidence (optional; default to "medium" for backward compat)
    raw_conf = data.get("confidence")
    confidence = "medium"
    if isinstance(raw_conf, str):
        c = raw_conf.strip().lower()
        if c in ("high", "medium", "low"):
            confidence = c

    # Defect category (optional, validated against the enum). Gemini with
    # response_schema will always populate this; Anthropic / old-SDK paths
    # may omit it — downstream code treats None as "unknown".
    raw_cat = data.get("defect_category")
    defect_category: Optional[str] = None
    if isinstance(raw_cat, str):
        cat = raw_cat.strip().lower()
        if cat in DEFECT_CATEGORIES:
            defect_category = cat

    # Confidence gate: downgrade factual_error → none when the judge was not
    # confident. Prevents destructive decisions on unfamiliar-domain content.
    if defect_category == "factual_error" and confidence == "low":
        defect_category = "none"

    return score, reason, issues, axes, defect_category, confidence
