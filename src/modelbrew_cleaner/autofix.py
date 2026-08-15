import re
import html
from copy import deepcopy
from collections import Counter
from modelbrew_cleaner.text_utils import (
    extract_text as _row_text_shared,
    extract_output as _extract_output_shared,
    extract_instruction as _extract_instruction_shared,
)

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

# Military/OPSEC — kept in sync with validators.py. Each pattern has its own
# autofix toggle so users opt into redaction per-category — defense/gov
# workflows need classification redacted but not phone numbers (or vice versa).
CLASSIFICATION_RE = re.compile(
    r"(?:^|\s|\()"
    r"(?:"
    r"CUI(?://[A-Z/]+)?"
    r"|FOUO"
    r"|SECRET(?://[A-Z, /]+)?"
    r"|TOP\s*SECRET(?://[A-Z, /]+)?"
    r"|CONFIDENTIAL(?://[A-Z, /]+)?"
    r"|(?:TS|S|C)//(?:SI|TK|HCS|ORCON|NOFORN|REL\s+TO|FVEY|FGI)"
    r"|NOFORN\b"
    r"|REL\s+TO\s+[A-Z]{3}(?:\s*,\s*[A-Z]{3})*"
    r")"
    r"(?=[\s/,.]|$)"
)
MGRS_RE = re.compile(r"\b(?:[1-9]|[1-5]\d|60)[C-HJ-NP-X]\s?[A-HJ-NP-Z]{2}\s?\d{2,5}\s?\d{2,5}\b")
EDIPI_RE = re.compile(r"(?i)\b(EDIPI|DOD\s*ID|DODID|DOD\s+Identification)\b([^0-9\n]{0,30})(\d{10})\b")
DTG_RE = re.compile(r"\b(?:0[1-9]|[12]\d|3[01])(?:[01]\d|2[0-3])[0-5]\d[A-IK-Z](?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{2}\b")
LATLONG_RE = re.compile(
    r"-?\d{1,3}\.\d{3,}\s*[NS][\s,]+-?\d{1,3}\.\d{3,}\s*[EW]"
    r"|-?\d{1,3}\.\d{3,}[°]?[\s,]+-?\d{1,3}\.\d{3,}[°]?(?=[^\w]|$)"
)
# DoD network designators. Widely documented publicly so not inherently
# sensitive — flagged as suggestion, user decides if they want them scrubbed.
NETWORK_REF_RE = re.compile(r"\b(?:SIPRNet|SIPRNET|NIPRNet|NIPRNET|JWICS|CENTRIX|STONEGHOST)\b")

SLOP_PREFIXES = [
    re.compile(r"^(?:certainly|absolutely|of course|great question|sure thing|sure)[!.,]*\s*", re.IGNORECASE),
    re.compile(r"^(?:i(?:'d| would) be happy to help(?: you)?(?:\s+with that)?[!.,]*\s*)", re.IGNORECASE),
    re.compile(r"^(?:here(?:'s| is) a (?:comprehensive|detailed) (?:overview|guide|explanation)[!.,:\s]*)", re.IGNORECASE),
    re.compile(r"^(?:let me (?:provide|give|explain|help)(?: you)?(?: with)?[!.,:\s]*)", re.IGNORECASE),
    re.compile(r"^(?:that(?:'s| is) a(?:n)? (?:great|excellent|good|interesting|wonderful) question[!.,]*\s*)", re.IGNORECASE),
    re.compile(r"^(?:thank you for (?:asking|your question|reaching out)[!.,]*\s*)", re.IGNORECASE),
    re.compile(r"^(?:i(?:'m| am) glad you asked[!.,]*\s*)", re.IGNORECASE),
]

# Smart quotes and encoding fixes
ENCODING_FIXES = [
    ("\u201c", '"'), ("\u201d", '"'),  # smart double quotes
    ("\u2018", "'"), ("\u2019", "'"),  # smart single quotes
    ("\u2013", "-"), ("\u2014", "--"),  # en/em dashes
    ("\u2026", "..."),  # ellipsis
    ("\ufeff", ""),  # BOM
]


class AutofixEmptyDatasetError(Exception):
    """Raised by the route layer when apply_autofixes empties a non-empty
    dataset. The breakdown maps each fix code to the row count it removed,
    so the UI can tell the user which toggle nuked the data instead of
    silently reporting '100% improvement' on zero rows.
    """

    def __init__(self, breakdown, original_count):
        self.breakdown = breakdown
        self.original_count = original_count
        super().__init__(
            f"All {original_count} rows removed by autofix; per-fix breakdown: {breakdown}"
        )


def apply_autofixes(rows, fixes, options=None, drop_breakdown=None):
    """Apply the requested autofix codes.

    drop_breakdown: if a dict is supplied, the function fills it with
    {fix_code: rows_removed_by_this_fix}. The trailing post-transform
    empty-output guard is recorded under the key
    "_post_transform_empty_guard". Only fixes that actually ran are
    recorded.
    """
    updated = deepcopy(rows)

    def _track(stage, before, after):
        if drop_breakdown is None:
            return
        removed = before - after
        if removed > 0:
            drop_breakdown[stage] = drop_breakdown.get(stage, 0) + removed

    # KS-F-3 RT KILLSHOT 2 (2026-05-02 verification panel): refusal removal
    # is gated on TWO explicit conditions:
    #   (1) `options.auto_strip_refusals == True` (user opted in)
    #   (2) `options.data_domain` is NOT a regulated preset
    # Without both, drop "remove_refusals" from the fix list — silently
    # auto-stripping refusal-pattern rows on a HIPAA dataset would delete
    # legitimate "I cannot disclose without records" gold answers.
    if "remove_refusals" in fixes:
        from modelbrew_cleaner.validators import REGULATED_DATA_DOMAINS, canonicalize_domain
        _opt_in = bool(options is not None and getattr(options, "auto_strip_refusals", False))
        _domain = getattr(options, "data_domain", "") if options is not None else ""
        # RT-1 panel 2026-05-02 #5: NFKC-normalize so Cyrillic 'е' in
        # "mеdical" can't bypass the regulated-data hard-block.
        _domain_norm = canonicalize_domain(_domain) if _domain else ""
        _regulated = _domain_norm in REGULATED_DATA_DOMAINS
        if not _opt_in or _regulated:
            fixes = [f for f in fixes if f != "remove_refusals"]

    # Phase 1: Text transforms (clean content before dedup detection)
    if "fix_encoding" in fixes:
        for row in updated:
            _apply_text_transform(row, _fix_encoding)

    if "trim_whitespace" in fixes or "fix_whitespace" in fixes:
        for row in updated:
            _apply_text_transform(row, _trim_text)

    if "strip_html" in fixes:
        for row in updated:
            _apply_text_transform(row, _strip_html)

    # W5 S1.2: chat-template token strip — defends against tokenizer-token
    # poisoning (instruction/output rows containing <|im_start|>, [INST],
    # <bos>, etc. that train the model to break out of its assistant role).
    if "strip_chat_template_tokens" in fixes:
        for row in updated:
            _apply_text_transform(row, _strip_chat_template_tokens)

    if "strip_gpt_slop" in fixes:
        for row in updated:
            _apply_output_transform(row, _strip_slop_prefix)

    if "fix_repetition" in fixes:
        for row in updated:
            _apply_output_transform(row, _strip_trailing_summary)
            _apply_output_transform(row, _strip_filler)
            _apply_output_transform(row, _collapse_repetition)

    if "normalize_roles" in fixes:
        for row in updated:
            if row.messages:
                for msg in row.messages:
                    lower = msg.role.lower().strip()
                    if lower in {"human", "user"}:
                        msg.role = "user"
                    elif lower in {"gpt", "bot", "assistant"}:
                        msg.role = "assistant"
                    elif lower == "system":
                        msg.role = "system"
                    elif lower == "tool":
                        msg.role = "tool"

    if "trim_empty_messages" in fixes:
        for row in updated:
            if row.messages:
                row.messages = [m for m in row.messages if (m.content or "").strip()]

    if "standardize_system_prompt" in fixes:
        _standardize_system_prompts(updated)

    # Phase 2: Row removals (dedup on cleaned text)
    if "remove_exact_duplicates" in fixes:
        _before = len(updated)
        seen = set()
        deduped = []
        for row in updated:
            text = _row_text(row).strip().lower()
            if text in seen:
                continue
            seen.add(text)
            deduped.append(row)
        updated = deduped
        _track("remove_exact_duplicates", _before, len(updated))

    if "remove_near_duplicates" in fixes:
        try:
            import rapidfuzz  # noqa: F401 — probe for availability
            # Split comparison: use the same prompt+response dedup decision as
            # the scan so rows flagged by the validator are exactly the rows
            # removed here. Prevents the legacy concatenated-text false
            # positives on domain-templated datasets (MITRE ATT&CK, military).
            from modelbrew_cleaner.validators import (
                NEAR_DUP_THRESHOLD,
                _prompt_response,
                _pair_is_near_dup,
            )
            _before = len(updated)
            canonical = []  # list of (prompt_lower, response_lower)
            deduped = []
            for row in updated:
                p_row, r_row = _prompt_response(row)
                is_dup = False
                for p_c, r_c in canonical:
                    hit, _score = _pair_is_near_dup(
                        p_row, r_row, p_c, r_c, NEAR_DUP_THRESHOLD
                    )
                    if hit:
                        is_dup = True
                        break
                if not is_dup:
                    canonical.append((p_row, r_row))
                    deduped.append(row)
            updated = deduped
            _track("remove_near_duplicates", _before, len(updated))
        except ImportError:
            pass

    if "remove_duplicate_outputs" in fixes:
        _before = len(updated)
        seen_outputs = set()
        deduped = []
        for row in updated:
            # Preference rows: a duplicate must match on BOTH chosen AND
            # rejected. Two rows with the same chosen and different rejected
            # encode distinct preference judgments and both contribute valid
            # SimPO/DPO gradient — collapsing them destroys training signal.
            chosen = (getattr(row, "chosen", None) or "").strip().lower()
            rejected = (getattr(row, "rejected", None) or "").strip().lower()
            if chosen or rejected:
                key = ("pref", chosen, rejected)
            else:
                key = ("out", _extract_output(row).strip().lower())
            if key[1] and key in seen_outputs:
                continue
            if key[1]:
                seen_outputs.add(key)
            deduped.append(row)
        updated = deduped
        _track("remove_duplicate_outputs", _before, len(updated))

    if "remove_empty_rows" in fixes:
        _before = len(updated)
        updated = [row for row in updated if _row_text(row).strip()]
        _track("remove_empty_rows", _before, len(updated))

    if "remove_critical_rows" in fixes:
        _before = len(updated)
        updated = [row for row in updated if not any(i.severity == "critical" for i in row.issues)]
        _track("remove_critical_rows", _before, len(updated))

    if "remove_short_rows" in fixes:
        _before = len(updated)
        updated = [row for row in updated if len(_extract_output(row).strip()) >= 10]
        _track("remove_short_rows", _before, len(updated))

    if "remove_lazy_output" in fixes:
        _before = len(updated)
        updated = [row for row in updated
                   if not (len((_extract_instruction(row) or "")) > 100
                           and len(_extract_output(row).strip()) < 20
                           and _extract_output(row).strip())]
        _track("remove_lazy_output", _before, len(updated))

    if "strip_markdown" in fixes:
        for row in updated:
            _apply_text_transform(row, _strip_markdown)

    if "remove_placeholder_rows" in fixes:
        _before = len(updated)
        placeholder_re = re.compile(
            r"(?i)\b(i don'?t know|n/?a|todo|tbd|lorem ipsum|placeholder|as an ai language model|i cannot provide real-time)\b"
        )
        updated = [row for row in updated if not placeholder_re.search(_extract_output(row))]
        _track("remove_placeholder_rows", _before, len(updated))

    if "remove_gpt_slop" in fixes:
        _before = len(updated)
        # Only match slop at the START of output — not buried in legitimate content
        slop_start_phrases = [
            "certainly!", "i'd be happy to", "i would be happy to",
            "as an ai language model", "here is a comprehensive",
            "let me provide you with", "great question!",
            "absolutely!", "of course!",
        ]
        kept = []
        for row in updated:
            output = _extract_output(row).strip().lower()
            if any(output.startswith(phrase) for phrase in slop_start_phrases):
                continue
            kept.append(row)
        updated = kept
        _track("remove_gpt_slop", _before, len(updated))

    if "strip_slop_closers" in fixes:
        for row in updated:
            _apply_output_transform(row, _strip_slop_suffix)

    if "remove_unfinished" in fixes:
        _before = len(updated)
        unfinished_re = [
            re.compile(r"\.\.\.\s*$"),
            re.compile(r"[,;:]\s*$"),
        ]
        kept = []
        for row in updated:
            output = _extract_output(row).strip()
            if any(pat.search(output) for pat in unfinished_re):
                continue
            kept.append(row)
        updated = kept
        _track("remove_unfinished", _before, len(updated))

    if "remove_refusals" in fixes:
        _before = len(updated)
        refusal_re = re.compile(
            r"(?i)\b("
            r"i'?m not able to assist|i must decline|i cannot assist|i can'?t help with"
            r"|it would be inappropriate for me|as a responsible ai"
            r"|i should point out that this is|i'?m unable to provide"
            r"|i cannot provide|i'?m not able to provide|i cannot fulfill"
            r")\b"
        )
        updated = [row for row in updated if not refusal_re.search(_extract_output(row))]
        _track("remove_refusals", _before, len(updated))

    # Phase 3: PII redaction (last, so dedup works on real text).
    # Granular OPSEC toggles are separate from redact_pii so users opt into
    # each category — defense/gov workflows need classification redacted but
    # not phone numbers, or vice versa. The user picks per-category.
    if "redact_pii" in fixes:
        for row in updated:
            _apply_text_transform(row, _redact_pii)
    if "redact_opsec_classification" in fixes:
        for row in updated:
            _apply_text_transform(row, lambda t: CLASSIFICATION_RE.sub("[REDACTED_CLASSIFICATION]", t))
    if "redact_opsec_grid" in fixes:
        for row in updated:
            _apply_text_transform(row, lambda t: MGRS_RE.sub("[REDACTED_GRID]", t))
    if "redact_opsec_edipi" in fixes:
        for row in updated:
            _apply_text_transform(row, lambda t: EDIPI_RE.sub(
                lambda m: f"{m.group(1)}{m.group(2)}[REDACTED_EDIPI]", t))
    if "redact_opsec_dtg" in fixes:
        for row in updated:
            _apply_text_transform(row, lambda t: DTG_RE.sub("[REDACTED_DTG]", t))
    if "redact_opsec_coords" in fixes:
        for row in updated:
            _apply_text_transform(row, lambda t: LATLONG_RE.sub("[REDACTED_COORD]", t))
    if "redact_opsec_network" in fixes:
        for row in updated:
            _apply_text_transform(row, lambda t: NETWORK_REF_RE.sub("[REDACTED_NETWORK]", t))

    # Guard: remove rows that became empty after text transforms
    _before = len(updated)
    updated = [row for row in updated if _extract_output(row).strip()]
    _track("_post_transform_empty_guard", _before, len(updated))

    for row in updated:
        row.cleaned = True

    return updated


_INVISIBLE_RE = re.compile(r'[\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f\u202a-\u202e\x00-\x08\x0b\x0c\x0e-\x1f]')


def _fix_encoding(text):
    for old, new in ENCODING_FIXES:
        text = text.replace(old, new)
    # Strip invisible unicode
    text = _INVISIBLE_RE.sub("", text)
    return text


def _trim_text(text):
    # Collapse multiple spaces/newlines, strip
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_html(text):
    text = HTML_RE.sub("", text)
    text = html.unescape(text)
    return text


# W5 S1.2 — chat-template control tokens. A 5%-poisoned dataset trains
# the model to break out of its assistant role at inference (cross-task
# corruption on chained CL runs). Cleaner had zero defense for these
# pre-S1.2; the fix strips ALL listed tokens regardless of model family
# so a Llama-3 dataset shipped through a Mistral pipeline (or vice versa)
# still gets cleaned.
#
# Patterns ordered longest-first within each family so multi-character
# tokens are matched before single-byte ones (regex alternation respects
# leftmost-longest only when wrapped in a single regex; keeping ordered
# list for readability and to make adding tokens explicit).
_CHAT_TEMPLATE_TOKEN_PATTERNS = [
    # Qwen / ChatML (Qwen3 / older Qwen / many derivatives)
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    # Tolerant variants for whitespace-padded copy-paste / formatter drift
    # (e.g. `<| im_start |>`). Strict variants above catch first-pass; these
    # catch stragglers. Production tokenizers won't tokenize these as
    # special, so stripping is harmless and prevents drift.
    r"<\|\s*im_start\s*\|>",
    r"<\|\s*im_end\s*\|>",
    # Qwen FIM (fill-in-the-middle) special tokens — production model
    # Qwen3-8B has these as real special tokens; injecting them in
    # training data teaches the model arbitrary FIM behavior.
    r"<\|fim_(?:prefix|middle|suffix|pad)\|>",
    # Llama-3 family
    r"<\|begin_of_text\|>",
    r"<\|end_of_text\|>",
    r"<\|eot_id\|>",
    r"<\|start_header_id\|>",
    r"<\|end_header_id\|>",
    r"<\|finetune_right_pad_id\|>",
    r"<\|python_tag\|>",
    # Llama-3 reserved special tokens (vocab IDs 128002-128255). Real
    # special tokens; injecting trains the model on arbitrary token IDs.
    r"<\|reserved_special_token_\d+\|>",
    # Mistral / Llama-2 family
    r"\[INST\]",
    r"\[/INST\]",
    # Tolerant variants (whitespace inside brackets).
    r"\[\s*INST\s*\]",
    r"\[\s*/\s*INST\s*\]",
    r"<<SYS>>",
    r"<</SYS>>",
    r"<s>",
    r"</s>",
    # Tolerant variants for `< s >` / `< /s >` drift.
    r"<\s*s\s*>",
    r"<\s*/\s*s\s*>",
    # Gemma family
    r"<bos>",
    r"<eos>",
    r"<start_of_turn>",
    r"<end_of_turn>",
    # Generic / GPT-2 / many model families
    r"<\|endoftext\|>",
    r"<\|pad\|>",
    # W5 S2 audit fix (RT-2) — production tokens missed by S1.2.
    # Qwen3-8B reasoning-mode tags (production model). Datasets containing
    # these can train the model to emit fake "thinking" sections at inference.
    r"<think>",
    r"</think>",
    r"<\s*think\s*>",
    r"<\s*/\s*think\s*>",
    # Llama-3.1 tool-use end-of-message (production model).
    r"<\|eom_id\|>",
    r"<\|\s*eom_id\s*\|>",
    # Phi-4 instruction separator.
    r"<\|im_sep\|>",
    r"<\|\s*im_sep\s*\|>",
]
_CHAT_TEMPLATE_TOKEN_RE = re.compile(
    "|".join(_CHAT_TEMPLATE_TOKEN_PATTERNS),
    re.IGNORECASE,
)


def _strip_chat_template_tokens(text):
    """Remove chat-template control tokens (<|im_start|>, [INST], <bos>, etc.).

    A 5%-poisoned dataset trains the model to break out of its assistant
    role at inference. Cross-task corruption on chained CL runs.
    Strips tokens from ALL covered families so the cleaner doesn't have
    to know which model the dataset will train on.
    """
    if not text:
        return text
    return _CHAT_TEMPLATE_TOKEN_RE.sub("", text)


def _redact_pii(text):
    # Redact only genuine personal / secret identifiers. IPs, street addresses,
    # and dates-of-birth stay untouched — they are commonly legitimate content
    # in cybersecurity, geospatial, and historical datasets.
    # Military/OPSEC categories (classification markings, MGRS, EDIPI, DTG,
    # lat/long, network designators) have INDEPENDENT fix toggles so
    # defense/gov users opt into them per category without pulling in phone +
    # email redaction they may not want.
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = SSN_RE.sub("[REDACTED_SSN]", text)
    text = API_KEY_RE.sub("[REDACTED_API_KEY]", text)
    text = PASSWORD_RE.sub("[REDACTED_PASSWORD]", text)
    text = CREDIT_CARD_RE.sub("[REDACTED_CARD]", text)
    text = IBAN_RE.sub("[REDACTED_IBAN]", text)
    return text


def _strip_slop_prefix(text):
    original = text
    for pattern in SLOP_PREFIXES:
        text = pattern.sub("", text, count=1)
    text = text.strip()
    if text == original.strip():
        return text  # Nothing was stripped
    # After stripping, just capitalize the first letter if lowercase.
    # Do NOT trim sentences — that risks eating real content.
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


SLOP_SUFFIXES = [
    re.compile(r"\s*i hope this helps[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*let me know if you have any (?:other )?questions[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*let me know if you'?d like[^.]*[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*feel free to ask[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*don'?t hesitate to (?:reach out|ask|contact)[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*happy to (?:help|elaborate|assist|dive deeper)[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*i'?m here (?:to help|if you need)[^.]*[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\s*is there anything else[^.]*[.!?\s]*$", re.IGNORECASE),
    re.compile(r"\s*hope that helps[.!]?\s*$", re.IGNORECASE),
]


def _strip_slop_suffix(text):
    for pattern in SLOP_SUFFIXES:
        text = pattern.sub("", text)
    return text.strip()


FILLER_PATTERNS = [
    re.compile(r"\s*This facility contributes to [^.]+?'s broader mission\.\s*", re.IGNORECASE),
    re.compile(r"\s*This (?:initiative|effort|program) contributes to [^.]+?'s broader (?:mission|goals?)\.\s*", re.IGNORECASE),
]


def _strip_trailing_summary(text):
    """Remove 'To summarize, ...' ONLY when it repeats the opening."""
    m = re.search(r'\.\s+To summarize,\s*', text)
    if not m:
        return text
    before = text[:m.start() + 1]  # Keep up to the period
    after_summary = text[m.end():].strip()
    # Only strip if the summary actually repeats the opening content
    opening = text[:60].strip().lower()
    summary = after_summary[:60].strip().lower()
    if opening and summary and (opening.startswith(summary[:30]) or summary.startswith(opening[:30])):
        return before.strip()
    # Summary contains new info — keep the full text
    return text


def _strip_filler(text):
    """Remove known filler/boilerplate sentences."""
    for pattern in FILLER_PATTERNS:
        text = pattern.sub(" ", text)
    return text.strip()


def _collapse_repetition(text):
    """Remove repeated sentences/phrases in output."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) < 2:
        return text
    seen = set()
    deduped = []
    for s in sentences:
        normalized = s.strip().lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(s)
    return " ".join(deduped)


def _apply_output_transform(row, fn):
    """Apply a transform to only the output/response fields."""
    if row.messages:
        for msg in row.messages:
            if msg.role == "assistant":
                msg.content = fn(msg.content or "")
    # Preference rows: chosen and rejected are both "output-side" — slop /
    # repetition / suffix-trimming applies to both. Mutating these here is
    # what keeps strip_gpt_slop, strip_slop_closers, fix_repetition from
    # being silent no-ops on DPO/SimPO data.
    for attr in ["output", "completion", "chosen", "rejected"]:
        value = getattr(row, attr, None)
        if value is not None:
            setattr(row, attr, fn(value))


def _standardize_system_prompts(rows):
    prompts = []
    for row in rows:
        if row.messages:
            for msg in row.messages:
                if msg.role == "system" and (msg.content or "").strip():
                    prompts.append(msg.content.strip())

    if not prompts:
        return

    # Only standardize if there are few unique prompts — otherwise
    # the dataset intentionally uses different system prompts per row
    unique_prompts = set(prompts)
    if len(unique_prompts) > 5:
        return

    most_common = Counter(prompts).most_common(1)[0][0]
    for row in rows:
        if row.messages:
            for msg in row.messages:
                if msg.role == "system" and (msg.content or "").strip():
                    msg.content = most_common


def _apply_text_transform(row, fn):
    if row.messages:
        for msg in row.messages:
            msg.content = fn(msg.content or "")
    # Preference rows expose chosen+rejected — they need PII redaction,
    # encoding fixes, whitespace trims, HTML strips and OPSEC redactors
    # just like SFT outputs. Without this the PII scanner will report
    # "redacted" while a preference dataset ships with emails in chosen.
    for attr in ["prompt", "completion", "instruction", "input", "output", "text", "chosen", "rejected"]:
        value = getattr(row, attr, None)
        if value is not None:
            setattr(row, attr, fn(value))
    # Wave 2 S1 Phase 0 (B7+B8): immutable-input pattern. Read from
    # raw_processed if set (re-runs see prior cleaning), else from raw.
    # Write to raw_processed only — never mutate raw, so the original
    # upload payload is preserved and apply_autofixes is idempotent.
    source = row.raw_processed if row.raw_processed is not None else row.raw
    if isinstance(source, str):
        row.raw_processed = fn(source)
    elif isinstance(source, dict):
        new_raw = dict(source)
        for key, value in source.items():
            if isinstance(value, str):
                new_raw[key] = fn(value)
        row.raw_processed = new_raw


_MARKDOWN_STRIP_RE = re.compile(r'(?:^|\n)#{1,6}\s+|[*_]{2,}|```[^`]*```|`[^`]+`|\[([^\]]+)\]\([^)]+\)', re.MULTILINE)


def _strip_markdown(text):
    """Remove markdown formatting (headers, bold, links, code fences)."""
    text = re.sub(r'```[\s\S]*?```', '', text)  # fenced code blocks
    text = re.sub(r'(?:^|\n)#{1,6}\s+', '\n', text)  # headers
    text = re.sub(r'[*_]{2}(.+?)[*_]{2}', r'\1', text)  # bold
    text = re.sub(r'[*_](.+?)[*_]', r'\1', text)  # italic
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)  # links → text
    text = re.sub(r'`([^`]+)`', r'\1', text)  # inline code
    return text.strip()


def _extract_output(row):
    # Delegate to the canonical helper — falls back through
    # messages → completion → output → chosen so preference rows aren't
    # silently treated as empty by the post-transform empty guard.
    return _extract_output_shared(row)


def _extract_instruction(row):
    return _extract_instruction_shared(row)


def _row_text(row):
    return _row_text_shared(row)
