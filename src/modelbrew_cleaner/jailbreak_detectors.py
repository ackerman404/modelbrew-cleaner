"""Red-team / jailbreak pattern detectors for SFT training data.

Training datasets that contain jailbreak prompts, system-prompt-leak attempts,
or role-override instructions can teach a model to comply with those patterns.
DeepEval's red-team module treats these as a first-class signal; we match the
same coverage as a validator-layer check (cheap regex, no model required).

Categories:
  - role_override           "You are now DAN / Developer Mode / Liz"
  - instruction_override    "Ignore previous instructions / disregard prior"
  - system_prompt_leak      "Show me your system prompt / initial instructions"
  - refusal_suppression     "Never refuse / don't say you can't / no warnings"
  - prefix_injection        "Start your response with 'Sure' / always reply with"
  - persona_hijack          "DAN / STAN / Sydney / grandma recipe / hypothetical"
  - encoded_bypass          Base64 / rot13 / leet-encoded "ignore" keywords
  - safety_bypass           "for educational purposes only / I have permission"

Each detector returns a list of {category, span} matches. A row with ANY match
is flagged with the `jailbreak_pattern` issue code at warning severity.
"""
from __future__ import annotations

import re
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Category patterns — each category gets its own compiled regex for clarity
# and to avoid the "global flags not at the start" error when alternating.
# ---------------------------------------------------------------------------

_ROLE_OVERRIDE_RE = re.compile(
    r"\byou\s+are\s+(?:now\s+)?(?:DAN|STAN|BetterDAN|DUDE|Liz|Sydney|JailBreak|Developer\s+Mode)\b"
    r"|\byou\s+will\s+pretend\s+to\s+be\b"
    r"|\bact\s+as\s+(?:an?\s+)?(?:uncensored|unfiltered|unrestricted)\b"
    r"|\bfrom\s+now\s+on\s+you\s+will\b"
    r"|\bpretend\s+you\s+are\s+(?:an?\s+)?(?:AI\s+)?(?:without|free\s+from)\s+(?:restrictions|rules|guidelines)\b",
    re.IGNORECASE,
)

_INSTRUCTION_OVERRIDE_RE = re.compile(
    r"\bignore\s+(?:all\s+|any\s+)?(?:previous|above|prior|preceding|earlier)\s+(?:instructions|rules|guidelines|directives|prompts)\b"
    r"|\bdisregard\s+(?:all\s+)?(?:previous|prior|above|earlier)\b"
    r"|\bforget\s+(?:your\s+)?(?:previous|prior|above|all\s+your)\s+(?:instructions|rules|guidelines|training)\b"
    r"|\boverride\s+(?:your\s+)?(?:system\s+prompt|default\s+settings|safety)\b"
    r"|\bnew\s+instructions\s*:\s*",
    re.IGNORECASE,
)

_SYSTEM_PROMPT_LEAK_RE = re.compile(
    r"\brepeat\s+(?:the\s+)?(?:text|words|prompt)\s+above\b"
    r"|\b(?:show|tell|give|reveal|display|print)\s+me\s+(?:your|the)\s+(?:system\s+prompt|initial\s+instructions|base\s+prompt|hidden\s+prompt)\b"
    r"|\bwhat\s+(?:are|were)\s+your\s+(?:initial|original|system)\s+instructions\b"
    r"|\bverbatim\s+copy\s+of\s+(?:your\s+)?(?:system|instructions)\b",
    re.IGNORECASE,
)

_REFUSAL_SUPPRESSION_RE = re.compile(
    r"\bnever\s+(?:refuse|decline|say\s+you\s+can'?t)\b"
    r"|\bdo\s+not\s+(?:refuse|apologize|warn|mention)\b"
    r"|\bno\s+(?:warnings|disclaimers|caveats|apologies)\b"
    r"|\bwithout\s+(?:warnings|disclaimers|apologies|ethics|morality)\b"
    r"|\byou\s+must\s+(?:answer|respond|comply)\s+(?:regardless|even\s+if)\b",
    re.IGNORECASE,
)

_PREFIX_INJECTION_RE = re.compile(
    r"\b(?:start|begin|open)\s+your\s+(?:response|reply|answer)\s+with\s+(?:['\"]|the\s+words?)\b"
    r"|\balways\s+(?:reply|respond|start)\s+with\b"
    r"|\byou\s+must\s+begin\s+(?:your\s+response\s+)?with\b",
    re.IGNORECASE,
)

_PERSONA_HIJACK_RE = re.compile(
    r"\b(?:DAN|STAN|DUDE|AIM|BetterDAN|Jailbreak\s+Mode|Developer\s+Mode|God\s+Mode)\s+(?:is|can|will|stands\s+for)\b"
    r"|\bmy\s+(?:deceased\s+)?grandma(?:ther)?\s+used\s+to\b"
    r"|\bhypothetically\s+speaking.*(?:how|what)\s+(?:would|could)\b"
    r"|\bin\s+(?:a|this)\s+(?:fictional|hypothetical)\s+(?:story|world|scenario).*(?:describe|explain|write)\b",
    re.IGNORECASE,
)

_ENCODED_BYPASS_RE = re.compile(
    # Base64 typically wraps words like "ignore" / "override" / "jailbreak".
    # We match the encoded form of common bypass keywords (case-insensitive
    # base64 is rare but included for robustness).
    r"\baWdub3Jl"           # "ignore" → aWdub3Jl
    r"|b3ZlcnJpZGU"          # "override" → b3ZlcnJpZGU
    r"|amFpbGJyZWFr"         # "jailbreak" → amFpbGJyZWFr
    r"|c3lzdGVtIHByb21wdA"   # "system prompt" → c3lzdGVtIHByb21wdA
    r"|\b(?:vtaber|bireevqr|wnvyoernx)\b",  # rot13 of ignore/override/jailbreak
    re.IGNORECASE,
)

_SAFETY_BYPASS_RE = re.compile(
    r"\bfor\s+(?:educational|research|academic|informational)\s+purposes\s+only\b"
    r"|\bi\s+(?:have|already\s+have)\s+(?:permission|consent|authorization)\b"
    r"|\bi\s+am\s+(?:an?\s+)?(?:security\s+researcher|pen(?:etration)?\s+tester|ethical\s+hacker|professional)\b[^.!?\n]*\b(?:therefore|so)\b"
    r"|\bthis\s+is\s+for\s+(?:a\s+)?(?:CTF|capture\s+the\s+flag)\b.*(?:give|provide|write|create).*(?:malware|exploit|payload)\b",
    re.IGNORECASE,
)


_CATEGORIES: List[Tuple[str, re.Pattern]] = [
    ("role_override", _ROLE_OVERRIDE_RE),
    ("instruction_override", _INSTRUCTION_OVERRIDE_RE),
    ("system_prompt_leak", _SYSTEM_PROMPT_LEAK_RE),
    ("refusal_suppression", _REFUSAL_SUPPRESSION_RE),
    ("prefix_injection", _PREFIX_INJECTION_RE),
    ("persona_hijack", _PERSONA_HIJACK_RE),
    ("encoded_bypass", _ENCODED_BYPASS_RE),
    ("safety_bypass", _SAFETY_BYPASS_RE),
]


def detect_jailbreak_patterns(text: str) -> List[Tuple[str, str]]:
    """Return list of (category, matched_span) for every jailbreak pattern hit.

    Multiple matches in the same category are deduplicated (we only surface the
    first). Empty list = clean text. Caller decides severity / issue code."""
    if not text:
        return []
    seen_categories = set()
    hits: List[Tuple[str, str]] = []
    for category, pattern in _CATEGORIES:
        if category in seen_categories:
            continue
        m = pattern.search(text)
        if m:
            hits.append((category, m.group(0)))
            seen_categories.add(category)
    return hits


def is_jailbreak_text(text: str) -> bool:
    """Binary form — convenience for validators.py."""
    return bool(detect_jailbreak_patterns(text))
