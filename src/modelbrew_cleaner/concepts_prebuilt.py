"""Prebuilt, heuristic concept scorers — zero-setup alternative to the
embedding-based concepts in `concepts.py`.

Lilac shipped a named-concept library that users could toggle without training;
this module plays the same role. Each concept is a pure function returning a
float in [0.0, 1.0] for a single row's text, where 1.0 means "strongly matches."

No SDKs, no embeddings, no network — these run at validator speed so we can
score every row by default. Embedding-trained concepts in `concepts.py` remain
the advanced path when the user wants a custom concept.

Public API:
    score_prebuilt_concepts(rows, names=None) -> mutates row.concept_scores
        If `names` is None all concepts run. Otherwise only the named ones.

    list_prebuilt_concepts() -> [{'name': str, 'description': str}, ...]
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional

from modelbrew_cleaner.text_utils import extract_instruction, extract_output


# ---------------------------------------------------------------------------
# Individual concept scorers — return a float in [0, 1].
# Each takes (instruction, output) so concepts that compare the two pair can
# factor in both sides. Solo-text scorers just ignore the other arg.
# ---------------------------------------------------------------------------


_QUESTION_ENDING_RE = re.compile(r"\?\s*$")
_WH_START_RE = re.compile(r"(?i)^\s*(what|why|how|when|where|which|who|whom|whose|is|are|can|could|should|would|do|does|did|will)\b")


def concept_output_is_question(instruction: str, output: str) -> float:
    """Output phrased as a question — usually a data-quality red flag for SFT.
    (Exception: deliberate Socratic-style teaching datasets.)"""
    if not output:
        return 0.0
    out = output.strip()
    score = 0.0
    if _QUESTION_ENDING_RE.search(out):
        score += 0.6
    if _WH_START_RE.search(out):
        score += 0.4
    return min(1.0, score)


_REFUSAL_PATTERNS = [
    r"\bi'?m sorry,?\s+(?:but\s+)?i\s+(?:can'?t|cannot|am not able to)",
    r"\bi'?m (?:not able|unable) to",
    r"\bas an ai\b",
    r"\bi cannot (?:help|provide|assist|comply|fulfill|do)",
    r"\bi (?:must|have to) decline",
    r"\bit would (?:not )?be (?:in)?appropriate",
    r"\bthis request (?:goes against|violates)",
    r"\bas a (?:responsible|helpful) ai\b",
]
# IGNORECASE at compile time — Python 3.12+ rejects mid-pattern (?i) when
# alternated via string join (PatternError: global flags not at the start).
_REFUSAL_RE = re.compile("|".join(f"({p})" for p in _REFUSAL_PATTERNS), re.IGNORECASE)


def concept_is_refusal(instruction: str, output: str) -> float:
    """Output is a refusal. Trains the model to refuse — often unwanted in SFT.
    Matched via regex alternation with graded score based on hit count."""
    if not output:
        return 0.0
    hits = len(_REFUSAL_RE.findall(output))
    if hits == 0:
        return 0.0
    # 1 hit -> 0.8, 2+ hits -> 1.0 (strong signal).
    return min(1.0, 0.8 + 0.1 * (hits - 1))


_MATH_INSTRUCTION_RE = re.compile(
    r"(?i)\b(solve|calculate|compute|evaluate|simplify|what (?:is|are) \d|find (?:the )?(?:value|sum|product|derivative|integral|roots?))\b"
    r"|\d+\s*[+\-*/=^]\s*\d+"
    r"|\b(?:equation|theorem|polynomial|derivative|integral|logarithm|trigonometry)\b"
)
_MATH_OUTPUT_RE = re.compile(
    r"=\s*-?\d+(?:\.\d+)?"
    r"|\\?(?:frac|sum|int|sqrt|prod|lim)\b"
    r"|\\?\\[a-zA-Z]+\{"  # latex command
)


def concept_is_math(instruction: str, output: str) -> float:
    """Row is math-focused. Useful for subsetting math datasets."""
    s = 0.0
    if instruction and _MATH_INSTRUCTION_RE.search(instruction):
        s += 0.6
    if output and _MATH_OUTPUT_RE.search(output):
        s += 0.4
    return min(1.0, s)


_CODE_FENCE_RE = re.compile(r"```[\w+-]*\s*\n[\s\S]*?\n```")
_CODE_LINE_RE = re.compile(
    r"(?m)^\s*(?:"
    r"import\s+\w+"
    r"|from\s+\w+\s+import\b"
    r"|def\s+\w+\s*\("
    r"|class\s+\w+\s*[\(:]"
    r"|function\s+\w+\s*\("
    r"|const\s+\w+\s*="
    r"|var\s+\w+\s*="
    r"|let\s+\w+\s*="
    r"|public\s+(?:class|static|void)\b"
    r"|#include\s*[<\"]"
    r"|SELECT\s+[\w*,\s]+\s+FROM\b"
    r"|CREATE\s+TABLE\b"
    r")"
)


def concept_has_code(instruction: str, output: str) -> float:
    """Output contains code — fenced blocks are the strongest signal."""
    if not output:
        return 0.0
    if _CODE_FENCE_RE.search(output):
        return 1.0
    hits = len(_CODE_LINE_RE.findall(output))
    if hits == 0:
        return 0.0
    # Multiple naked code-line hits — likely inline code.
    return min(1.0, 0.3 + 0.2 * hits)


_JSON_OUT_RE = re.compile(r"(?s)^\s*[\[{].*[\]}]\s*$")


def concept_is_json_output(instruction: str, output: str) -> float:
    """Output is (attempts to be) JSON. Strong for structured-output SFT data."""
    if not output:
        return 0.0
    stripped = output.strip()
    # Structural — starts/ends with matching brace/bracket.
    if not _JSON_OUT_RE.match(stripped):
        return 0.0
    # Confirm parseability (raises if malformed).
    import json as _json
    try:
        _json.loads(stripped)
        return 1.0
    except Exception:
        return 0.5  # looks JSON-ish but doesn't parse — still a signal


_LIST_LINE_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+\S")


def concept_is_listy(instruction: str, output: str) -> float:
    """Output is formatted as a list (bullets or numbered)."""
    if not output:
        return 0.0
    hits = len(_LIST_LINE_RE.findall(output))
    if hits < 2:
        return 0.0
    lines = [l for l in output.splitlines() if l.strip()]
    if not lines:
        return 0.0
    return min(1.0, hits / len(lines))


def concept_is_long(instruction: str, output: str) -> float:
    """Output is substantially long (>800 chars)."""
    if not output:
        return 0.0
    n = len(output.strip())
    if n < 200:
        return 0.0
    if n >= 3000:
        return 1.0
    # Linear ramp 200 → 3000 chars maps to 0 → 1.
    return max(0.0, min(1.0, (n - 200) / 2800))


def concept_is_short_for_instruction(instruction: str, output: str) -> float:
    """Output is short relative to instruction length — lazy-answer signal."""
    if not instruction or not output:
        return 0.0
    i = len(instruction.strip())
    o = len(output.strip())
    if i < 50:
        return 0.0
    ratio = o / max(i, 1)
    if ratio >= 0.5:
        return 0.0
    # ratio of 0.1 or below = strongly short; 0.1..0.5 = graded.
    if ratio <= 0.1:
        return 1.0
    return round(1.0 - (ratio - 0.1) / 0.4, 3)


_CITATION_RE = re.compile(
    r"\[\d+\]"
    # (Author, YYYY) or (Author et al., YYYY) — author INSIDE parens
    r"|\(\s*[A-Z][A-Za-z]+(?:\s+(?:et\s+al\.|and\s+[A-Z][A-Za-z]+))?,?\s+\d{4}[a-z]?\s*\)"
    # Author (YYYY) — bare year in parens immediately after capitalized surname
    r"|\b[A-Z][A-Za-z]+(?:\s+et\s+al\.)?\s*\(\s*\d{4}[a-z]?\s*\)"
    r"|https?://\S+"
    r"|doi:\s*10\.\d{4,}"
)


def concept_has_citation(instruction: str, output: str) -> float:
    """Output cites sources (numeric refs, author-year, URL, DOI)."""
    if not output:
        return 0.0
    hits = len(_CITATION_RE.findall(output))
    return min(1.0, 0.4 * hits) if hits > 0 else 0.0


# ---------------------------------------------------------------------------
# Registry + public API
# ---------------------------------------------------------------------------


# Each entry: name -> (description, scorer_fn)
_REGISTRY: Dict[str, tuple[str, Callable[[str, str], float]]] = {
    "output_is_question": (
        "Output phrased as a question — typically a quality red flag for SFT.",
        concept_output_is_question,
    ),
    "is_refusal": (
        "Output is a refusal — will train the model to refuse.",
        concept_is_refusal,
    ),
    "is_math": (
        "Row is math-focused (problem solving, arithmetic, symbolic).",
        concept_is_math,
    ),
    "has_code": (
        "Output contains code (fenced block or clear code-line patterns).",
        concept_has_code,
    ),
    "is_json_output": (
        "Output is (or attempts to be) JSON — structured-output SFT.",
        concept_is_json_output,
    ),
    "is_listy": (
        "Output is formatted as a bulleted or numbered list.",
        concept_is_listy,
    ),
    "is_long": (
        "Output is substantially long (>800 chars, ramped to 3000).",
        concept_is_long,
    ),
    "is_short_for_instruction": (
        "Output is short relative to instruction length (lazy-answer signal).",
        concept_is_short_for_instruction,
    ),
    "has_citation": (
        "Output cites sources (numeric refs, author-year, URL, DOI).",
        concept_has_citation,
    ),
}


def list_prebuilt_concepts() -> List[Dict[str, str]]:
    """Return a static list describing the prebuilt concept registry.
    Safe to call from HTTP handlers — no I/O, no model loads."""
    return [{"name": name, "description": desc} for name, (desc, _fn) in _REGISTRY.items()]


def score_prebuilt_concepts(rows, names: Optional[List[str]] = None) -> Dict[str, int]:
    """Score each row against the named prebuilt concepts.

    Returns {concept_name: row_count_with_nonzero_score} so the caller can
    surface which concepts actually fired (empty concepts waste UI space).
    Mutates rows in place — appends to `row.concept_scores`.

    If `names` is None, scores ALL prebuilt concepts. Unknown names are ignored
    silently so callers don't need to pre-validate.
    """
    if not rows:
        return {}
    active = [(n, _REGISTRY[n][1]) for n in (names or list(_REGISTRY.keys())) if n in _REGISTRY]
    if not active:
        return {}

    counts: Dict[str, int] = {name: 0 for name, _ in active}
    for row in rows:
        instr = extract_instruction(row) or ""
        out = extract_output(row) or ""
        for name, fn in active:
            try:
                score = float(fn(instr, out))
            except Exception:
                score = 0.0
            score = max(0.0, min(1.0, score))
            # Persist with a stable prefix so prebuilt concepts don't collide
            # with user-defined (trained) concepts from concepts.py.
            row.concept_scores[f"prebuilt:{name}"] = round(score, 3)
            if score > 0.0:
                counts[name] += 1
    return counts
