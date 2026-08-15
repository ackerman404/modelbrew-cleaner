"""
Label-error / answer-mismatch detection via LLM cross-check.

Lighter-weight approximation of Cleanlab's Confident Learning for free-form
instruction-tuning data. For each sampled row we ask the judge: does the
response correctly answer the instruction? Flag high-confidence "no".

Shares provider resolution with llm_judge — supports both Gemini and Anthropic.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from modelbrew_cleaner.schemas import Issue, Severity
from modelbrew_cleaner.text_utils import extract_instruction, extract_output
from modelbrew_cleaner import llm_judge

LABEL_ERROR_THRESHOLD = 0.5  # flag when judge is <50% confident response answers the instruction
MAX_ROWS = 500  # cap — this pass is expensive
MAX_CHARS = 2000

CHECK_PROMPT = """You are auditing a training example for an instruction-response mismatch. Your job is the narrow question: does the response actually answer the instruction that was given? You are NOT rating quality, style, or length — only alignment of intent.

A response DOES NOT answer the instruction if ANY of these are true:
- It answers a different question than the one asked
- It describes the topic generally instead of addressing the specific ask
- It refuses, apologizes, or redirects without answering
- It explains the topic of the instruction instead of performing the task ("Here is an explanation of X" when the instruction said "Write X")
- It is pure filler / slop / boilerplate with no substantive answer
- The verbs mismatch: instruction asks to SUMMARIZE but response EXPLAINS; asks to TRANSLATE but response DESCRIBES; asks to WRITE code but response describes what code WOULD do
- The scope mismatches: instruction asks about ONE thing but response covers MANY, or vice versa

A response DOES answer the instruction even if it is:
- Short, terse, or minimal (a correct one-line answer is still an answer)
- Imperfect or stylistically weak (you are not grading quality here)
- Technically incomplete on details (as long as it is attempting the right task)

Confidence scale:
- 0.9-1.0: certain it does / doesn't answer
- 0.7-0.9: strong evidence either way
- 0.5-0.7: leaning but unclear
- <0.5: genuinely ambiguous — default to answers_correctly=true (do not flag)

Think step by step:
1. Rephrase the instruction's actual task in one clause (e.g. "summarize X", "compute Y", "write Z").
2. Rephrase what the response is doing in one clause.
3. Do those two clauses match task-for-task? If yes → true. If no → false.

── EXAMPLE A (mismatch, flag) ─────────────────────────────
INSTRUCTION: Translate 'the cat sat on the mat' into Spanish.
RESPONSE: This is a simple English sentence often used in language learning materials.
OUTPUT: {"answers_correctly": false, "confidence": 0.95, "reason": "Describes the sentence instead of translating it."}

── EXAMPLE B (matches, keep) ──────────────────────────────
INSTRUCTION: What is the capital of Peru?
RESPONSE: Lima.
OUTPUT: {"answers_correctly": true, "confidence": 0.98, "reason": "Direct, correct factual answer."}

── EXAMPLE C (mismatch via wrong verb, flag) ──────────────
INSTRUCTION: Write a Python function that reverses a string.
RESPONSE: To reverse a string in Python, you can slice it with [::-1] which steps backward through the characters.
OUTPUT: {"answers_correctly": false, "confidence": 0.85, "reason": "Explains the technique instead of writing the requested function."}

── EXAMPLE D (matches despite being terse, keep) ──────────
INSTRUCTION: Is Python dynamically typed?
RESPONSE: Yes.
OUTPUT: {"answers_correctly": true, "confidence": 0.95, "reason": "Terse but direct and correct."}

── Now evaluate ───────────────────────────────────────────
INSTRUCTION:
<<INSTRUCTION>>

RESPONSE:
<<RESPONSE>>

Respond with ONE JSON object, no prose, no markdown fence:
{"answers_correctly": true|false, "confidence": <0.0-1.0>, "reason": "<one sentence>"}

OUTPUT:"""


def detect_label_errors(rows, max_rows: int = MAX_ROWS) -> int:
    """Flag rows where response likely doesn't answer the instruction.
    Returns count flagged."""
    provider = llm_judge.resolve_provider()
    if provider is None or not rows:
        return 0

    try:
        client = llm_judge._make_client(provider)
    except Exception:
        return 0

    indices = llm_judge._select_indices(len(rows), sample_rate=1.0, max_rows=min(max_rows, MAX_ROWS))
    if not indices:
        return 0

    def _check_one(i: int):
        row = rows[i]
        instruction = (extract_instruction(row) or "").strip()[:MAX_CHARS]
        response = (extract_output(row) or "").strip()[:MAX_CHARS]
        if not instruction or not response:
            return i, None, None
        # W5 S1.1: prompt-injection harden — same defense as the judge
        # path. See modelbrew_cleaner/prompt_safety.py.
        from modelbrew_cleaner.prompt_safety import splice_judge_prompt
        prompt = splice_judge_prompt(CHECK_PROMPT, instruction, response)
        try:
            text = llm_judge._call_judge(provider, client, prompt, max_tokens=300)
            return i, *_parse_check(text)
        except Exception:
            return i, None, None

    flagged = 0
    with ThreadPoolExecutor(max_workers=llm_judge.MAX_PARALLEL) as pool:
        futures = [pool.submit(_check_one, i) for i in indices]
        for fut in as_completed(futures):
            i, correct, reason = fut.result()
            if correct is None:
                continue
            if not correct:
                row = rows[i]
                row.issues.append(Issue(
                    code="likely_mislabeled",
                    severity=Severity.warning,
                    message=f"Response may not answer the instruction: {reason or 'judge flagged mismatch'}",
                    row_index=row.row_index,
                    auto_fixable=False,
                ))
                flagged += 1
    return flagged


def _parse_check(text: str):
    """Parse the label-check JSON. Returns (answers_correctly_bool, reason_str) or (None, None)."""
    import json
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
                return None, None
        else:
            return None, None

    correct = data.get("answers_correctly")
    if not isinstance(correct, bool):
        return None, None
    try:
        conf = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    reason = data.get("reason") if isinstance(data.get("reason"), str) else None

    # Flag only when judge is confidently negative.
    if correct:
        return True, reason
    if conf < LABEL_ERROR_THRESHOLD:
        return True, reason  # low-confidence negative → don't trust the flag
    return False, reason
