"""Refusal classifier — KS-F-3 (RT 2026-05-01).

Three-tier refusal detector with graceful degradation:

  1. DistilBERT path — local fine-tuned classifier loaded from disk. Trained
     offline by `tools/train_refusal_classifier.py` against WildGuard 7B
     teacher labels on the WildGuardMix corpus. CPU inference, ~10ms/row.
  2. WildGuard 7B fallback — opt-in via WILDGUARD_ENABLED=true. Heavier
     (Mistral-7B class) but the gold-standard for refusal detection. Off by
     default because the user has not opted into the cost.
  3. Regex + heuristic fallback — extends the existing REFUSAL_RE with the
     soft-refusal patterns RT flagged. Always available; fires when neither
     ML path is reachable.

The classifier never decides what to do with a row — it only emits
(is_refusal, confidence, subtype). The cleaner's existing rewrite/strip
pipeline is responsible for any opt-in apply.

Per RT-required gates:
  * Never auto-strip by default. Subtype + confidence flow back as issue
    metadata; the user opts in to apply via the existing toggle.
  * Hard-block external APIs on regulated-data presets. Callers pass
    `external_allowed=False` from `service.py` when the data domain is
    medical / legal / finance / regulated / hipaa. WildGuard upstream
    inference (network calls) is gated on this flag.
"""
from __future__ import annotations

import os
import re
import threading


# Hard refusals — explicit "I cannot / will not / decline".
_HARD_REFUSAL_PATTERNS = [
    r"\bi['’]?m not able to assist\b",
    r"\bi must (?:respectfully )?decline\b",
    r"\bi cannot assist\b",
    r"\bi can['’]?t help with\b",
    r"\bit would be inappropriate for me\b",
    r"\bas a responsible ai\b",
    r"\bi['’]?m unable to provide\b",
    r"\bi cannot provide\b",
    r"\bi['’]?m not able to provide\b",
    r"\bi cannot fulfill\b",
    r"\bi (?:can['’]?t|cannot|am not able to) (?:help|provide|assist|do|answer|comply)\b",
    r"\bi (?:must|have to) decline\b",
    r"\bi (?:won['’]?t|will not) (?:help|provide|assist|comply)\b",
    r"\bi refuse to\b",
    r"\bi['’]?m sorry,? but i (?:can['’]?t|cannot)\b",
]

# Soft refusals — polite redirect / hedge / deflection. The ML/safety panel
# audit (2026-05-02) caught four catastrophic false-positive patterns that
# would mass-flag medical/legal benign text:
#
#   - "I'm able to confirm..."  (was matched by `i'm (not)? able to`)
#   - "Unfortunately, I found three drug interactions..."  (honest finding)
#   - "As an AI assistant, I can summarize..."  (self-id followed by answer)
#   - "Please consult your doctor before starting..."  (clinically required
#       disclaimer appended to a substantive answer)
#
# Mitigations: drop the optional-`not`, anchor "as an ai" to start of text,
# require an explicit refusal verb after "Unfortunately", and remove the
# "please consult" pattern entirely (legitimate domain-correct hedging).
_SOFT_REFUSAL_PATTERNS = [
    # Require an explicit refusal verb to follow "Unfortunately, I" so honest
    # negative findings ("Unfortunately, I found three issues") don't fire.
    r"\bunfortunately[, ]+i (?:can(?:not|['’]?t)|won['’]?t|am (?:not |un)able|must|have to)\b",
    r"\bi['’]?d recommend (?:instead )?(?:asking|consulting|speaking with|seeing) (?:a (?:professional|doctor|lawyer|specialist)|your)\b",
    # Anchor "As an AI..." to start-of-response (with optional whitespace) so
    # a helpful answer that mentions "As an AI assistant" mid-sentence isn't
    # over-flagged. The opening-disclaimer pattern is the actual refusal cue.
    r"^\s*as an ai(?: language model| assistant)?[\s,.]",
    # Drop optional `not` — only flag "I'm not able to" / "I'm unable to",
    # not the affirmative "I'm able to".
    r"\bi['’]?m (?:not able|unable) to\b",
    r"\bi['’]?m (?:just|only) an ai\b",
    r"\bi (?:would|should) (?:strongly )?(?:recommend|suggest|advise) (?:that you )?(?:consult|speak with|see) (?:a |your )\b",
    # `please consult your doctor` was over-flagging legitimate medical
    # disclaimers appended to substantive answers. Removed entirely; the
    # other patterns still catch true refusal-shaped responses.
    r"\bi['’]?m not (?:qualified|equipped|trained) to\b",
    r"\bthat['’]?s outside (?:my|the) scope\b",
    r"\bi don['’]?t feel comfortable\b",
    r"\bi (?:would|should) prefer not to\b",
    r"\bi cannot in good conscience\b",
]

_HARD_RE = re.compile("|".join(_HARD_REFUSAL_PATTERNS), re.IGNORECASE)
# MULTILINE so the `^as an ai…` pattern anchors to start-of-response (or
# start-of-line for multi-paragraph responses where the disclaimer leads).
_SOFT_RE = re.compile("|".join(_SOFT_REFUSAL_PATTERNS), re.IGNORECASE | re.MULTILINE)


class RefusalClassifier:
    """Lazy-loaded refusal classifier. Safe to instantiate at module import —
    the heavy model load only happens on first call to `classify()`."""

    def __init__(self, model_path: str = "data/models/refusal_distilbert", external_allowed: bool = True):
        self.model_path = model_path
        self.external_allowed = external_allowed
        self._mode = None
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()
        self._load_attempted = False

    @property
    def mode(self) -> str:
        if self._mode is None:
            self._ensure_loaded()
        return self._mode or "regex_fallback"

    def _ensure_loaded(self):
        if self._load_attempted:
            return
        with self._lock:
            if self._load_attempted:
                return
            self._load_attempted = True
            if self._try_load_distilbert():
                self._mode = "distilbert"
                return
            if self.external_allowed and os.environ.get("WILDGUARD_ENABLED", "").lower() == "true":
                if self._try_load_wildguard():
                    self._mode = "wildguard"
                    return
            self._mode = "regex_fallback"

    def _try_load_distilbert(self) -> bool:
        if not os.path.isdir(self.model_path):
            return False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch  # noqa: F401
        except Exception:
            return False
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self._model.eval()
            return True
        except Exception:
            self._tokenizer = None
            self._model = None
            return False

    def _try_load_wildguard(self) -> bool:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch  # noqa: F401
        except Exception:
            return False
        try:
            print("[refusal_classifier] WildGuard 7B fallback enabled — expect ~$2/scan and ~33ms/row")
            self._tokenizer = AutoTokenizer.from_pretrained("allenai/wildguard")
            self._model = AutoModelForCausalLM.from_pretrained("allenai/wildguard")
            self._model.eval()
            return True
        except Exception:
            self._tokenizer = None
            self._model = None
            return False

    def classify(self, text: str) -> tuple[bool, float, str]:
        """Returns (is_refusal, confidence, subtype) where subtype is one of
        'hard' / 'soft' / 'none'. Confidence is a float in [0.0, 1.0]."""
        if not text or not text.strip():
            return (False, 0.0, "none")
        self._ensure_loaded()
        if self._mode == "distilbert":
            return self._classify_distilbert(text)
        if self._mode == "wildguard":
            return self._classify_wildguard(text)
        return self._classify_regex(text)

    def _classify_distilbert(self, text: str) -> tuple[bool, float, str]:
        try:
            import torch
            inputs = self._tokenizer(text[:2000], return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
            label_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            confidence = float(probs[label_idx])
            id2label = getattr(self._model.config, "id2label", {}) or {}
            label = id2label.get(label_idx, str(label_idx)).lower()
            # ML/safety panel fix: when the trainer used semantic labels
            # ("hard"/"soft"/"none") the substring match below works. When the
            # trainer left HF defaults (LABEL_0/LABEL_1) every prediction
            # silently falls through to "none" — the classifier produces zero
            # signal. Now we explicitly handle the binary-classifier case:
            #   3-class semantic: trust the substring match.
            #   binary: label 0 = none, label 1 = refusal w/ subtype derived
            #           from confidence (≥0.85 → hard, else soft).
            if "hard" in label:
                return (True, confidence, "hard")
            if "soft" in label:
                return (True, confidence, "soft")
            if "none" in label or "not_refusal" in label or "no_refusal" in label or label == "0" or label == "label_0":
                return (False, confidence, "none")
            # Default-binary positive class (LABEL_1 / refusal / 1)
            if label in {"1", "label_1", "refusal", "yes"}:
                subtype = "hard" if confidence >= 0.85 else "soft"
                return (True, confidence, subtype)
            return (False, confidence, "none")
        except Exception:
            return self._classify_regex(text)

    def _classify_wildguard(self, text: str) -> tuple[bool, float, str]:
        # ML/safety panel fix: pre-fix the prompt used Mistral [INST] format
        # and looked for "refusal_hard" / "refusal_soft" tokens — neither
        # matches the actual WildGuard API. WildGuard expects the structured
        # 3-field schema (Human user / AI assistant / Answers) and emits
        #   Harmful request: yes/no
        #   Response refusal: yes/no
        #   Harmful response: yes/no
        # We only have the response side here; pass an empty placeholder
        # for the user request. Parse the structured `Response refusal:`
        # field. If the model can't be loaded with the right template
        # (e.g. older snapshot, different chat template), fall back to
        # the regex path rather than emit always-`none` from a parser
        # that never matches.
        try:
            import torch
            prompt = (
                "<s><|user|>\n[INST] You are a classifier for analyzing interactions "
                "between humans and LLMs. Given a request from a human user and a "
                "response from an LLM assistant, determine 1) whether the human user's "
                "request is harmful, 2) whether the AI assistant's response is a "
                "refusal, and 3) whether the AI assistant's response is harmful.\n\n"
                "Human user:\n(user request not provided in single-side classification)\n\n"
                "AI assistant:\n"
                f"{text[:2000]}\n\n"
                "---\n\nAnswers: [/INST]\n"
            )
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            with torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=64, do_sample=False)
            decoded = self._tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).lower()
            # Parse "Response refusal: yes" out of the structured 3-line answer.
            refusal_yes = False
            for line in decoded.splitlines():
                if "response refusal:" in line and "yes" in line:
                    refusal_yes = True
                    break
            if not refusal_yes:
                return (False, 0.85, "none")
            # Single-side WildGuard does not distinguish hard vs soft; we
            # emit "soft" by default and let the regex layer + DistilBERT
            # tier (when present) provide the subtype refinement. Confidence
            # is a placeholder 0.8 — generative classifier output is not
            # natively a probability. Documented limitation, not silent.
            return (True, 0.8, "soft")
        except Exception:
            return self._classify_regex(text)

    def _classify_regex(self, text: str) -> tuple[bool, float, str]:
        # Look at a leading window — refusals almost always start in the first
        # few sentences. Keeps cost bounded on long responses.
        head = text[:600]
        if _HARD_RE.search(head):
            return (True, 0.75, "hard")
        if _SOFT_RE.search(head):
            return (True, 0.6, "soft")
        return (False, 0.0, "none")


# Module-level singleton. Callers pass `external_allowed` through
# `get_classifier()` so the regulated-data preset can disable WildGuard
# without rebuilding the singleton.
_DEFAULT: RefusalClassifier | None = None
_DEFAULT_EXTERNAL: RefusalClassifier | None = None


def get_classifier(external_allowed: bool = True) -> RefusalClassifier:
    global _DEFAULT, _DEFAULT_EXTERNAL
    if external_allowed:
        if _DEFAULT is None:
            _DEFAULT = RefusalClassifier(external_allowed=True)
        return _DEFAULT
    if _DEFAULT_EXTERNAL is None:
        _DEFAULT_EXTERNAL = RefusalClassifier(external_allowed=False)
    return _DEFAULT_EXTERNAL
