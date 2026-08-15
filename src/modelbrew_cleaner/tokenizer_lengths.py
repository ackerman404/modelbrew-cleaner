"""Token-based length metrics for preference-pair cleaning.

SimPO trains on length-normalized log-prob — the load-bearing dimension is
*tokens in the target tokenizer*, not characters. Char-based length metrics
silently mis-measure on tokenizer-divergent text (CJK, code, technical jargon)
and let length-gaming flags fire on rows that aren't actually length-gamed
under the trainer's tokenizer.

This module:
  - lazy-loads HuggingFace tokenizers and caches them per model id (LRU
    bounded — see _MAX_TOKENIZER_CACHE)
  - falls back to char counts when `transformers` isn't installed (e.g. on the
    web-only container) or when the tokenizer is HF-gated and no HF_TOKEN is
    set — caller is told which mode is in effect via a `mode` field returned
    alongside counts
  - defaults to Mistral-7B-Instruct-v0.3 (an ungated SimPO base from the
    paper). Switched away from Llama-3.1-8B-Instruct because that tokenizer
    is HF-gated and silently degrades to chars on Modal containers without
    HF_TOKEN (SimPO-reviewer + FT-reviewer convergent finding 2026-04-30 PM3).
  - validates `model_id` against the HF repo-id regex; arbitrary attacker
    strings can't trigger out-of-band downloads or path traversal
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any, List, Optional, Tuple

DEFAULT_TOKENIZER_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

# Bound the cache so a customer cycling through 100 different base_model
# strings can't grow our memory footprint without limit (RT2 finding 2026-04-30
# PM3). Tokenizers are ~5-30MB each so 8 is a safe ceiling on a Modal
# cleaner container.
_MAX_TOKENIZER_CACHE = 8

# Same regex the route validates against — defense in depth so anyone calling
# the module directly (tests, internal jobs) gets the same protection.
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}/[A-Za-z0-9_.-]{1,96}$")


# OrderedDict so we can move-to-end on access for true LRU semantics.
_TOKENIZER_CACHE: "OrderedDict[str, Tuple[Any, str]]" = OrderedDict()


def _load_tokenizer(model_id: str) -> Tuple[Any, str]:
    """Return (tokenizer, mode). mode is "tokens" if the tokenizer loaded, or
    "chars_fallback_*" if we're falling back. Failures are cached so we don't
    retry on every call within a scan.

    Bounded LRU: above _MAX_TOKENIZER_CACHE entries we evict the least-recently
    used item.
    """
    # Defense-in-depth: even if the route validation is bypassed (internal
    # callers, test misuse), refuse non-conforming model ids.
    if not _HF_REPO_ID_RE.match(model_id):
        return None, "chars_fallback_invalid_model_id"

    if model_id in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE.move_to_end(model_id)
        return _TOKENIZER_CACHE[model_id]
    try:
        from transformers import AutoTokenizer
    except ImportError:
        _put_cache(model_id, (None, "chars_fallback_no_transformers"))
        return _TOKENIZER_CACHE[model_id]
    try:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        _put_cache(model_id, (tok, "tokens_pre_template"))
        return _TOKENIZER_CACHE[model_id]
    except Exception as exc:  # noqa: BLE001 — gated network/auth/file errors
        _put_cache(model_id, (None, f"chars_fallback_load_failed: {type(exc).__name__}"))
        return _TOKENIZER_CACHE[model_id]


def _put_cache(model_id: str, value: Tuple[Any, str]) -> None:
    """Insert with LRU eviction."""
    _TOKENIZER_CACHE[model_id] = value
    _TOKENIZER_CACHE.move_to_end(model_id)
    while len(_TOKENIZER_CACHE) > _MAX_TOKENIZER_CACHE:
        _TOKENIZER_CACHE.popitem(last=False)


def count_tokens(text: str, base_model: Optional[str] = None) -> Tuple[int, str]:
    """Return (count, mode). mode tells the caller whether the count is in
    target-tokenizer units or chars-fallback units.

    Note: mode `tokens_pre_template` means raw-string tokenization (no chat
    template applied). The TRL trainer adds BOS / role headers via the chat
    template, so cleaner counts will differ from trainer counts by a small
    constant per turn — surfaced explicitly so callers don't infer false
    parity (FT reviewer 2026-04-30 PM3).
    """
    if not text:
        return 0, "tokens_pre_template"
    model_id = base_model or DEFAULT_TOKENIZER_MODEL
    tok, mode = _load_tokenizer(model_id)
    if tok is None:
        return len(text), mode
    try:
        ids = tok.encode(text, add_special_tokens=False)
        return len(ids), mode
    except Exception as exc:  # noqa: BLE001
        return len(text), f"chars_fallback_encode_failed: {type(exc).__name__}"


def count_tokens_batch(texts: List[str], base_model: Optional[str] = None) -> Tuple[List[int], str]:
    """Batch variant. Returns (counts, mode). One mode covers the whole batch
    because it reflects the tokenizer's loadability, not per-text behaviour."""
    if not texts:
        return [], "tokens_pre_template"
    model_id = base_model or DEFAULT_TOKENIZER_MODEL
    tok, mode = _load_tokenizer(model_id)
    if tok is None:
        return [len(t or "") for t in texts], mode
    try:
        # Some tokenizers return a BatchEncoding; reading input_ids is fastest.
        encoded = tok(texts, add_special_tokens=False)
        ids_lists = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
        return [len(ids) for ids in ids_lists], mode
    except Exception as exc:  # noqa: BLE001
        return [len(t or "") for t in texts], f"chars_fallback_encode_failed: {type(exc).__name__}"


def reset_cache() -> None:
    """Test hook — clear the cached tokenizers between unit tests."""
    _TOKENIZER_CACHE.clear()
