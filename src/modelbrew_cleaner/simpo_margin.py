"""SimPO margin-in-nats detector.

The quantity SimPO actually trains on is the **length-normalized log-probability
margin** between chosen and rejected, computed in the trainer's tokenizer space:

    margin_i = (1/|chosen|) Σ_t  log π(chosen_t  | x, chosen_<t)
            -  (1/|rejected|) Σ_t log π(rejected_t | x, rejected_<t)

Units are nats per token. Pairs with `margin > γ / β` are γ-feasible (the
SimPO paper's reward target threshold; pairs below this contribute zero or
inverted gradient under the chosen β / γ hyperparameters). See arXiv 2405.14734
§3.2 and the original SimPO repo Issue #50 for hyperparameter recommendations.

This module:
  - is gated behind `ScanOptions.enable_simpo_margin_check` (paid tier only;
    GPU time is metered separately from the row-judge pass)
  - returns a histogram + γ-feasibility advisory at common (β, γ) settings
  - degrades gracefully when torch / transformers / a CUDA device aren't
    available — caller sees an explicit `skip_reason` instead of a silent
    no-op (RT1 finding 2026-04-30 PM3)

Memory budget: 7B in 4-bit (bitsandbytes) is ~4.5GB and fits on T4/L4. Larger
bases require a bigger box and surface OOM as a skip reason rather than a
crash.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FuturesTimeout
from typing import Any, Dict, List, Optional, Tuple

# Per-pair forward-pass timeout. A single degenerate input (pathologically long
# sequence, a base model that wedges on certain tokens) can hang one model(...)
# forward indefinitely; the only other guard is the whole-job wall-clock cap in
# service.py, which charges the user for zero work when it fires. 30s is ample
# for a 7B 4-bit forward on a ~2k-token pair on T4/L4 — anything longer means
# the pair is degenerate. Timed-out pairs are skipped and counted separately so
# the caller can tell them apart from other skips. Mirrors the per-pair guard
# in preference_pairs._POLARITY_PER_PAIR_TIMEOUT_S.
_PER_PAIR_TIMEOUT_S = int(os.environ.get("CLEANER_SIMPO_PER_PAIR_TIMEOUT_S", "30"))

# Common SimPO hyperparameter pairs. The advisory reports γ-feasibility at
# both — paper §5.2 uses β=2.5, γ=1.6 for Llama-3-8B-Instruct; β=10, γ=5 is
# the more aggressive setting from Issue #50 for stronger preference shaping.
DEFAULT_BETA_GAMMA: List[Tuple[float, float]] = [(2.5, 1.6), (10.0, 5.0)]

# Histogram bin edges in nats-per-token. Wider on the negatives so we can see
# inverted pairs distinctly from "near-zero gradient" pairs.
_HIST_BINS: List[float] = [-5.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 5.0]

# Bounded LRU cache for {model_id: (model, tokenizer)} so a Modal container
# serving multiple scans doesn't reload the 7B base every time. maxsize=1 is
# the right bound on a single-GPU container — two distinct base models in 4-bit
# (~4.5GB each) fit, but three OOM the third load on a 24GB GPU (RT2 + FT
# convergent finding 2026-04-30 PM3). Eviction explicitly frees GPU memory.
import re as _re
from collections import OrderedDict as _OrderedDict

_MAX_MODEL_CACHE = 1
_MODEL_CACHE: "_OrderedDict[str, Tuple[Any, Any]]" = _OrderedDict()

# Same regex the route validates against — defense in depth.
_HF_REPO_ID_RE = _re.compile(r"^[A-Za-z0-9_.-]{1,96}/[A-Za-z0-9_.-]{1,96}$")


def _evict_model(model) -> None:
    """Best-effort GPU memory release for an evicted cached model."""
    try:
        del model
    except Exception:
        pass
    try:
        import gc
        gc.collect()
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass


def _put_model_cache(model_id: str, model, tokenizer) -> None:
    """Insert with LRU eviction. Frees GPU memory of the evicted entry."""
    _MODEL_CACHE[model_id] = (model, tokenizer)
    _MODEL_CACHE.move_to_end(model_id)
    while len(_MODEL_CACHE) > _MAX_MODEL_CACHE:
        _, (evicted_model, _evicted_tok) = _MODEL_CACHE.popitem(last=False)
        _evict_model(evicted_model)


def reset_model_cache() -> None:
    """Test hook — drop cached models. Call between tests that mock the model
    loader, otherwise a stale cache entry will mask the mock."""
    while _MODEL_CACHE:
        _, (m, _t) = _MODEL_CACHE.popitem(last=False)
        _evict_model(m)
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass


def _compute_pair_margin(model, tokenizer, prompt: str, chosen: str, rejected: str, max_seq_len: int) -> Optional[float]:
    """Return per-token log-prob margin for a single pair, or None if either
    side won't fit / produces no response tokens.

    The quantity is computed exactly as SimPO does: average log π over the
    response tokens, conditioned on the prompt.

    Tokenization safety: prompt and response are tokenized SEPARATELY, then
    concatenated at the input-id level. Joint `tokenizer.encode(prompt +
    response)` would let BPE merges cross the prompt/response boundary,
    silently shifting which tokens we score — a SimPO-correctness bug.
    """
    import torch

    def _logp(prompt_text: str, response_text: str) -> Optional[float]:
        # Separate tokenization avoids boundary-merge bugs (BPE / sentencepiece
        # may merge the last prompt char with the first response char if encoded
        # jointly).
        # add_special_tokens=True on the prompt-only side mirrors TRL's
        # CPOTrainer convention — prompts are encoded with the model's BOS
        # token; response continuations are NOT (they're conditional on the
        # prompt prefix and adding BOS would shift the first-token
        # distribution). The bias was previously identical on both sides and
        # cancelled in the margin, but TRL-parity matters for absolute
        # log-probs and downstream consumers (SimPO reviewer 2026-04-30 PM3).
        prompt_ids = tokenizer.encode(prompt_text or "", add_special_tokens=True)
        response_ids = tokenizer.encode(response_text or "", add_special_tokens=False)
        if not response_ids:
            return None
        # If the joined sequence exceeds max_seq_len, truncate from the LEFT
        # of the prompt — SimPO's signal is on response tokens, leading
        # context can be dropped. If the response alone exceeds max_seq_len,
        # we refuse to score (truncating the response itself biases the
        # margin in unpredictable ways).
        if len(response_ids) >= max_seq_len:
            return None
        if len(prompt_ids) + len(response_ids) > max_seq_len:
            keep_prompt = max_seq_len - len(response_ids)
            prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []
        prompt_len = len(prompt_ids)
        response_len = len(response_ids)
        full_ids = prompt_ids + response_ids
        if response_len <= 0:
            return None

        device = next(model.parameters()).device
        input_ids = torch.tensor([full_ids], device=device)
        with torch.no_grad():
            out = model(input_ids)
        # logits[t-1] predicts token at position t. For response tokens at
        # positions [prompt_len, prompt_len + response_len), we want logits
        # at positions [prompt_len-1, prompt_len + response_len - 1). When
        # prompt_len == 0 (no prompt), the very first token is unconditional
        # and has no logit — we can only score positions 1..end.
        if prompt_len == 0:
            logits = out.logits[0, :-1]              # shape (response_len-1, vocab)
            target = input_ids[0, 1:]                # shape (response_len-1,)
            scored_len = response_len - 1
        else:
            logits = out.logits[0, prompt_len - 1:-1]  # shape (response_len, vocab)
            target = input_ids[0, prompt_len:]         # shape (response_len,)
            scored_len = response_len
        if scored_len <= 0:
            return None
        log_probs = torch.log_softmax(logits, dim=-1)
        token_logp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        # Length-normalized: average per response token, in nats.
        return float(token_logp.mean().item())

    chosen_logp = _logp(prompt, chosen)
    rejected_logp = _logp(prompt, rejected)
    if chosen_logp is None or rejected_logp is None:
        return None
    return chosen_logp - rejected_logp


def _histogram(values: List[float]) -> List[Dict[str, Any]]:
    """Bucket values into _HIST_BINS edges. Returns [{lo, hi, count}, ...].

    Includes explicit underflow (-inf, _HIST_BINS[0]) and overflow
    [_HIST_BINS[-1], +inf) buckets so that "very negative" margins do not
    get conflated with the first interior bucket. lo=None marks the underflow
    bucket and hi=None marks the overflow bucket — JSON-friendly sentinels.
    """
    interior = [0] * (len(_HIST_BINS) - 1)
    underflow = 0
    overflow = 0
    for v in values:
        if v < _HIST_BINS[0]:
            underflow += 1
            continue
        if v >= _HIST_BINS[-1]:
            overflow += 1
            continue
        for i in range(len(_HIST_BINS) - 1):
            if _HIST_BINS[i] <= v < _HIST_BINS[i + 1]:
                interior[i] += 1
                break
    out: List[Dict[str, Any]] = [{"lo": None, "hi": _HIST_BINS[0], "count": underflow}]
    out.extend(
        {"lo": _HIST_BINS[i], "hi": _HIST_BINS[i + 1], "count": interior[i]}
        for i in range(len(interior))
    )
    out.append({"lo": _HIST_BINS[-1], "hi": None, "count": overflow})
    return out


def _gamma_feasibility(margins: List[float], beta_gamma: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
    """For each (β, γ), report % of pairs with margin > γ/β."""
    n = len(margins)
    out = []
    for beta, gamma in beta_gamma:
        threshold = gamma / max(beta, 1e-9)
        feasible = sum(1 for m in margins if m > threshold)
        share = feasible / n if n else 0.0
        out.append({
            "beta": beta,
            "gamma": gamma,
            "threshold_nats_per_token": round(threshold, 3),
            "feasible_pair_count": feasible,
            "feasible_share": round(share, 3),
        })
    return out


def compute_simpo_margins(
    pairs: List[Dict[str, str]],
    base_model: str,
    max_pairs: int = 200,
    max_seq_len: int = 2048,
    load_in_4bit: bool = True,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute SimPO length-normalized log-prob margins on a sample of pairs.

    Returns:
        {
            "computed": bool,
            "skip_reason": str | None,
            "base_model": str,
            "sampled_pair_count": int,
            "margins": [float, ...],          # nats per token, may include None placeholders
            "margin_mean": float,
            "margin_median": float,
            "margin_p10": float,
            "margin_p90": float,
            "histogram": [{lo, hi, count}, ...],
            "gamma_feasibility": [{beta, gamma, threshold, feasible_pair_count, feasible_share}, ...],
            "margin_failed_count": int,       # pairs skipped (unscoreable)
            "margin_timeout_count": int,      # pairs skipped because the forward pass timed out
        }

    On any unrecoverable failure (no CUDA, OOM, missing dep), returns
    {"computed": False, "skip_reason": "<tag>"} so the caller can surface it
    in _silent_skip_summary instead of pretending the data was margin-checked.
    """
    base_result: Dict[str, Any] = {
        "computed": False,
        "skip_reason": None,
        "base_model": base_model,
        "sampled_pair_count": 0,
        "margins": [],
        "margin_mean": None,
        "margin_median": None,
        "margin_p10": None,
        "margin_p90": None,
        "histogram": [],
        "gamma_feasibility": [],
    }

    if not pairs:
        base_result["skip_reason"] = "no_pairs"
        return base_result

    try:
        import torch
    except ImportError:
        base_result["skip_reason"] = "torch_not_installed"
        return base_result
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        base_result["skip_reason"] = "transformers_not_installed"
        return base_result

    has_cuda = torch.cuda.is_available()
    if not has_cuda:
        # SimPO margin on CPU is technically possible but a 7B forward pass
        # on a 200-pair sample takes hours; treat "no GPU" as a skip rather
        # than letting customers wait silently.
        base_result["skip_reason"] = "no_cuda_device"
        return base_result

    # Deterministic sample so re-runs match
    import random
    if len(pairs) > max_pairs:
        rng = random.Random(42)
        sampled_indices = sorted(rng.sample(range(len(pairs)), max_pairs))
    else:
        sampled_indices = list(range(len(pairs)))
    sampled = [pairs[i] for i in sampled_indices]

    # Allowlist defense in depth — the route validates this too, but reject
    # malformed model ids here so test harnesses and internal callers don't
    # bypass the guard (RT2 finding 2026-04-30 PM3).
    if not _HF_REPO_ID_RE.match(base_model or ""):
        base_result["skip_reason"] = "invalid_base_model_id"
        return base_result

    # Load model + tokenizer (LRU-cached at module level, maxsize=1, so back-
    # to-back scans on the same base reuse the load while a base-model swap
    # explicitly evicts the prior weights from GPU). 4-bit via bitsandbytes
    # when available; falls back to fp16/bf16 on hardware-capable boxes.
    cached = _MODEL_CACHE.get(base_model)
    if cached is not None:
        _MODEL_CACHE.move_to_end(base_model)  # mark as MRU
        model, tokenizer = cached
        # Idempotent pad_token guard — if a future caller installed a fresh
        # tokenizer object into the cache without pad_token, fix it on the
        # cache-hit path too (FT reviewer 2026-04-30 PM3).
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = getattr(tokenizer, "eos_token", None)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        except Exception as exc:  # noqa: BLE001 — auth, network, missing files all surface here
            base_result["skip_reason"] = f"tokenizer_load_failed: {type(exc).__name__}"
            return base_result
        # TRL/SimPO trainers convention: pad to eos when no pad_token is set.
        # Mirroring the trainer's tokenizer state guarantees scan-time and
        # train-time agree on what counts as a real token versus padding.
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = getattr(tokenizer, "eos_token", None)

        # Compute dtype: bf16 on Ampere+ / Hopper / RDNA3 where it's faster
        # and more stable than fp16; fp16 elsewhere.
        try:
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            compute_dtype = torch.float16

        model = None
        try:
            if load_in_4bit:
                try:
                    from transformers import BitsAndBytesConfig
                    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype)
                    model = AutoModelForCausalLM.from_pretrained(
                        base_model, quantization_config=bnb, device_map="auto"
                    )
                except Exception:
                    # bitsandbytes path failed (cu version, missing lib) — fall
                    # through to plain compute_dtype below.
                    model = None
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    base_model, torch_dtype=compute_dtype, device_map="auto"
                )
            model.eval()
        except Exception as exc:  # noqa: BLE001
            base_result["skip_reason"] = f"model_load_failed: {type(exc).__name__}"
            return base_result
        _put_model_cache(base_model, model, tokenizer)

    margins: List[float] = []
    valid_count = 0
    failed_count = 0
    timeout_count = 0
    # Each pair's forward runs on its own single-worker pool so
    # fut.result(timeout=...) can fire if one model(...) call wedges. A fresh
    # pool per pair (rather than one shared worker) matters: a torch forward
    # can't be killed, so a wedged thread would otherwise block every
    # subsequent pair behind it — one degenerate input would time out the
    # whole sample. We abandon the wedged thread (shutdown(wait=False)) and
    # move on. We do NOT parallelize across pairs — a 7B forward already
    # saturates the GPU.
    try:
        for k, p in enumerate(sampled):
            prompt = p.get("prompt") or ""
            chosen = p.get("chosen") or ""
            rejected = p.get("rejected") or ""
            if not chosen or not rejected:
                failed_count += 1
                continue
            pool = ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(
                _compute_pair_margin, model, tokenizer, prompt, chosen, rejected, max_seq_len
            )
            try:
                m = fut.result(timeout=_PER_PAIR_TIMEOUT_S)
            except _FuturesTimeout:
                # Degenerate pair wedged the forward. Skip it and count it
                # separately so the caller sees timeouts distinctly from other
                # unscoreable pairs — never produce a misleading margin value.
                fut.cancel()
                timeout_count += 1
                continue
            except Exception:
                m = None
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            if m is None:
                failed_count += 1
                continue
            margins.append(m)
            valid_count += 1
            if progress_cb and (k % 10 == 0 or k == len(sampled) - 1):
                try:
                    progress_cb(
                        f"Computed SimPO margin on {valid_count:,} of {len(sampled):,} pairs…",
                        int((k + 1) / max(len(sampled), 1) * 100),
                    )
                except Exception:
                    pass
    finally:
        # Don't drop the cached model — back-to-back scans on the same
        # container should reuse it. Just clear stale activation tensors.
        try:
            import torch as _torch
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        except Exception:
            pass

    if not margins:
        base_result["skip_reason"] = "no_valid_pair_margins"
        base_result["sampled_pair_count"] = len(sampled)
        base_result["margin_failed_count"] = failed_count
        base_result["margin_timeout_count"] = timeout_count
        return base_result

    # Stats
    margins_sorted = sorted(margins)
    n = len(margins_sorted)
    mean = sum(margins_sorted) / n
    median = margins_sorted[n // 2] if n % 2 == 1 else (margins_sorted[n // 2 - 1] + margins_sorted[n // 2]) / 2
    p10 = margins_sorted[max(0, int(0.1 * n) - 1)]
    p90 = margins_sorted[min(n - 1, int(0.9 * n))]

    base_result.update({
        "computed": True,
        "skip_reason": None,
        "sampled_pair_count": len(sampled),
        "margins": [round(m, 4) for m in margins],
        "margin_mean": round(mean, 4),
        "margin_median": round(median, 4),
        "margin_p10": round(p10, 4),
        "margin_p90": round(p90, 4),
        "margin_failed_count": failed_count,
        "margin_timeout_count": timeout_count,
        "histogram": _histogram(margins),
        "gamma_feasibility": _gamma_feasibility(margins, DEFAULT_BETA_GAMMA),
    })
    return base_result


def gamma_advisory(margin_report: Dict[str, Any]) -> Optional[str]:
    """Produce a one-line user-facing string summarising γ-feasibility.

    Returns None if the report didn't compute. The advisory follows
    ENGINEERING_PLAN §1.5: report % feasible at common (β, γ) and recommend a
    setting for this dataset.
    """
    if not margin_report.get("computed"):
        return None
    feasibility = margin_report.get("gamma_feasibility") or []
    if not feasibility:
        return None
    parts = []
    best = None
    for f in feasibility:
        share_pct = int(round(f["feasible_share"] * 100))
        parts.append(f"β={f['beta']} γ={f['gamma']} → {share_pct}% feasible")
        if best is None or f["feasible_share"] > best["feasible_share"]:
            best = f
    rec_share = int(round(best["feasible_share"] * 100)) if best else 0
    rec = (
        f"Recommended β={best['beta']} γ={best['gamma']} ({rec_share}% feasible)"
        if best and best["feasible_share"] >= 0.5
        else "No recommended (β, γ) — fewer than 50% of pairs are feasible at the standard settings; consider lowering β or filtering low-margin pairs."
    )
    median = margin_report.get("margin_median")
    median_str = f"median margin {median:.3f} nats/tok" if median is not None and not math.isnan(median) else ""
    return " | ".join(p for p in [median_str, "; ".join(parts), rec] if p)
