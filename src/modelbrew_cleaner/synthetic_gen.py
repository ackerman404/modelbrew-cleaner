"""Synthetic gap-filler — identify underrepresented clusters and scaffold
LLM generation to fill them.

Clustering is already implemented (modelbrew_cleaner/clustering.py). This
module builds on cluster output:
  1. detect_gaps(): pure code — identifies underrepresented clusters given
     a size threshold. Returns structured GapAssessment.
  2. build_generation_prompts(): pure code — builds LLM prompts from cluster
     exemplars (few-shot). Returns prompts without calling any LLM.
  3. generate_synthetic_rows(): PAID, LLM-backed — executes the prompts,
     dedupes results against existing rows, appends synthetic rows.

F11 ships in *scaffolded* form: (1) and (2) are production-ready and tested.
(3) is a runnable stub that returns an empty list with a reason string until
the FE prompt-config UI is wired. That way we have zero risk of
users for generation runs that can't be properly configured.

Why we're cautious: synthetic-gen can go wrong loudly — generating off-distribution
slop, exact duplicates of training data, or accidentally leaking PII into the
output. Shipping the full pipeline without a FE "are you sure?" gate would be
a product mistake even if the code was bug-free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ClusterGap:
    cluster_id: int
    label: str
    current_size: int
    target_size: int
    deficit: int  # target - current (how many rows we'd want to generate)
    exemplar_row_indices: List[int] = field(default_factory=list)


@dataclass
class GapAssessment:
    """Aggregate result of gap analysis."""
    total_rows: int
    cluster_count: int
    min_share_threshold: float
    gaps: List[ClusterGap]
    total_rows_to_generate: int  # sum of gap deficits


def detect_gaps(
    rows,
    clusters,
    min_share_threshold: float = 0.05,
    exemplars_per_cluster: int = 3,
) -> GapAssessment:
    """Identify clusters whose `share` (fraction of dataset) is below
    `min_share_threshold`. Returns gap metadata — NO generation yet.

    Default threshold 0.05 = 5% — clusters with <5% of rows are considered
    underrepresented and candidates for synthetic fill.

    `rows` is used only to resolve row_indices -> positions. Caller should
    pass the same rows list that was used to produce `clusters`.
    """
    if not rows or not clusters:
        return GapAssessment(
            total_rows=len(rows), cluster_count=0,
            min_share_threshold=min_share_threshold,
            gaps=[], total_rows_to_generate=0,
        )

    # Desired target: every cluster at least as large as the threshold.
    # (A cluster that's barely above threshold doesn't get filled — we
    # only surface the clearly-underrepresented ones.)
    target_count = max(1, int(len(rows) * min_share_threshold))

    gaps: List[ClusterGap] = []
    for c in clusters:
        if c.share >= min_share_threshold:
            continue
        deficit = max(0, target_count - c.size)
        if deficit == 0:
            continue
        exemplars = list(c.representative_row_indices[:exemplars_per_cluster])
        gaps.append(ClusterGap(
            cluster_id=c.cluster_id,
            label=c.label,
            current_size=c.size,
            target_size=target_count,
            deficit=deficit,
            exemplar_row_indices=exemplars,
        ))

    # Sort by deficit desc — biggest gaps first, so UI surfaces them first.
    gaps.sort(key=lambda g: -g.deficit)

    return GapAssessment(
        total_rows=len(rows),
        cluster_count=len(clusters),
        min_share_threshold=min_share_threshold,
        gaps=gaps,
        total_rows_to_generate=sum(g.deficit for g in gaps),
    )


# ---------------------------------------------------------------------------
# Prompt building (pure code, testable)
# ---------------------------------------------------------------------------


def build_generation_prompt(
    rows,
    gap: ClusterGap,
    n_to_generate: int,
    style_hint: Optional[str] = None,
) -> str:
    """Build a few-shot prompt instructing an LLM to generate N new rows in
    the same style as the gap's exemplars. Returns the prompt string without
    calling anything.

    `rows` must contain CanonicalRow objects; exemplars are pulled via
    gap.exemplar_row_indices.
    """
    from modelbrew_cleaner.text_utils import extract_instruction, extract_output

    exemplars = []
    row_by_index = {r.row_index: r for r in rows}
    for idx in gap.exemplar_row_indices:
        row = row_by_index.get(idx)
        if row is None:
            continue
        instr = (extract_instruction(row) or "").strip()[:600]
        out = (extract_output(row) or "").strip()[:1000]
        if not instr or not out:
            continue
        exemplars.append((instr, out))

    style_block = f"Dataset theme: {style_hint}\n\n" if style_hint else ""
    label_block = f"Cluster label: {gap.label}\n"
    exemplar_block = ""
    for i, (instr, out) in enumerate(exemplars, 1):
        exemplar_block += (
            f"\n--- Example {i} ---\n"
            f"INSTRUCTION: {instr}\n"
            f"OUTPUT: {out}\n"
        )

    return (
        f"You are generating {n_to_generate} new training rows to augment an "
        f"underrepresented cluster in a supervised fine-tuning dataset.\n\n"
        f"{style_block}"
        f"{label_block}"
        f"Current cluster size: {gap.current_size}  target: {gap.target_size}\n"
        f"Examples from the cluster (use these to match style, topic, length, and register):"
        f"{exemplar_block}\n"
        f"\nGenerate {n_to_generate} NEW instruction/output pairs that are:\n"
        f"- ON-TOPIC with the examples above (same cluster)\n"
        f"- DISTINCT — not paraphrases of the examples or each other\n"
        f"- SAME STYLE AND REGISTER as the examples (tone, format, length)\n"
        f"- FREE of sycophancy, refusals, or AI-tells\n\n"
        f'Return ONLY a JSON array of objects with keys "instruction" and '
        f'"output". No prose, no code fence.'
    )


# ---------------------------------------------------------------------------
# Stubbed PAID generation entrypoint
# ---------------------------------------------------------------------------


@dataclass
class GenerationResult:
    rows_generated: int
    rows_added_after_dedup: int
    rows_rejected: int
    gaps_processed: int
    cost_credits: float
    notes: List[str] = field(default_factory=list)
    enabled: bool = False
    reason_if_disabled: str = ""


def generate_synthetic_rows(
    rows,
    clusters,
    options=None,
    progress_cb=None,
) -> GenerationResult:
    """PAID LLM-backed synthetic generation. Currently stubbed — returns
    GenerationResult(enabled=False) with an explanatory reason.

    To enable in a future session:
      1. Add ScanOptions.enable_synthetic_generation (bool)
      2. Add ScanOptions.synthetic_generation_style_hint (str, optional)
      3. Wire a FE toggle + style-hint input
      4. Add charge-path in the hosted service using
         a cost estimator
      5. Remove the early-return below and uncomment the generation block

    Rationale for shipping stubbed: see module docstring. Generation without
    a FE "are you sure?" gate + style-hint input is a product mistake.
    """
    if not getattr(options, "enable_synthetic_generation", False):
        return GenerationResult(
            rows_generated=0,
            rows_added_after_dedup=0,
            rows_rejected=0,
            gaps_processed=0,
            cost_credits=0.0,
            enabled=False,
            reason_if_disabled=(
                "Synthetic generation is scaffolded but gated. Enable "
                "ScanOptions.enable_synthetic_generation and wire a FE "
                "toggle + style-hint input to activate. See "
                "modelbrew_cleaner/synthetic_gen.py module docstring."
            ),
        )

    # When activated in the future, the flow is:
    #   assessment = detect_gaps(rows, clusters, options.min_share_threshold)
    #   for gap in assessment.gaps:
    #       n_to_gen = min(gap.deficit, options.synthetic_max_per_cluster)
    #       prompt = build_generation_prompt(rows, gap, n_to_gen, options.synthetic_generation_style_hint)
    #       candidates = _call_llm(prompt)
    #       deduped = _dedup_against_existing(candidates, rows)
    #       rows.extend(deduped)
    #
    # Until that block is wired + tested live, we refuse to run.
    return GenerationResult(
        rows_generated=0,
        rows_added_after_dedup=0,
        rows_rejected=0,
        gaps_processed=0,
        cost_credits=0.0,
        enabled=False,
        reason_if_disabled="Generation block is unreachable until FE wire-up completes.",
    )
