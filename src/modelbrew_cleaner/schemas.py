from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from typing import Any, Dict, List, Literal, Optional


class SourceFormat(str, Enum):
    jsonl = "jsonl"
    json = "json"
    csv = "csv"


class TaskType(str, Enum):
    chat = "chat"
    prompt_completion = "prompt_completion"
    instruction = "instruction"
    preference_pair = "preference_pair"
    unknown = "unknown"


class Severity(str, Enum):
    critical = "critical"
    warning = "warning"
    suggestion = "suggestion"


class TargetProfile(str, Enum):
    modelbrew = "modelbrew"
    openai_chat = "openai_chat"
    azure_openai_chat = "azure_openai_chat"
    prompt_completion = "prompt_completion"
    alpaca = "alpaca"
    hf_messages = "hf_messages"
    hf_text = "hf_text"
    # Preserves preference-pair shape on export. Tester P0 (2026-05-05):
    # uploading a {prompt, chosen, rejected} dataset and clicking Optimize
    # was returning {instruction, output} — chosen flattened, rejected
    # dropped. Every other profile collapses pairs because the trainers
    # they target are SFT-shape. This profile emits {prompt, chosen,
    # rejected} JSONL ready for SimPO/DPO consumers.
    preference_pair = "preference_pair"


class Role(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"
    tool = "tool"


CONTEXT_WINDOWS = {
    "modelbrew": 4096,
    "openai_chat": 16385,
    "azure_openai_chat": 16385,
    "prompt_completion": 4096,
    "alpaca": 4096,
    "hf_messages": 4096,
    "hf_text": 4096,
}

# ModelBrew training pipeline hard limits (character-based, not token-based)
MODELBREW_INSTRUCTION_MAX_CHARS = 4096
MODELBREW_OUTPUT_MAX_CHARS = 8192
MODELBREW_MAX_ROWS = 50000
MODELBREW_MIN_ROWS_WARNING = 20


class Message(BaseModel):
    role: str
    content: str


class Issue(BaseModel):
    code: str
    severity: Severity
    message: str
    row_index: int
    field: Optional[str] = None
    auto_fixable: bool = False
    suggested_fix: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CanonicalRow(BaseModel):
    id: str
    row_index: int
    source_format: SourceFormat
    task_type: TaskType
    raw: Dict[str, Any] | str
    # Wave 2 S1 Phase 0 (B7+B8): immutable-input pattern. `raw` is the
    # original upload payload; `_apply_text_transform` writes its output to
    # `raw_processed` so re-running autofix on a cleaned row reads back the
    # same input it saw the first time (idempotency) and the original raw
    # payload is never destroyed (no path back from a destructive transform).
    raw_processed: Optional[Dict[str, Any] | str] = None
    messages: Optional[List[Message]] = None
    prompt: Optional[str] = None
    completion: Optional[str] = None
    instruction: Optional[str] = None
    input: Optional[str] = None
    output: Optional[str] = None
    text: Optional[str] = None
    # Preference-pair (DPO / SimPO) shape — populated when task_type is
    # preference_pair. Stored as flat strings; the recogniser in
    # preference_pairs._extract_pair_fields handles 6 key variants
    # (chosen/rejected, preferred/dispreferred, win/lose, etc.) so a
    # non-canonical column name still ends up here.
    chosen: Optional[str] = None
    rejected: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    token_estimate: Optional[int] = None
    issues: List[Issue] = Field(default_factory=list)
    cleaned: bool = False
    quality_score: Optional[int] = None
    # Advanced scoring (optional — populated when corresponding flag enabled)
    judge_score: Optional[float] = None
    judge_reason: Optional[str] = None
    judge_issues: List[str] = Field(default_factory=list)
    judge_axes: Optional[Dict[str, int]] = None  # 4-axis: {"A", "B", "C", "D"} OR 14-dim: {"accuracy", "coherence", ...}
    judge_rubric: Optional[str] = None  # "4axis" | "14dim" — tags which rubric produced judge_axes
    judge_defect_category: Optional[str] = None  # sycophancy|filler|structure|off_topic|factual_error|truncation|mixed|none
    judge_confidence: Optional[str] = None  # high|medium|low — gates factual_error and signals unfamiliar-domain scoring
    # Phase 5: reference-based G-Eval (Liu 2023). Populated on rows that have a
    # reference_output AND the G-Eval pass is enabled; independent of judge_score
    # so both can coexist in the UI.
    reference_output: Optional[str] = None  # gold answer uploaded by user (optional column)
    geval_score: Optional[float] = None  # logprob-weighted 1-10 aggregate (reference-based)
    geval_reason: Optional[str] = None  # one-sentence rationale from the judge
    toxicity_score: Optional[float] = None
    concept_scores: Dict[str, float] = Field(default_factory=dict)
    cluster_id: Optional[int] = None


class TokenStats(BaseModel):
    min: int = 0
    max: int = 0
    mean: float = 0.0
    median: float = 0.0
    p5: int = 0
    p95: int = 0


class Cluster(BaseModel):
    cluster_id: int
    size: int
    label: str
    representative_row_indices: List[int] = Field(default_factory=list)
    share: float = 0.0


class ScanSummary(BaseModel):
    row_count: int
    critical_count: int  # total critical issues (can exceed row_count)
    critical_row_count: int = 0  # distinct rows with at least one critical issue
    warning_count: int
    suggestion_count: int
    duplicate_count: int
    pii_count: int
    slop_percentage: float = 0.0
    auto_fixable_count: int = 0
    score: int
    # B1 (KS-C-1): structural score from issues whose codes do NOT come from
    # the advanced/AI pass. Used as a floor on `score` so an opt-in advanced
    # pass can drop the readiness verdict but never make the headline score
    # lower than what the basic scan would have produced.
    basic_score: int = 0
    format_score: int = 100
    dedup_score: int = 100
    quality_score: int = 100
    safety_score: int = 100
    consistency_score: int = 100
    token_stats: Optional[TokenStats] = None
    readiness: str = "ready"
    needs_review_count: int = 0
    slices: List[Dict[str, Any]] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    detected_format: SourceFormat
    detected_task_type: TaskType
    target_profile: TargetProfile
    # Advanced analytics (populated when enabled in ScanOptions)
    semantic_duplicate_count: int = 0
    toxicity_flagged_count: int = 0
    # KS-F-2 (RT 2026-05-01): truth-in-advertising for the safety_score
    # badge. When toxicity_ml is disabled, safety_score is computed from PII
    # alone — but the UI rendered "100/100 ✓" which implies a thorough safety
    # pass ran. This flag tells the UI to render "Toxicity not scanned" when
    # False. Defaults False so legacy responses (pre-fix) render the warning.
    toxicity_checked: bool = False
    # judge_low_count is the count of LOW-scored rows AMONG SCORED ROWS
    # (not "low rows overall") — paired with judge_scored_count below so the
    # UI can render it as "18 low of 87 scored", not "18 of 1500".
    judge_low_count: int = 0
    judge_mean_score: Optional[float] = None
    # Bug #15 (2026-04-30): the LLM judge can score only a fraction of rows
    # when the 5-min wall-clock budget is hit. Surface coverage so the dashboard
    # never implies the whole dataset was judged at the displayed mean.
    judge_scored_count: int = 0     # rows where judge_score is not None
    judge_skipped_count: int = 0    # rows expected to be scored but ended up None
    judge_budget_hit: bool = False  # True if the judge phase exited on the time cap
    label_error_count: int = 0
    # 2026-04-24 — surface the flagship-batch rollups so silent-running modules
    # (weak supervision / DPO / tool-call validation) can't hide their findings
    # inside the generic critical/warning tallies.
    weak_supervision_count: int = 0
    dpo_issue_count: int = 0
    tool_call_issue_count: int = 0
    # KS-F-3 (RT 2026-05-01): refusal classifier rollups so the UI can render
    # "N hard refusals, M soft refusals" without scanning every row's issues.
    # `refusal_classifier_mode` indicates which tier ran — distilbert / wildguard /
    # regex_fallback — so the UI can disclose detection quality. The
    # `refusal_safety_mode_locked` flag fires for regulated-data presets
    # (medical / legal / finance / hipaa); the frontend uses it to disable the
    # auto-strip toggle and surface the HIPAA banner.
    refusal_count_hard: int = 0
    refusal_count_soft: int = 0
    refusal_classifier_mode: str = "regex_fallback"
    refusal_safety_mode_locked: bool = False
    rewritten_count: int = 0
    rewrite_score_before: Optional[int] = None
    rewrite_score_after: Optional[int] = None
    rewrite_skipped_unfixable: int = 0  # judge flagged factual_error / truncation / off_topic — not auto-fixable
    judge_defect_breakdown: Dict[str, int] = Field(default_factory=dict)  # category -> count (only low-scored rows)
    # Phase 5: reference-based G-Eval roll-up
    geval_scored_count: int = 0
    geval_mean_score: Optional[float] = None
    clusters: List[Cluster] = Field(default_factory=list)
    # Phase 2 Task 2.5: preference-pair shape detection + method recommendation.
    # When the cleaner sees pair-shaped data (chosen/rejected, preferred/dispreferred,
    # win/lose, ...), it surfaces the format here AND the recommended trainer
    # method so the train page can render the method selector without a second
    # API call. None means SFT-shape (no pair shape detected) — in which case
    # the train page hides the method dropdown. Today the recommender always
    # emits "simpo" for pair-shape data; the schema reflects that. Switching to
    # margin-distribution-driven recommendations (which would also emit "dpo")
    # is in the SimPO Phase 3 plan but not yet shipped (RT panel 2026-05-05 P1).
    preference_pair_format: Optional[str] = None  # "openai_chosen_rejected" | "trl_messages" | None
    recommended_method: Optional[Literal["simpo"]] = None


class ScanOptions(BaseModel):
    enable_semantic_dedup: bool = False
    enable_toxicity_ml: bool = False
    enable_llm_judge: bool = False
    enable_clustering: bool = False
    enable_label_errors: bool = False
    enable_llm_rewrite: bool = False  # auto-rewrite low-scored rows (needs judge enabled)
    semantic_dedup_threshold: float = 0.97
    judge_sample_rate: float = 1.0  # 1.0 = score every row; <1 = sample
    judge_max_rows: int = 2000
    cluster_count: int = 0  # 0 = auto (sqrt(n))
    rewrite_max_rows: int = 500
    # Phase 5: reference-based G-Eval. enable_geval toggles the pass;
    # reference_column is an optional user-provided column name so rows
    # with custom schemas (e.g. "gold", "expected") still pick up references.
    enable_geval: bool = False
    reference_column: Optional[str] = None
    # 2026-04-23 flagship batch — all default ON, all auto-gate on format
    # detection so they no-op when the feature doesn't apply. Free tier
    # (no LLM calls).
    enable_weak_supervision: bool = True      # Snorkel-style LF library
    enable_dpo_checks: bool = True            # DPO/RLHF pair structural checks
    enable_label_error_v2: bool = True        # judge-vs-quality_score disagreement
    enable_tool_call_validation: bool = True  # JSON schema for tool_calls
    tool_call_schemas: Optional[Dict[str, Any]] = None  # {tool_name: JSON schema dict}
    # Model-fit scoring is opt-in — needs the target base model named.
    target_base_model: Optional[str] = None
    # SimPO margin-in-nats detector (Phase 1 plan, Task 1.5). Opt-in because
    # it requires a CUDA device and a forward pass through the target base
    # model — strictly paid-tier metered work. When False, the cleaner still
    # surfaces the structural preference-pair flags but does NOT compute
    # γ-feasibility advice.
    enable_simpo_margin_check: bool = False
    simpo_margin_max_pairs: int = 200
    # Optional override for the (β, γ) settings the advisory reports against.
    # When None, simpo_margin uses DEFAULT_BETA_GAMMA = [(2.5, 1.6), (10, 5)].
    simpo_beta_gamma: Optional[List[List[float]]] = None
    # DPO preference-inversion check (paid). Judges each (chosen, rejected) pair
    # with the LLM judge and flags rows where the judge ranks rejected higher
    # than chosen. Phase 1 closure left this as a phantom flag; wired here in
    # a later pass.
    enable_dpo_inversion_check: bool = False
    # KS-F-3 (RT 2026-05-01): regulated-data preset. When set to one of
    # {"medical","legal","finance","regulated","hipaa"}, the cleaner hard-blocks
    # external-API calls for refusal detection (no WildGuard remote inference)
    # and forces the auto-strip toggle off. The frontend reads
    # `summary.refusal_safety_mode_locked` to render the HIPAA banner.
    data_domain: Optional[str] = None
    # When True the cleaner runs the ML refusal classifier in addition to the
    # existing regex fast-path. KS-F-3 RT KILLSHOT (verification panel): default
    # MUST be False to match the panel synthesis ("opt-in toggle") and the
    # standing rule `feedback_give_user_the_option.md`. Pre-fix the default
    # was True AND the toggle was never read in validators — placebo behavior.
    # Now the field is honoured at the classifier call site.
    enable_refusal_classifier: bool = False
    # User opt-in to apply the strip / rewrite to flagged refusals. Forced False
    # under data_domain in the regulated set regardless of this flag (see KS-F-3
    # RT gate). Surfaced separately from `enable_refusal_classifier` so the user
    # can review flags without committing to remediation.
    auto_strip_refusals: bool = False
    # KS-C-3 polarity-ensemble: run the polarity judge twice and fall back to
    # `polarity_uncertain` when the two samples disagree. ~2x cost — opt-in.
    ensemble_polarity_judges: bool = False


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    detected_format: SourceFormat
    detected_task_type: TaskType
    row_count: int
    target_profile: TargetProfile
    # 2026-05-25: user-supplied dataset name (UI hard-requires;
    # auto-derives from filename stem when missing so SDK callers still work).
    dataset_name: Optional[str] = None


class ScanResponse(BaseModel):
    scan_id: str
    file_id: str
    status: str = "completed"
    summary: ScanSummary
    rows: List[CanonicalRow]
    total_rows: int = 0
    page: int = 1
    per_page: int = 50
    dataset_name: Optional[str] = None


class AutofixDelta(BaseModel):
    fixes_applied: List[str]
    rows_removed: int
    issues_fixed: int
    score_before: int
    score_after: int
    # RT-2 panel 2026-05-02 #3: per-fix drop attribution. The 422 path already
    # surfaces this; the success path was opaque. Frontends can now show
    # "this toggle removed N of M rows" without a separate scan.
    drop_breakdown: Optional[Dict[str, int]] = None


class AutofixResponse(BaseModel):
    scan_id: str
    file_id: str
    status: str = "completed"
    summary: ScanSummary
    rows: List[CanonicalRow]
    total_rows: int = 0
    page: int = 1
    per_page: int = 50
    delta: AutofixDelta


class AutoFixRequest(BaseModel):
    fixes: List[str]


class ExportRequest(BaseModel):
    # WAVE3.6 P1-2 (FT FINAL audit): allow `drop_duplicates` as an alias for
    # `drop_duplicate_rows` so JSON clients that use the shorter SDK-style
    # name don't silently no-op the toggle. The FT live test sent
    # `{"drop_duplicates": true}` and got duplicates back because Pydantic
    # ignored the unknown field by default. populate_by_name + the validator
    # below normalize the input.
    model_config = ConfigDict(populate_by_name=True)

    target_profile: TargetProfile
    drop_critical_rows: bool = False
    drop_duplicate_rows: bool = Field(default=False, alias="drop_duplicates")
    deleted_row_indices: List[int] = Field(default_factory=list)
    include_bom: bool = False
    redact_pii: bool = False
    # B2: severity floor for export. None = shape-aware default — "warning"
    # for the preference_pair profile (a single warning-severity polarity row
    # poisons DPO/SimPO), "critical" for SFT profiles (today's behavior,
    # unchanged). Drops rows whose any issue has severity >= this threshold
    # and only when drop_critical_rows is True. RT 2026-05-03 verdict on the
    # original spec was to keep SFT defaults as-is to avoid gutting corpora.
    min_severity: Optional[Literal["critical", "warning", "suggestion"]] = None
    # B3: explicit acknowledgement that exporting a preference-pair scan to
    # an SFT target drops the `rejected` sample and halves the training
    # signal. The export endpoint 422-blocks pair scans on SFT profiles when
    # this flag is False. Modelbrew was made pref-aware in 7a63ca2 but still
    # collapses {chosen, rejected} -> chosen-only for SFT consumers.
    #
    # WAVE1 S2.1 audit P0-3 (RT Cleaner P0-2): Pydantic v2 lax bool coercion
    # accepts "true", 1, "yes", etc. and silently flips this gate True. A
    # hostile client passing flatten_to_chosen_lossy="true" (string) bypassed
    # the 422 gate and shipped flattened pairs as SFT under a 200. StrictBool
    # rejects anything that is not a Python bool with a 422.
    flatten_to_chosen_lossy: StrictBool = False


class ScanStatusResponse(BaseModel):
    scan_id: str
    status: str  # "pending", "running", "done", "error"
    progress: int = 0
    message: str | None = None
    result: ScanResponse | None = None


class ExportResponse(BaseModel):
    filename: str
    media_type: str


# Wave 1 S3.1.5 (P1-4 / API P1-API-4): response models for the new B6
# preferences async surface so OpenAPI codegen consumers (Stainless,
# openapi-typescript, etc.) get typed clients instead of `unknown`.
class PreferencesAsyncStartResponse(BaseModel):
    scan_id: str
    status: str  # "pending"
    progress: int = 0


class PreferencesStatusResponse(BaseModel):
    scan_id: str
    status: str  # "pending" | "running" | "done" | "error"
    progress: int = 0
    total_pairs: int = 0
    processed_pairs: int = 0
    truncated: bool = False
    message: str | None = None
    error_code: str | None = None
    # The full analyze_pairs payload — typed as dict for now since
    # analyze_pairs returns an open-shape dict; future refactor can
    # tighten this to a typed `PreferencesAuditResult` model.
    result: dict | None = None
