CLEANING_PRESETS = {
    "modelbrew_ft": {
        "label": "ModelBrew Fine-Tuning",
        "description": "Strict cleaning for single-domain fine-tuning",
        "target_profile": "modelbrew",
        # KS-F-3 RT KILLSHOT 2 (2026-05-02 verification panel): `remove_refusals`
        # was auto-stripping refusal-pattern rows on every run of this preset.
        # That violates the "never auto-strip by default" RT gate AND would
        # silently delete legitimate medical/legal "I cannot disclose without
        # records" responses. Refusal removal is now ONLY applied when the
        # user explicitly opts in via `auto_strip_refusals=True` AND the
        # dataset is not tagged regulated.
        "fixes": [
            "fix_encoding", "trim_whitespace", "normalize_roles",
            "remove_exact_duplicates", "remove_near_duplicates",
            "remove_duplicate_outputs", "remove_empty_rows",
            "remove_placeholder_rows",
            "strip_gpt_slop", "strip_slop_closers", "fix_repetition",
            "strip_html",
            # W5 S1.2: chat-template token strip — default ON to defend
            # against tokenizer-token poisoning across all model families.
            "strip_chat_template_tokens",
        ],
    },
    "openai_chat": {
        "label": "OpenAI Chat Format Export",
        "description": "Clean and export in OpenAI-compatible chat format",
        "target_profile": "openai_chat",
        "fixes": [
            "fix_encoding", "trim_whitespace", "normalize_roles",
            "remove_exact_duplicates", "remove_near_duplicates",
            "remove_empty_rows", "strip_html",
            "strip_chat_template_tokens",  # W5 S1.2 — default ON
        ],
    },
    "support_bot": {
        "label": "Support Bot Cleanup",
        "description": "Aggressive slop and boilerplate removal",
        "target_profile": "modelbrew",
        # KS-F-3 RT KILLSHOT 2: same removal — even support-bot users may
        # legitimately want refusal-shape rows ("Please contact support
        # at…"). Make removal explicit opt-in via auto_strip_refusals.
        "fixes": [
            "fix_encoding", "trim_whitespace", "normalize_roles",
            "remove_exact_duplicates", "remove_near_duplicates",
            "remove_duplicate_outputs", "remove_empty_rows",
            "remove_placeholder_rows",
            "remove_gpt_slop", "remove_unfinished",
            "strip_gpt_slop", "strip_slop_closers", "fix_repetition",
            "strip_html", "standardize_system_prompt", "redact_pii",
            "strip_chat_template_tokens",  # W5 S1.2 — default ON
        ],
    },
}
