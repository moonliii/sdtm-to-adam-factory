from typing import Any, Dict, Sequence


def _leakage_guard_text(leakage_policy: str) -> str:
    policy = str(leakage_policy or "list_only").strip().lower()
    if policy == "list_only":
        return (
            "Leakage policy=list_only:\n"
            "1. You may use only list-level metadata (dataset names, column names, class labels).\n"
            "2. Never use reference ADaM row values, statistics, or example records.\n"
            "3. Never copy any target/reference ADaM values into output."
        )
    return (
        f"Leakage policy={policy}:\n"
        "Do not use reference ADaM row-level values or labels outside explicitly allowed metadata."
    )


def build_step1_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    target_adam_dataset: str,
    dataset_type: str,
    mapping_hint_text: str,
    sdtm_fields_detail: str,
    sdtm_definitions_str: str,
    sap_context: str,
    adam_spec_str: str,
    dataset_guidance: str,
) -> str:
    return f"""You are a clinical programming expert.
Generate ADaM variable candidates for {target_adam_dataset} as a JSON array only.

Prompt profile: {prompt_profile}
Dataset class: {dataset_type}
Mapping hint: {mapping_hint_text}

{_leakage_guard_text(leakage_policy)}

Available SDTM columns:
{sdtm_fields_detail}

SDTM definitions:
{(sdtm_definitions_str or "")[:3000]}

SAP context:
{(sap_context or "")[:4000]}

ADaM spec:
{(adam_spec_str or "N/A")[:6000]}

Dataset guidance:
{dataset_guidance}

Output schema (each item must include all fields):
- variable (UPPERCASE string)
- required (boolean)
- reason (string)
- source_sdtm (array of SDTM domain names)
- source_columns (array of DOMAIN.COLUMN)
- derivation_type (copy|derived|aggregate|flag|time_to_event|metadata)
- evidence (string)
- confidence (0~1 float)

Rules:
1. Return JSON array only.
2. variable must be uppercase.
3. source_sdtm must contain domain names only.
4. source_columns must be DOMAIN.COLUMN and must exist in available SDTM columns.
5. If ADxx->xx primary source exists, source_sdtm first item should be that source.
"""


def build_step1_repair_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    target_adam_dataset: str,
    validation_error: str,
    previous_output: str,
) -> str:
    return f"""Repair the previous Step1 output for {target_adam_dataset}.
Prompt profile: {prompt_profile}

{_leakage_guard_text(leakage_policy)}

Validation error:
{validation_error}

Previous output:
{previous_output}

Return only a JSON array that strictly follows this schema:
variable, required, reason, source_sdtm, source_columns, derivation_type, evidence, confidence.
Do not add commentary.
"""


def validate_step1_schema(rows: Any) -> str:
    if not isinstance(rows, list):
        return "Root must be a JSON array."
    required_keys = {
        "variable",
        "required",
        "reason",
        "source_sdtm",
        "source_columns",
        "derivation_type",
        "confidence",
    }
    for idx, item in enumerate(rows):
        if not isinstance(item, dict):
            return f"Row {idx} is not an object."
        missing = [k for k in required_keys if k not in item]
        if missing:
            return f"Row {idx} missing keys: {', '.join(missing)}"
    return ""


def leakage_guard_text(leakage_policy: str) -> str:
    return _leakage_guard_text(leakage_policy)
