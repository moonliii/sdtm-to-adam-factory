def _leakage_guard_text(leakage_policy: str) -> str:
    policy = str(leakage_policy or "list_only").strip().lower()
    if policy == "list_only":
        return (
            "Leakage policy=list_only:\n"
            "1. Use only list-level metadata (dataset names/column names/spec labels).\n"
            "2. Do not use reference ADaM row values or value distributions.\n"
            "3. Do not infer from any hidden target values."
        )
    return (
        f"Leakage policy={policy}:\n"
        "Never use reference ADaM row-level values unless explicitly allowed."
    )


def build_step2_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    target_adam_dataset: str,
    adam_class: str,
    approved_variable_names: str,
    mapping_hint: str,
    sdtm_fields_detail: str,
    alias_hints: str,
    sdtm_definitions_str: str,
    adam_spec_str: str,
    sap_context: str,
) -> str:
    return f"""You are a clinical ADaM derivation expert.
Generate derivation rules for {target_adam_dataset} ({adam_class}).
Prompt profile: {prompt_profile}

{_leakage_guard_text(leakage_policy)}

Target variables (must cover all):
{approved_variable_names}

Mapping hint:
{mapping_hint}

Available SDTM columns:
{sdtm_fields_detail}

Alias hints:
{alias_hints}

SDTM definitions:
{(sdtm_definitions_str or "")[:3000]}

ADaM spec:
{(adam_spec_str or "")[:4000]}

SAP context:
{(sap_context or "")[:3000]}

Output JSON object only:
{{
  "rules": [
    {{
      "variable": "USUBJID",
      "rule_text": "copy from SDTM.DM.USUBJID",
      "rule_dsl": {{
        "op": "copy",
        "sources": ["DM.USUBJID"],
        "keys": ["USUBJID"],
        "transform": "",
        "aggregate": "",
        "default_value": null,
        "null_policy": "propagate"
      }}
    }}
  ]
}}

Rules:
1. Every target variable must appear exactly once.
2. rule_text must reference DOMAIN.COLUMN whenever possible.
3. rule_dsl.sources must contain only available DOMAIN.COLUMN.
4. rule_dsl.keys should use row-alignment keys when needed (e.g., USUBJID/PARAMCD/ADT/AVISITN/ASEQ).
5. rule_dsl.transform should describe type conversion/date parsing/flag normalization if required.
6. Prefer ADxx->xx primary source unless missing critical fields.
"""


def build_step2_repair_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    target_adam_dataset: str,
    validation_error: str,
    previous_output: str,
) -> str:
    return f"""Repair Step2 output for {target_adam_dataset}.
Prompt profile: {prompt_profile}

{_leakage_guard_text(leakage_policy)}

Validation error:
{validation_error}

Previous output:
{previous_output}

Return JSON object only with schema:
{{"rules":[{{"variable","rule_text","rule_dsl":{{"op","sources","keys","transform","aggregate","default_value","null_policy"}}}}]}}
No extra commentary.
"""


def leakage_guard_text(leakage_policy: str) -> str:
    return _leakage_guard_text(leakage_policy)
