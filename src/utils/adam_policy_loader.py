import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


DEFAULT_ADAM_POLICY_DIR = Path("data/config/adam")


_DEFAULT_POLICIES: Dict[str, Dict[str, Any]] = {
    "planning_policy": {
        "policy_version": "builtin-default",
        "load_all_sdtm_domains": True,
        "adam_sdtm_one_to_one_map": [],
        "multi_source_sdtm": {
            "ADTTE": ["DM", "DS", "AE"],
            "ADTTE2": ["DM", "DS", "AE"],
        },
        "primary_source_override": {
            "ADSL": "DM",
            "ADSL2": "DM",
            "ADSL3": "DM",
            "ADSL4": "DM",
            "ADSLL": "DM",
            "ADLBC": "LB",
            "ADLBH": "LB",
            "ADLBHY": "LB",
            "ADQSADAS": "QS",
            "ADQSCIBC": "QS",
            "ADQSNPIX": "QS",
        },
    },
    "variable_policy": {
        "policy_version": "builtin-default",
        "max_variables": 80,
        "repair_rounds": 2,
        "min_variable_count_by_class": {
            "ADSL": 42,
            "BDS": 34,
            "OCCDS": 34,
            "ADTTE": 30,
        },
        "spec_priority_variables": {
            "COMMON": [
                "STUDYID",
                "USUBJID",
                "SUBJID",
                "SITEID",
                "AGE",
                "AGEU",
                "SEX",
                "RACE",
                "ETHNIC",
                "ARM",
                "ARMCD",
                "ACTARM",
                "ACTARMCD",
                "TRTP",
                "TRTPN",
                "TRTA",
                "TRTAN",
                "TRTSDT",
                "TRTEDT",
                "AVISIT",
                "AVISITN",
                "ADT",
                "ADY",
                "PARAM",
                "PARAMCD",
                "PARAMN",
                "AVAL",
                "BASE",
                "CHG",
                "PCHG",
                "ABLFL",
                "ANL01FL",
                "ANL02FL",
                "SAFFL",
                "ITTFL",
                "EFFFL",
                "COMP8FL",
                "COMP16FL",
                "COMP24FL",
            ],
            "ADSL": ["RFSTDTC", "RFENDTC", "DTHDTC", "DTHFL", "COUNTRY"],
            "BDS": ["ASEQ", "AVALU", "BASEU", "VISITNUM", "VISIT", "ATPT", "ATPTN", "AWTARGET", "AWRANGE", "AWTDIFF"],
            "OCCDS": ["ASTDT", "AENDT", "TRTEMFL", "AESEQ", "CMSEQ", "MHSEQ", "EXSEQ", "DSSEQ"],
        },
        "fallback_variables": {
            "COMMON": [
                {
                    "variable": "STUDYID",
                    "required": True,
                    "reason": "Study identifier.",
                    "source_sdtm": ["DM"],
                    "source_columns": ["DM.STUDYID"],
                    "derivation_type": "copy",
                    "evidence": "adam_core",
                    "confidence": 1.0,
                },
                {
                    "variable": "USUBJID",
                    "required": True,
                    "reason": "Subject identifier.",
                    "source_sdtm": ["DM"],
                    "source_columns": ["DM.USUBJID"],
                    "derivation_type": "copy",
                    "evidence": "adam_core",
                    "confidence": 1.0,
                },
            ],
            "BDS": [
                {
                    "variable": "PARAMCD",
                    "required": True,
                    "reason": "Parameter code.",
                    "source_sdtm": [],
                    "source_columns": [],
                    "derivation_type": "derived",
                    "evidence": "",
                    "confidence": 0.8,
                },
                {
                    "variable": "PARAM",
                    "required": True,
                    "reason": "Parameter label.",
                    "source_sdtm": [],
                    "source_columns": [],
                    "derivation_type": "derived",
                    "evidence": "",
                    "confidence": 0.8,
                },
                {
                    "variable": "AVAL",
                    "required": True,
                    "reason": "Analysis value.",
                    "source_sdtm": [],
                    "source_columns": [],
                    "derivation_type": "derived",
                    "evidence": "",
                    "confidence": 0.8,
                },
            ],
            "OCCDS": [
                {
                    "variable": "ASTDT",
                    "required": False,
                    "reason": "Analysis start date.",
                    "source_sdtm": [],
                    "source_columns": [],
                    "derivation_type": "derived",
                    "evidence": "",
                    "confidence": 0.7,
                },
                {
                    "variable": "AENDT",
                    "required": False,
                    "reason": "Analysis end date.",
                    "source_sdtm": [],
                    "source_columns": [],
                    "derivation_type": "derived",
                    "evidence": "",
                    "confidence": 0.7,
                },
            ],
        },
        "anchor_variables": {
            "COMMON": ["STUDYID", "USUBJID"],
            "BDS": ["PARAMCD", "PARAM", "AVAL"],
            "ADSL": ["SUBJID"],
        },
    },
    "rule_policy": {
        "policy_version": "builtin-default",
        "repair_rounds": 2,
        "subject_level_enrichment_columns": [
            "USUBJID",
            "SUBJID",
            "STUDYID",
            "SITEID",
            "AGE",
            "AGEU",
            "SEX",
            "RACE",
            "ETHNIC",
            "ARM",
            "ARMCD",
            "ACTARM",
            "ACTARMCD",
            "TRTP",
            "TRTPN",
            "TRTA",
            "TRTAN",
            "TRTSDT",
            "TRTEDT",
            "SAFFL",
            "ITTFL",
            "EFFFL",
            "COMP8FL",
            "COMP16FL",
            "COMP24FL",
        ],
        "dataset_filter_hints": {
            "ADQSCIBC": {
                "include_keywords": ["CIBC", "CIBIC", "CLINICAL IMPRESSION"],
                "include_patterns_by_column": {
                    "PARAMCD": ["^CIBIC", "^CIBC"],
                    "PARAM": ["CIBIC", "CLINICAL IMPRESSION"],
                },
                "prefer_total_only": True,
                "min_keep_ratio": 0.001,
                "max_keep_ratio": 0.95,
                "min_keep_rows": 30,
            },
            "ADQSADAS": {
                "include_keywords": ["ADAS"],
                "include_patterns_by_column": {
                    "PARAMCD": ["^ACI", "^ACTOT"],
                    "PARAM": ["ADAS", "COG"],
                },
                "prefer_total_only": False,
                "min_keep_ratio": 0.02,
                "max_keep_ratio": 0.95,
                "min_keep_rows": 30,
            },
        },
        "variable_alias_groups": {
            "SITENO": ["SITEID"],
            "SITEID": ["SITENO"],
            "TREAT": ["TRT01A", "TRT01P", "ARM", "ARMCD"],
            "TRT01A": ["TREAT", "TRT01P", "ARM", "ARMCD"],
            "TRT01P": ["TREAT", "TRT01A", "ARM", "ARMCD"],
            "TRTP": ["TRT01P", "TRTA", "ARM", "ARMCD"],
            "TRTA": ["TRT01A", "TRTP", "ARM", "ARMCD"],
            "FAS": ["ITTFL", "SAFFL", "EFFFL"],
            "PPS": ["EFFFL", "ITTFL"],
            "SS": ["SAFFL", "ITTFL"],
            "SUBJID": ["USUBJID"],
            "AVISIT": ["VISIT", "AVISITN"],
            "AVISITN": ["VISITNUM", "AVISIT"],
            "PARAMCD": ["PARAM", "PARAMN"],
            "PARAM": ["PARAMCD", "PARAMN"],
            "CNSR": [],
            "STARTDT": ["ASTDT", "RFSTDTC"],
        },
        "standard_rules": {
            "USUBJID": "Directly copy SDTM.DM.USUBJID.",
            "STUDYID": "Directly copy SDTM.DM.STUDYID.",
            "SUBJID": "Directly copy SDTM.DM.SUBJID; fallback split from USUBJID.",
            "AGE": "Use SDTM.DM.AGE if available.",
            "SEX": "Directly copy SDTM.DM.SEX.",
            "RACE": "Directly copy SDTM.DM.RACE.",
            "ARM": "Directly copy SDTM.DM.ARM.",
            "ARMCD": "Directly copy SDTM.DM.ARMCD.",
            "TRT01A": "Derive first actual treatment from SDTM.EX.",
            "TRT01P": "Derive planned treatment from SDTM.DM or protocol mapping.",
            "RFSTDTC": "Directly copy SDTM.DM.RFSTDTC.",
            "RFENDTC": "Directly copy SDTM.DM.RFENDTC.",
            "PARAM": "Derive from source test name field.",
            "PARAMCD": "Derive from source test code field.",
            "AVAL": "Derive from standardized numeric result field.",
            "ADT": "Derive analysis date from source date field.",
            "ASTDT": "Derive event start analysis date from source.",
            "AENDT": "Derive event end analysis date from source.",
            "VISIT": "Directly copy source VISIT.",
            "VISITNUM": "Directly copy source VISITNUM.",
        },
    },
    "postcheck_policy": {
        "policy_version": "builtin-default",
        "repair_rounds": {
            "step1": 2,
            "step2": 2,
            "step3": 2,
        },
        "thresholds": {
            "missing_anchor_critical_count": 2,
            "min_selected_count_for_ratio_rule": 10,
            "max_missing_selected_ratio": 0.5,
            "adsl_duplicate_usubjid_abs": 5,
            "adsl_duplicate_usubjid_ratio": 0.1,
            "min_usubjid_non_null_warn_ratio": 0.98,
            "min_usubjid_non_null_critical_ratio": 0.2,
            "critical_anchor_columns": ["USUBJID"],
            "max_rows_per_subject_warn": 200.0,
            "max_rows_per_subject_critical": 350.0,
        },
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _normalize_policy_name(policy_name: str) -> str:
    name = str(policy_name or "").strip()
    if name.endswith(".json"):
        name = name[:-5]
    return name


def _resolve_policy_dir(policy_root: Optional[str] = None) -> Path:
    path = str(policy_root or "").strip()
    if not path:
        path = os.getenv("ADAM_POLICY_PATH", "").strip()
    if not path:
        path = str(DEFAULT_ADAM_POLICY_DIR)
    return Path(path)


def _load_json(path: Path) -> Tuple[Dict[str, Any], str]:
    if not path.exists():
        return {}, f"policy file not found: {path}"
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return {}, f"policy root must be object: {path}"
        return payload, ""
    except Exception as exc:
        return {}, str(exc)


def load_adam_policy(
    policy_name: str,
    policy_root: Optional[str] = None,
    fallback_policy: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    normalized_name = _normalize_policy_name(policy_name)
    fallback = copy.deepcopy(fallback_policy if fallback_policy is not None else _DEFAULT_POLICIES.get(normalized_name, {}))
    directory = _resolve_policy_dir(policy_root)
    file_path = directory / f"{normalized_name}.json"

    loaded_payload, error = _load_json(file_path)
    loaded = bool(loaded_payload) and not error
    merged = _deep_merge(fallback, loaded_payload) if loaded else fallback
    policy_version = str(merged.get("policy_version", "")).strip() or ("file-unknown" if loaded else "builtin-default")
    status = {
        "policy_name": normalized_name,
        "path": str(file_path),
        "loaded": loaded,
        "error": error,
        "source": "file" if loaded else "fallback",
        "policy_version": policy_version,
    }
    return merged, status


def load_planning_policy(policy_root: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return load_adam_policy("planning_policy", policy_root=policy_root)


def load_variable_policy(policy_root: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return load_adam_policy("variable_policy", policy_root=policy_root)


def load_rule_policy(policy_root: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return load_adam_policy("rule_policy", policy_root=policy_root)


def load_postcheck_policy(policy_root: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return load_adam_policy("postcheck_policy", policy_root=policy_root)


def load_all_adam_policies(policy_root: Optional[str] = None) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    planning, planning_status = load_planning_policy(policy_root=policy_root)
    variable, variable_status = load_variable_policy(policy_root=policy_root)
    rule, rule_status = load_rule_policy(policy_root=policy_root)
    postcheck, postcheck_status = load_postcheck_policy(policy_root=policy_root)
    return (
        {
            "planning_policy": planning,
            "variable_policy": variable,
            "rule_policy": rule,
            "postcheck_policy": postcheck,
        },
        {
            "planning_policy": planning_status,
            "variable_policy": variable_status,
            "rule_policy": rule_status,
            "postcheck_policy": postcheck_status,
        },
    )
