import json
import re
from typing import Any, Dict, List, Sequence, Set, Tuple

from config import CHAT_MODEL_NAME
from src.logic.prompts.adam_step1_prompt import (
    build_step1_prompt,
    build_step1_repair_prompt,
    validate_step1_schema,
)
from src.utils.adam_policy_loader import load_variable_policy
from src.utils.llm_handler import call_llm
from src.utils.robust_json_parser import safe_json_loads
from src.utils.structured_parser import load_adam_spec_context


ADTTE_LIKE = {"ADTTE", "ADTTE2"}

_VARIABLE_POLICY, VARIABLE_POLICY_LOAD_STATUS = load_variable_policy()


def _policy_value(key: str, default: Any) -> Any:
    value = _VARIABLE_POLICY.get(key, default)
    if value is None:
        return default
    return value


def _infer_dataset_type(target_adam_dataset: str, adam_class: str = "") -> str:
    cls = (adam_class or "").strip().upper()
    if cls in {"ADSL", "BDS", "OCCDS", "ADTTE"}:
        return cls

    dataset = (target_adam_dataset or "").strip().upper()
    if dataset == "ADSL":
        return "ADSL"

    if dataset in ADTTE_LIKE:
        return "ADTTE"

    occds_like = {
        "ADAE",
        "ADCM",
        "ADEX",
        "ADMH",
        "ADPR",
        "ADDS",
        "ADCO",
        "ADIE",
        "ADSAE",
        "ADREOP",
    }
    if dataset in occds_like:
        return "OCCDS"
    return "BDS"

def _is_qs_derived_dataset(target_adam_dataset: str) -> bool:
    """检测目标数据集是否为 QS 派生数据集。"""
    target = (target_adam_dataset or "").strip().upper()
    if target.startswith("ADQS"):
        return True
    # 去除 "AD" 前缀后检查是否包含 "QS"
    suffix = target[2:] if target.startswith("AD") and len(target) > 2 else target
    return "QS" in suffix



def _dataset_guidance(dataset_type: str) -> str:
    _subject_level_note = (
        "\n\n受试者级变量要求（必须包含）:\n"
        "- 人口统计: AGE, AGEU, SEX, RACE, ETHNIC, COUNTRY\n"
        "- 分析集标志: SAFFL, ITTFL, EFFFL\n"
        "- 治疗日期: TRTSDT, TRTEDT\n"
        "- 治疗分组: TRT01P, TRT01A (或 TRTP, TRTA)\n"
        "- 参考时间: RFSTDTC, RFENDTC\n"
        "这些变量通常从 DM 域或 ADSL 合并获得，确保每条记录都携带受试者级信息。"
    )

    if dataset_type == "ADSL":
        return """对于ADSL数据集, 最少生成 40 个变量候选, 重点覆盖:
- 核心标识变量: STUDYID, USUBJID, SUBJID, SITEID
- 人口统计变量: AGE, AGEU, AGEGR1, AGEGR1N, SEX, RACE, ETHNIC, COUNTRY
- 体格测量变量: HEIGHTBL, WEIGHTBL, BMIBL
- 治疗变量: ARM, ARMCD, ACTARM, ACTARMCD, TRT01P, TRT01A, TRT01PN, TRT01AN, TRTSDT, TRTEDT, TRTDUR
- 参考时间变量: RFSTDTC, RFENDTC, RFXSTDTC, RFXENDTC
- 分析集标志: SAFFL, ITTFL, EFFFL, COMP8FL, COMP16FL, COMP24FL
- 终点变量: DTHFL, DTHDTC, DTHDT
- 其他常用: RANDDT, EOSSTT, EOTSTT, DCSREAS
注意: ADSL 是受试者级数据集，必须包含完整的人口统计、治疗分组和分析集标志变量。"""

    if dataset_type == "ADTTE":
        return """对于ADTTE（至事件时间分析）数据集, 重点覆盖:
- 标识变量: STUDYID, USUBJID, PARAMCD, PARAM
- 生存时间变量: AVAL（生存时间）, CNSR（删失标志, 0=事件, 1=删失）
- 时间起点变量: STARTDT（分析起始日期）
- 事件日期变量: ADT（分析日期）, EVNTDESC（事件描述）
- 源域变量: SRCDOM（源SDTM域）, SRCVAR（源变量）
- 治疗变量: TRTP, TRTA""" + _subject_level_note

    if dataset_type == "OCCDS":
        return """对于OCCDS数据集, 最少生成 30 个变量候选, 重点覆盖:
- 标识变量: STUDYID, USUBJID, ASEQ
- 事件窗口变量: ASTDT, AENDT, ASTDY, AENDY, ADURN, ADURU
- 治疗期间标志: TRTEMFL
- 首次发生标志: AOCCFL, AOCCSFL, AOCCPFL
- 事件严重程度与关联: AESER, AESEV, AEREL
- MedDRA 层级变量: AEDECOD, AELLT, AEHLT, AEHLGT, AEBODSYS, AESOC
- 事件分类: AESOC, AEDECOD
注意: OCCDS 数据集必须包含完整的 MedDRA 层级变量和首次发生标志系列。""" + _subject_level_note

    # BDS (default)
    return """对于BDS数据集, 最少生成 30 个变量候选, 重点覆盖:
- 标识变量: STUDYID, USUBJID, ASEQ, PARAMCD, PARAM, PARAMN
- 分析值变量: AVAL, AVALU, BASE, CHG, PCHG
- 基线标志: ABLFL
- 时间变量: ADT, ADY, AVISIT, AVISITN, ATPT, ATPTN
- 分析窗口: AWRANGE, AWTARGET, AWTDIFF
- 分析标志: ANL01FL, ANL02FL, DTYPE
- 序号: ASEQ
注意: BDS 数据集必须包含完整的参数化变量（PARAMCD/PARAM）和基线/变化值计算变量。""" + _subject_level_note


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "req", "required", "must"}


def _to_confidence(value: Any) -> float:
    try:
        score = float(value)
    except Exception:
        return 0.5
    return max(0.0, min(1.0, score))


def _normalize_variable_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "", str(name or "")).upper()


def _normalize_domain_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "", str(name or "")).upper()


def _build_sdtm_index(available_sdtm_columns: Dict[str, List[str]]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    domain_to_columns: Dict[str, Set[str]] = {}
    column_to_domains: Dict[str, Set[str]] = {}
    for domain, cols in (available_sdtm_columns or {}).items():
        dom = _normalize_domain_name(domain)
        if not dom:
            continue
        domain_to_columns.setdefault(dom, set())
        for col in cols or []:
            col_name = _normalize_variable_name(col)
            if not col_name:
                continue
            domain_to_columns[dom].add(col_name)
            column_to_domains.setdefault(col_name, set()).add(dom)
    return domain_to_columns, column_to_domains


def _normalize_source_sdtm(value: Any) -> List[str]:
    if isinstance(value, str):
        tokens = [x.strip() for x in re.split(r"[,\s;/]+", value) if x.strip()]
    elif isinstance(value, list):
        tokens = [str(x).strip() for x in value if str(x).strip()]
    else:
        tokens = []
    cleaned: List[str] = []
    seen = set()
    for token in tokens:
        dom = _normalize_domain_name(token)
        if not dom or dom in seen:
            continue
        seen.add(dom)
        cleaned.append(dom)
    return cleaned


def _normalize_source_columns(value: Any) -> List[str]:
    tokens: List[str] = []
    if isinstance(value, str):
        tokens = [x.strip() for x in re.split(r"[,;\s]+", value) if x.strip()]
    elif isinstance(value, list):
        tokens = [str(x).strip() for x in value if str(x).strip()]

    normalized: List[str] = []
    seen = set()
    for token in tokens:
        if "." not in token:
            continue
        domain, column = token.split(".", 1)
        dom = _normalize_domain_name(domain)
        col = _normalize_variable_name(column)
        if not dom or not col:
            continue
        key = f"{dom}.{col}"
        if key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    return normalized


def _normalize_derivation_type(value: Any) -> str:
    allowed = {"copy", "derived", "aggregate", "flag", "time_to_event", "metadata"}
    text = str(value or "").strip().lower().replace(" ", "_")
    if text in allowed:
        return text
    return "derived"


def _candidate_primary_domains(target_adam_dataset: str, available_domains: Sequence[str]) -> List[str]:
    domains = [_normalize_domain_name(x) for x in (available_domains or []) if _normalize_domain_name(x)]
    domain_set = set(domains)
    target = _normalize_domain_name(target_adam_dataset)
    if not target:
        return []

    candidates: List[str] = []
    seen = set()

    def add(domain: str) -> None:
        dom = _normalize_domain_name(domain)
        if not dom or dom in seen or dom not in domain_set:
            return
        seen.add(dom)
        candidates.append(dom)

    suffix = target[2:] if target.startswith("AD") and len(target) > 2 else ""
    if suffix:
        add(suffix)
    return candidates


def _prioritize_domains(domains: Sequence[str], primary_domains: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    seen = set()
    for dom in domains or []:
        d = _normalize_domain_name(dom)
        if not d or d in seen:
            continue
        seen.add(d)
        cleaned.append(d)

    primary: List[str] = []
    primary_seen = set()
    for dom in primary_domains or []:
        d = _normalize_domain_name(dom)
        if d in cleaned and d not in primary_seen:
            primary_seen.add(d)
            primary.append(d)

    remaining = [d for d in cleaned if d not in primary_seen]
    return primary + remaining


def _dataset_mapping_hint_text(target_adam_dataset: str, available_domains: Sequence[str]) -> str:
    target = _normalize_domain_name(target_adam_dataset)
    if not target.startswith("AD"):
        return "无（目标数据集不符合AD前缀命名）。"
    primary = _candidate_primary_domains(target, available_domains)
    if primary:
        return (
            f"一级依赖默认遵循 ADxx->xx。当前 {target} 的一级依赖候选: {', '.join(primary)}；"
            "source_sdtm 的首位应为该一级依赖域。"
        )
    suffix = target[2:] if len(target) > 2 else ""
    return (
        f"一级依赖默认遵循 ADxx->xx。当前 {target} 去前缀后为 {suffix}，未命中同名域；"
        "请使用最接近业务域并说明原因。"
    )


def _extract_spec_variables(adam_spec_str: str) -> Tuple[List[str], List[str]]:
    all_vars: List[str] = []
    required_vars: List[str] = []
    for line in (adam_spec_str or "").splitlines():
        var_match = re.search(r"变量名:\s*([A-Z0-9_]+)", line, flags=re.IGNORECASE)
        if not var_match:
            continue
        var_name = var_match.group(1).strip().upper()
        if not var_name:
            continue
        if var_name not in all_vars:
            all_vars.append(var_name)

        core_match = re.search(r"核心等级:\s*([^,\n]+)", line, flags=re.IGNORECASE)
        core_text = core_match.group(1).strip().lower() if core_match else ""
        if any(token in core_text for token in {"req", "required", "must"}) and var_name not in required_vars:
            required_vars.append(var_name)
    return all_vars, required_vars


def _normalize_variable_item(item: Dict[str, Any]) -> Dict[str, Any]:
    var_name = _normalize_variable_name(item.get("variable") or item.get("name"))
    reason = str(item.get("reason") or item.get("rationale") or "").strip()
    if not reason:
        reason = "来源于SAP分析需求与ADaM规范约束。"

    evidence = str(item.get("evidence") or item.get("source_evidence") or "").strip()
    source_sdtm = _normalize_source_sdtm(item.get("source_sdtm"))
    source_columns = _normalize_source_columns(item.get("source_columns"))
    if not source_columns:
        source_columns = _normalize_source_columns(item.get("source_column"))
    confidence = _to_confidence(item.get("confidence", 0.5))
    required = _to_bool(item.get("required", False))
    derivation_type = _normalize_derivation_type(item.get("derivation_type", "derived"))

    return {
        "variable": var_name,
        "required": required,
        "reason": reason,
        "source_sdtm": source_sdtm,
        "source_columns": source_columns,
        "derivation_type": derivation_type,
        "evidence": evidence,
        "confidence": confidence,
    }


def _dedupe_variables(variables: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for item in variables or []:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_variable_item(item)
        var = normalized["variable"]
        if not var:
            continue
        if var not in merged:
            merged[var] = normalized
            continue
        merged[var]["required"] = merged[var]["required"] or normalized["required"]
        merged[var]["confidence"] = max(float(merged[var].get("confidence", 0.0)), float(normalized.get("confidence", 0.0)))
        if len(str(normalized["reason"])) > len(str(merged[var]["reason"])):
            merged[var]["reason"] = normalized["reason"]
        if len(str(normalized.get("evidence", ""))) > len(str(merged[var].get("evidence", ""))):
            merged[var]["evidence"] = normalized.get("evidence", "")
        merged_sources = list(merged[var].get("source_sdtm", []))
        for dom in normalized.get("source_sdtm", []):
            if dom not in merged_sources:
                merged_sources.append(dom)
        merged[var]["source_sdtm"] = merged_sources

        merged_columns = list(merged[var].get("source_columns", []))
        for col in normalized.get("source_columns", []):
            if col not in merged_columns:
                merged_columns.append(col)
        merged[var]["source_columns"] = merged_columns

        if merged[var].get("derivation_type") == "derived" and normalized.get("derivation_type") != "derived":
            merged[var]["derivation_type"] = normalized.get("derivation_type", "derived")

    return list(merged.values())


def _fallback_variables(dataset_type: str) -> List[Dict[str, Any]]:
    defaults = [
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
    ]
    fallback_cfg = _policy_value("fallback_variables", {}) or {}
    common_cfg = fallback_cfg.get("COMMON", defaults) if isinstance(fallback_cfg, dict) else defaults
    type_cfg = fallback_cfg.get(str(dataset_type).upper(), []) if isinstance(fallback_cfg, dict) else []
    merged = list(common_cfg or defaults) + list(type_cfg or [])
    return _dedupe_variables([row for row in merged if isinstance(row, dict)])


def _anchor_variables(dataset_type: str) -> List[str]:
    defaults = {
        "COMMON": ["STUDYID", "USUBJID"],
        "BDS": ["PARAMCD", "PARAM", "AVAL"],
        "ADSL": ["SUBJID"],
    }
    cfg = _policy_value("anchor_variables", defaults)
    if not isinstance(cfg, dict):
        cfg = defaults
    anchors: List[str] = []
    for item in cfg.get("COMMON", defaults["COMMON"]):
        name = _normalize_variable_name(item)
        if name and name not in anchors:
            anchors.append(name)
    for item in cfg.get(str(dataset_type).upper(), []):
        name = _normalize_variable_name(item)
        if name and name not in anchors:
            anchors.append(name)
    return anchors


def _spec_coverage_target(dataset_type: str, max_variables: int, hint_set: Set[str]) -> int:
    defaults = {
        "ADSL": 50,
        "BDS": 42,
        "OCCDS": 42,
        "ADTTE": 30,
    }
    cfg = _policy_value("min_variable_count_by_class", defaults)
    if not isinstance(cfg, dict):
        cfg = defaults
    key = str(dataset_type).upper()
    raw_target = cfg.get(key, cfg.get("DEFAULT", defaults.get(key, 30)))
    try:
        target = int(raw_target)
    except Exception:
        target = int(defaults.get(key, 30))
    target = max(0, target)
    if hint_set:
        target = max(target, len(hint_set))
    if max_variables > 0:
        target = min(target, max_variables)
    return target


def _spec_priority_allowlist(dataset_type: str) -> Set[str]:
    defaults = {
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
            "ASEQ",
        ],
        "ADSL": [
            "RFSTDTC",
            "RFENDTC",
            "DTHDTC",
            "DTHFL",
            "COUNTRY",
            "AGEGR1",
            "AGEGR1N",
            "BMIBL",
            "TRTDUR",
            "ETHNIC",
            "HEIGHTBL",
            "WEIGHTBL",
            "TRT01P",
            "TRT01A",
            "TRT01PN",
            "TRT01AN",
        ],
        "BDS": [
            "ASEQ",
            "AVALU",
            "BASEU",
            "VISITNUM",
            "VISIT",
            "ATPT",
            "ATPTN",
            "AWTARGET",
            "AWRANGE",
            "AWTDIFF",
            "ANL01FL",
            "ANL02FL",
            "DTYPE",
        ],
        "OCCDS": [
            "ASTDT",
            "AENDT",
            "TRTEMFL",
            "AESEQ",
            "CMSEQ",
            "MHSEQ",
            "EXSEQ",
            "DSSEQ",
            "AEHLT",
            "AEHLGT",
            "AESOC",
            "AEBODSYS",
            "AEDECOD",
            "AELLT",
            "AOCCFL",
            "AOCCSFL",
            "AOCCPFL",
            "AESER",
            "AESEV",
            "AEREL",
        ],
    }
    cfg = _policy_value("spec_priority_variables", defaults)
    if not isinstance(cfg, dict):
        cfg = defaults

    allow: Set[str] = set()
    for item in cfg.get("COMMON", defaults["COMMON"]):
        name = _normalize_variable_name(item)
        if name:
            allow.add(name)
    for item in cfg.get(str(dataset_type).upper(), []):
        name = _normalize_variable_name(item)
        if name:
            allow.add(name)
    return allow


def _inject_spec_coverage(
    by_name: Dict[str, Dict[str, Any]],
    dataset_type: str,
    spec_vars: Sequence[str],
    spec_required_set: Set[str],
    anchor_set: Set[str],
    hint_set: Set[str],
    column_to_domains: Dict[str, Set[str]],
    primary_domains: Sequence[str],
    max_variables: int,
) -> None:
    target = _spec_coverage_target(dataset_type, max_variables=max_variables, hint_set=hint_set)
    if target <= 0:
        return
    if len(by_name) >= target:
        return

    allowlist = _spec_priority_allowlist(dataset_type)

    def _priority(var_name: str) -> Tuple[int, int, int, int, str]:
        domains = column_to_domains.get(var_name, set())
        return (
            0 if var_name in spec_required_set else 1,
            0 if var_name in allowlist else 1,
            0 if var_name in hint_set else 1,
            0 if domains else 1,
            var_name,
        )

    candidates = [
        _normalize_variable_name(v)
        for v in (spec_vars or [])
        if _normalize_variable_name(v) and _normalize_variable_name(v) not in by_name
    ]
    candidates = sorted(list(dict.fromkeys(candidates)), key=_priority)

    for var_name in candidates:
        if len(by_name) >= target:
            break
        source_domains = _prioritize_domains(sorted(column_to_domains.get(var_name, set())), primary_domains)
        source_columns = [f"{dom}.{var_name}" for dom in source_domains]
        by_name[var_name] = {
            "variable": var_name,
            "required": (var_name in spec_required_set) or (var_name in anchor_set),
            "reason": "规范覆盖增强：为提升列召回注入ADaM标准变量。",
            "source_sdtm": source_domains,
            "source_columns": source_columns,
            "derivation_type": "copy" if source_columns else "derived",
            "evidence": "spec_coverage",
            "confidence": 0.82 if source_columns else 0.68,
        }


def _merge_rag_context(rag_system: Any, queries: Sequence[str], k: int = 5, max_chars: int = 3200) -> str:
    if not rag_system:
        return ""
    chunks: List[str] = []
    seen = set()
    for q in queries:
        q_text = str(q or "").strip()
        if not q_text:
            continue
        try:
            raw = rag_system.search(q_text, k=k)
        except Exception:
            continue
        for chunk in str(raw or "").split("\n---\n"):
            text = " ".join(chunk.split())
            if len(text) < 30:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            chunks.append(text)
            if sum(len(x) for x in chunks) >= max_chars:
                break
        if sum(len(x) for x in chunks) >= max_chars:
            break
    merged = "\n---\n".join(chunks)
    return merged[:max_chars]


def _constrain_variables(
    variables: List[Dict[str, Any]],
    dataset_type: str,
    target_adam_dataset: str,
    adam_spec_str: str,
    available_sdtm_columns: Dict[str, List[str]],
    schema_hint_columns: Sequence[str] = (),
    max_variables: int = 80,
) -> List[Dict[str, Any]]:
    domain_to_columns, column_to_domains = _build_sdtm_index(available_sdtm_columns)
    available_domains = set(domain_to_columns.keys())
    primary_domains = _candidate_primary_domains(target_adam_dataset, sorted(available_domains))
    spec_vars, spec_required = _extract_spec_variables(adam_spec_str)
    spec_set = set(spec_vars)
    spec_required_set = set(spec_required)
    hint_set = {_normalize_variable_name(x) for x in (schema_hint_columns or []) if _normalize_variable_name(x)}
    anchor_set = set(_anchor_variables(dataset_type))

    constrained: List[Dict[str, Any]] = []
    for item in _dedupe_variables(variables):
        var = item["variable"]
        if not var:
            continue

        source_domains = [d for d in item.get("source_sdtm", []) if d in available_domains]
        if not source_domains and var in column_to_domains:
            source_domains = sorted(column_to_domains.get(var, set()))
        prioritized_sources = _prioritize_domains(source_domains, primary_domains)
        if primary_domains:
            primary = primary_domains[0]
            if primary not in prioritized_sources:
                prioritized_sources = [primary] + prioritized_sources
        item["source_sdtm"] = prioritized_sources

        source_columns = _normalize_source_columns(item.get("source_columns", []))
        if source_columns:
            source_columns = [
                ref
                for ref in source_columns
                if "." in ref
                and ref.split(".", 1)[0] in domain_to_columns
                and ref.split(".", 1)[1] in domain_to_columns.get(ref.split(".", 1)[0], set())
            ]
        if not source_columns:
            inferred_columns: List[str] = []
            for dom in prioritized_sources:
                if var in domain_to_columns.get(dom, set()):
                    inferred_columns.append(f"{dom}.{var}")
            source_columns = inferred_columns
        item["source_columns"] = source_columns
        item["derivation_type"] = _normalize_derivation_type(item.get("derivation_type", "derived"))

        # 规范约束：有规范时优先保留规范字段；低置信且不在规范中的字段剔除。
        if spec_set and var not in spec_set and var not in anchor_set and float(item.get("confidence", 0.0)) < 0.65:
            continue

        # 上限实验约束：启用schema hint时，将输出集对齐到hint集合。
        if hint_set and var not in hint_set and var not in anchor_set and var not in spec_required_set:
            continue

        item["required"] = bool(item.get("required")) or (var in spec_required_set) or (var in anchor_set)
        constrained.append(item)

    by_name = {row["variable"]: row for row in constrained}

    for required_var in sorted(spec_required_set | anchor_set):
        if required_var in by_name:
            continue
        by_name[required_var] = {
            "variable": required_var,
            "required": True,
            "reason": "来自ADaM规范必需字段或数据集锚点字段。",
            "source_sdtm": _prioritize_domains(sorted(column_to_domains.get(required_var, set())), primary_domains),
            "source_columns": [
                f"{dom}.{required_var}"
                for dom in _prioritize_domains(sorted(column_to_domains.get(required_var, set())), primary_domains)
            ],
            "derivation_type": "copy",
            "evidence": "spec_or_anchor",
            "confidence": 1.0 if required_var in anchor_set else 0.9,
        }

    # 上限实验：将参考schema字段显式注入候选，便于评估理论上限。
    if hint_set:
        for var in sorted(hint_set):
            if var in by_name:
                continue
            by_name[var] = {
                "variable": var,
                "required": var in spec_required_set,
                "reason": "上限实验注入：参考ADaM schema字段。",
                "source_sdtm": _prioritize_domains(sorted(column_to_domains.get(var, set())), primary_domains),
                "source_columns": [
                    f"{dom}.{var}"
                    for dom in _prioritize_domains(sorted(column_to_domains.get(var, set())), primary_domains)
                ],
                "derivation_type": "metadata",
                "evidence": "oracle_schema_hint",
                "confidence": 0.85,
            }

    _inject_spec_coverage(
        by_name=by_name,
        dataset_type=dataset_type,
        spec_vars=spec_vars,
        spec_required_set=spec_required_set,
        anchor_set=anchor_set,
        hint_set=hint_set,
        column_to_domains=column_to_domains,
        primary_domains=primary_domains,
        max_variables=max_variables,
    )

    rows = list(by_name.values())
    rows.sort(
        key=lambda x: (
            not bool(x.get("required")),
            x.get("variable") not in hint_set,
            x.get("variable") not in spec_required_set,
            x.get("variable") not in spec_set,
            -float(x.get("confidence", 0.0)),
            x.get("variable", ""),
        )
    )

    if max_variables > 0 and len(rows) > max_variables:
        required_rows = [r for r in rows if r.get("required")]
        optional_rows = [r for r in rows if not r.get("required")]
        keep_optional = max(0, max_variables - len(required_rows))
        rows = required_rows + optional_rows[:keep_optional]

    return rows


def _serialize_variables(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        source_domains = _normalize_source_sdtm(row.get("source_sdtm", []))
        source_columns = _normalize_source_columns(row.get("source_columns", []))
        output.append(
            {
                "variable": _normalize_variable_name(row.get("variable")),
                "required": bool(row.get("required", False)),
                "reason": str(row.get("reason", "")).strip() or "来源于SAP分析需求与ADaM规范约束。",
                "source_sdtm": source_domains,
                "source_columns": source_columns,
                "derivation_type": _normalize_derivation_type(row.get("derivation_type", "derived")),
                "evidence": str(row.get("evidence", "")).strip(),
                "confidence": round(float(row.get("confidence", 0.5)), 4),
            }
        )
    return [x for x in output if x["variable"]]


def _coerce_step1_rows(payload: Any) -> List[Dict[str, Any]]:
    """容错解析 Step1 返回体：支持 list 或 {variables:[...]} 等对象包裹格式。"""
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []

    preferred_keys = ("variables", "rows", "items", "data", "results", "candidates")
    for key in preferred_keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value

    # 兼容模型直接返回单个变量对象
    if "variable" in payload and (
        "source_sdtm" in payload or "source_columns" in payload or "required" in payload
    ):
        return [payload]

    # 兜底：找第一个 list[dict]
    for value in payload.values():
        if isinstance(value, list) and all(isinstance(x, dict) for x in value):
            return value
    return []


def _run_step1_llm_with_repair(
    *,
    prompt: str,
    target_adam_dataset: str,
    prompt_profile: str,
    leakage_policy: str,
    repair_rounds: int,
) -> Tuple[List[Dict[str, Any]], str]:
    attempts = max(0, int(repair_rounds)) + 1
    current_prompt = prompt
    last_error = ""
    last_response = ""

    for attempt in range(attempts):
        response = call_llm(current_prompt, is_json_output=True, model_name=CHAT_MODEL_NAME, temperature=0.1)
        last_response = response
        parsed, success, error = safe_json_loads(response)
        if not success:
            last_error = f"json_parse_error: {error}"
        else:
            rows = _coerce_step1_rows(parsed)
            schema_error = validate_step1_schema(rows)
            if not schema_error:
                return _dedupe_variables(rows), ""
            last_error = f"schema_error: {schema_error}"

        if attempt < attempts - 1:
            current_prompt = build_step1_repair_prompt(
                prompt_profile=prompt_profile,
                leakage_policy=leakage_policy,
                target_adam_dataset=target_adam_dataset,
                validation_error=last_error,
                previous_output=last_response[:4000],
            )

    return [], last_error or "step1_unknown_error"


def get_variable_list(
    rag_system,
    sdtm_definitions_str,
    adam_spec_str,
    target_adam_dataset,
    available_sdtm_columns,
    adam_class: str = "",
    schema_hint_columns: Sequence[str] = (),
    prompt_profile: str = "thesis_v1",
    leakage_policy: str = "list_only",
    repair_rounds: int = 2,
):
    """两阶段变量选择：先LLM候选，再执行规范/可用字段约束。"""
    dataset_type = _infer_dataset_type(target_adam_dataset, adam_class)
    if not adam_spec_str:
        adam_spec_str = load_adam_spec_context(target_adam_dataset, dataset_type)

    sdtm_fields_lines = []
    for domain, cols in (available_sdtm_columns or {}).items():
        column_text = ", ".join([str(c).upper() for c in cols])
        sdtm_fields_lines.append(f"{str(domain).upper()}域字段: {column_text}")
    sdtm_fields_detail = "\n".join(sdtm_fields_lines)

    rag_queries = [
        f"{target_adam_dataset} analysis requirements variables endpoints",
        f"{target_adam_dataset} derivation variable list",
        f"{target_adam_dataset} inclusion population flags",
    ]
    sap_context = _merge_rag_context(rag_system, rag_queries, k=5, max_chars=6000)
    mapping_hint_text = _dataset_mapping_hint_text(target_adam_dataset, list((available_sdtm_columns or {}).keys()))
    prompt = build_step1_prompt(
        prompt_profile=prompt_profile,
        leakage_policy=leakage_policy,
        target_adam_dataset=target_adam_dataset,
        dataset_type=dataset_type,
        mapping_hint_text=mapping_hint_text,
        sdtm_fields_detail=sdtm_fields_detail,
        sdtm_definitions_str=sdtm_definitions_str,
        sap_context=sap_context,
        adam_spec_str=adam_spec_str or "N/A",
        dataset_guidance=_dataset_guidance(dataset_type),
    )

    fallback = _fallback_variables(dataset_type)
    max_variables = int(_policy_value("max_variables", 80))
    effective_repair_rounds = int(repair_rounds if repair_rounds is not None else _policy_value("repair_rounds", 2))

    try:
        selected, llm_error = _run_step1_llm_with_repair(
            prompt=prompt,
            target_adam_dataset=target_adam_dataset,
            prompt_profile=prompt_profile,
            leakage_policy=leakage_policy,
            repair_rounds=effective_repair_rounds,
        )
        if not selected:
            if llm_error:
                print(f"LLM变量生成失败: {llm_error}")
            selected = fallback

        constrained = _constrain_variables(
            variables=selected,
            dataset_type=dataset_type,
            target_adam_dataset=target_adam_dataset,
            adam_spec_str=adam_spec_str,
            available_sdtm_columns=available_sdtm_columns,
            schema_hint_columns=schema_hint_columns,
            max_variables=max_variables,
        )
        if not constrained:
            constrained = _constrain_variables(
                variables=fallback,
                dataset_type=dataset_type,
                target_adam_dataset=target_adam_dataset,
                adam_spec_str=adam_spec_str,
                available_sdtm_columns=available_sdtm_columns,
                schema_hint_columns=schema_hint_columns,
                max_variables=max_variables,
            )
        return json.dumps(_serialize_variables(constrained), ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"LLM变量生成异常: {e}")
        constrained = _constrain_variables(
            variables=fallback,
            dataset_type=dataset_type,
            target_adam_dataset=target_adam_dataset,
            adam_spec_str=adam_spec_str,
            available_sdtm_columns=available_sdtm_columns,
            schema_hint_columns=schema_hint_columns,
            max_variables=max_variables,
        )
        return json.dumps(_serialize_variables(constrained), ensure_ascii=False, indent=2)
