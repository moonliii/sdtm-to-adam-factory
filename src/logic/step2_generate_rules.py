import re
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

from config import CHAT_MODEL_NAME
from src.logic.prompts.adam_step2_prompt import build_step2_prompt, build_step2_repair_prompt
from src.logic.step1_select_variables import _is_qs_derived_dataset
from src.utils.adam_policy_loader import load_rule_policy
from src.utils.llm_handler import call_llm
from src.utils.rag_system import RAGSystem
from src.utils.robust_json_parser import safe_json_loads
from src.utils.structured_parser import load_adam_spec_context


_DEFAULT_VARIABLE_ALIAS_GROUPS: Dict[str, List[str]] = {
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
}

_RULE_POLICY, RULE_POLICY_LOAD_STATUS = load_rule_policy()


def _normalize_alias_groups(raw: Any) -> Dict[str, List[str]]:
    if not isinstance(raw, dict):
        return {}
    normalized: Dict[str, List[str]] = {}
    for key, values in raw.items():
        canonical = re.sub(r"[^A-Za-z0-9_]", "", str(key or "")).upper()
        if not canonical:
            continue
        aliases: List[str] = []
        seen = set()
        for item in values if isinstance(values, list) else [values]:
            alias = re.sub(r"[^A-Za-z0-9_]", "", str(item or "")).upper()
            if not alias or alias in seen:
                continue
            seen.add(alias)
            aliases.append(alias)
        normalized[canonical] = aliases
    return normalized


VARIABLE_ALIAS_GROUPS: Dict[str, List[str]] = _normalize_alias_groups(
    _RULE_POLICY.get("variable_alias_groups", {})
) or _DEFAULT_VARIABLE_ALIAS_GROUPS


def _infer_adam_class(target_adam_dataset: str, adam_class: str = "") -> str:
    cls = (adam_class or "").strip().upper()
    if cls in {"ADSL", "BDS", "OCCDS"}:
        return cls
    return "ADSL" if (target_adam_dataset or "").strip().upper() == "ADSL" else "BDS"


def _normalize_var_name(var_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "", str(var_name or "")).upper()


def _domain_base(domain: str) -> str:
    dom = _normalize_var_name(domain)
    if not dom:
        return ""
    if dom in {"DS3", "DS4"}:
        return dom
    dom = re.sub(r"HQ$", "", dom)
    dom = re.sub(r"\d+$", "", dom)
    return dom


def _canonicalize_var_name(var_name: str) -> str:
    normalized = _normalize_var_name(var_name)
    if normalized in VARIABLE_ALIAS_GROUPS:
        return normalized
    for canonical, aliases in VARIABLE_ALIAS_GROUPS.items():
        if normalized in {_normalize_var_name(x) for x in aliases}:
            return canonical
    return normalized


def _candidate_source_domains(target_adam_dataset: str, available_sdtm: Dict[str, List[str]]) -> List[str]:
    domains = [str(k).upper() for k in available_sdtm.keys()]
    target = (target_adam_dataset or "").strip().upper()
    suffix = target[2:] if target.startswith("AD") and len(target) > 2 else ""
    if not suffix:
        return []

    candidates: List[str] = []
    seen = set()

    def add_domain(domain: str) -> None:
        d = str(domain).upper()
        if not d or d in seen:
            return
        seen.add(d)
        candidates.append(d)

    if suffix in domains:
        add_domain(suffix)
    base = _domain_base(suffix)
    for domain in domains:
        if _domain_base(domain) == base:
            add_domain(domain)
    return candidates


def _normalize_sdtm_columns(available_sdtm: Dict[str, List[str]]) -> Dict[str, List[str]]:
    normalized: Dict[str, List[str]] = {}
    for domain, cols in (available_sdtm or {}).items():
        dom = _normalize_var_name(domain)
        if not dom:
            continue
        normalized[dom] = []
        seen = set()
        for col in cols or []:
            c = _normalize_var_name(col)
            if c and c not in seen:
                seen.add(c)
                normalized[dom].append(c)
    return normalized


def _approved_variable_names(approved_variables: Sequence[Dict]) -> List[str]:
    names: List[str] = []
    seen = set()
    for row in approved_variables or []:
        if not isinstance(row, dict):
            continue
        name = _canonicalize_var_name(row.get("variable") or row.get("name"))
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _preferred_domains(target_adam_dataset: str, adam_class: str, available_sdtm: Dict[str, List[str]]) -> List[str]:
    domains = [str(k).upper() for k in available_sdtm.keys()]
    target = (target_adam_dataset or "").strip().upper()
    cls = _infer_adam_class(target_adam_dataset, adam_class)

    preferred: List[str] = []
    if cls == "ADSL":
        preferred.extend(["DM", "EX"])
    else:
        preferred.extend(_candidate_source_domains(target, available_sdtm))
        preferred.extend(["DM", "EX"])
    preferred.extend(domains)

    dedup: List[str] = []
    seen = set()
    for d in preferred:
        if d in seen:
            continue
        seen.add(d)
        dedup.append(d)
    return dedup


def _dataset_mapping_hint_text(target_adam_dataset: str, available_sdtm_columns: Dict[str, List[str]]) -> str:
    target = (target_adam_dataset or "").strip().upper()
    candidates = _candidate_source_domains(target, available_sdtm_columns)
    if not target.startswith("AD"):
        return "无（目标数据集不符合AD前缀命名）。"

    suffix = target[2:] if len(target) > 2 else ""
    if candidates:
        return (
            "本项目命名规律可优先按 AD前缀映射：ADxx -> xx（保留数字/HQ后缀）。"
            f" 当前 {target} 优先源域候选: {', '.join(candidates)}。"
            " 仅当关键字段缺失时，再使用DM/EX或其他辅助域。"
        )
    return (
        "本项目命名规律可优先按 AD前缀映射：ADxx -> xx（保留数字/HQ后缀）。"
        f" 当前 {target} 去前缀后为 {suffix}，未找到同名源域；请使用最接近业务域并说明原因。"
    )


def _merge_rag_context(rag_system: RAGSystem, queries: Sequence[str], k: int = 4, max_chars: int = 1500) -> str:
    if not rag_system:
        return ""
    chunks: List[str] = []
    seen = set()
    for query in queries:
        try:
            raw = rag_system.search(str(query), k=k)
        except Exception:
            continue
        for part in str(raw or "").split("\n---\n"):
            cleaned = " ".join(part.split())
            if len(cleaned) < 30:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            chunks.append(cleaned)
            if sum(len(x) for x in chunks) >= max_chars:
                break
        if sum(len(x) for x in chunks) >= max_chars:
            break
    return "\n---\n".join(chunks)[:max_chars]


def _extract_rule_source_pairs(rule_text: str) -> List[str]:
    pairs = re.findall(r"\b(?:SDTM\.)?([A-Z]{2,6})\.([A-Z][A-Z0-9_]*)\b", str(rule_text or "").upper())
    dedup = []
    seen = set()
    for domain, column in pairs:
        key = f"{domain}.{column}"
        if key in seen:
            continue
        seen.add(key)
        dedup.append(key)
    return dedup


def _validate_rule_against_sdtm(rule_text: str, available_sdtm_columns: Dict[str, List[str]]) -> bool:
    normalized = _normalize_sdtm_columns(available_sdtm_columns)
    if not normalized:
        return True
    refs = _extract_rule_source_pairs(rule_text)
    if not refs:
        return True
    for ref in refs:
        domain, column = ref.split(".", 1)
        if domain not in normalized:
            return False
        if column not in normalized[domain]:
            return False
    return True


def _qs_filter_guidance(target_adam_dataset: str) -> str:
    """为 QS 派生数据集生成过滤指导，注入到规则生成 Prompt 中。"""
    target = (target_adam_dataset or "").strip().upper()
    if not _is_qs_derived_dataset(target):
        return ""
    if "ADAS" in target:
        hint = "必须按 QSCAT 包含 'ADAS' 或按 QSTESTCD 过滤 ADAS-Cog 相关项目。"
    elif "CIBC" in target or "CIBIC" in target:
        hint = "必须按 QSCAT 包含 'CIBIC' 或按 QSTESTCD 过滤 CIBIC+ 相关项目。"
    elif "MMSE" in target:
        hint = "必须按 QSCAT 包含 'MMSE' 或按 QSTESTCD 过滤 MMSE 相关项目。"
    elif "NPI" in target:
        hint = "必须按 QSCAT 包含 'NPI' 或按 QSTESTCD 过滤 NPI 相关项目。"
    else:
        hint = "必须按 QSCAT 或 QSTESTCD 过滤到目标问卷类别，不得使用全部 QS 记录。"
    return (
        f"\n[QS 数据集过滤要求]\n"
        f"该数据集为 QS 派生数据集。{hint}\n"
        f"在规则中必须明确指定 QS 源域的过滤条件（QSCAT 或 QSTESTCD），"
        f"以避免行数爆炸。\n"
    )


class ADaMRuleExpert:
    """数据集感知的规则生成专家。"""

    STANDARD_RULES = {
        str(k).strip().upper(): str(v).strip()
        for k, v in (_RULE_POLICY.get("standard_rules", {}) or {}).items()
        if str(k).strip() and str(v).strip()
    }

    def _find_direct_source(self, var_name: str, preferred_domains: List[str], available_sdtm: Dict[str, List[str]]) -> str:
        for domain in preferred_domains:
            cols = [str(c).upper() for c in available_sdtm.get(domain, [])]
            if var_name in cols:
                return f"直接来自SDTM.{domain}.{var_name}。"
        return ""

    def get_rule_for_variable(
        self,
        var_name: str,
        target_adam_dataset: str,
        adam_class: str,
        available_sdtm: Dict[str, List[str]],
    ) -> str:
        normalized = _canonicalize_var_name(var_name)
        preferred = _preferred_domains(target_adam_dataset, adam_class, available_sdtm)

        if normalized in self.STANDARD_RULES:
            return self.STANDARD_RULES[normalized]

        direct = self._find_direct_source(normalized, preferred, available_sdtm)
        if direct:
            return direct

        if normalized.endswith("FL"):
            return (
                f"{normalized}为标志变量，按SAP定义条件置'Y'，不满足置'N'；"
                "优先使用可用源域事件/治疗窗口信息进行判定。"
            )

        if normalized in {"BASE", "CHG", "PCHG"}:
            return (
                f"{normalized}由基线与当前分析值推导：BASE=基线值，CHG=AVAL-BASE，"
                "PCHG=CHG/BASE*100（BASE=0或缺失时置缺失）。"
            )

        if "DT" in normalized or normalized.endswith("DY"):
            return (
                f"{normalized}从最相关源域日期字段转换，"
                "并结合参考起始日期推导相对天数（如ADY）。"
            )

        return f"需要结合SAP与{target_adam_dataset}业务语义，定义{normalized}的推导规则。"


def get_mapping_rules(
    rag_system: RAGSystem,
    sdtm_definitions_str: str,
    approved_variables: List[Dict],
    available_sdtm_columns: Dict[str, List[str]],
    target_adam_dataset: str = "",
    adam_class: str = "",
    adam_spec_str: str = "",
    on_progress: Callable[[int, int], None] = None,
    schema_hint_columns: Sequence[str] = (),
    include_dsl: bool = False,
    prompt_profile: str = "thesis_v1",
    leakage_policy: str = "list_only",
    repair_rounds: int = 2,
) -> Dict[str, Any]:
    """批量生成所有变量的推导规则，并补齐缺失规则。"""
    target = (target_adam_dataset or "").strip().upper()
    cls = _infer_adam_class(target, adam_class)
    if not adam_spec_str:
        adam_spec_str = load_adam_spec_context(target, cls)

    normalized_approved = _approved_variable_names(approved_variables)
    if not normalized_approved:
        return {"legacy_rules": {}, "dsl_rules": {}} if include_dsl else {}

    rules_text: Dict[str, str] = {}
    rules_dsl: Dict[str, Dict[str, Any]] = {}
    try:
        rules_text, rules_dsl = _generate_rules_batch(
            rag_system=rag_system,
            sdtm_definitions_str=sdtm_definitions_str,
            approved_variable_names=normalized_approved,
            available_sdtm_columns=available_sdtm_columns,
            target_adam_dataset=target,
            adam_class=cls,
            adam_spec_str=adam_spec_str,
            schema_hint_columns=schema_hint_columns,
            on_progress=on_progress,
            prompt_profile=prompt_profile,
            leakage_policy=leakage_policy,
            repair_rounds=repair_rounds,
        )
    except Exception as e:
        print(f"批量生成失败，将进行规则补齐: {e}")

    completed_text, completed_dsl = _complete_missing_rules(
        existing_rules=rules_text,
        existing_dsl_rules=rules_dsl,
        approved_variable_names=normalized_approved,
        rag_system=rag_system,
        sdtm_definitions_str=sdtm_definitions_str,
        available_sdtm_columns=available_sdtm_columns,
        target_adam_dataset=target,
        adam_class=cls,
        adam_spec_str=adam_spec_str,
        on_progress=on_progress,
        prompt_profile=prompt_profile,
        leakage_policy=leakage_policy,
    )
    if include_dsl:
        return {"legacy_rules": completed_text, "dsl_rules": completed_dsl}
    return completed_text


def _normalize_dsl_rule(
    var_name: str,
    raw_dsl: Any,
    rule_text: str,
    available_sdtm_columns: Dict[str, List[str]],
) -> Dict[str, Any]:
    available_column_names = {
        _normalize_var_name(col)
        for cols in (available_sdtm_columns or {}).values()
        for col in (cols or [])
        if _normalize_var_name(col)
    }

    def _normalize_key_tokens(value: Any) -> List[str]:
        if isinstance(value, str):
            tokens = [x.strip() for x in re.split(r"[,;\s]+", value) if x.strip()]
        elif isinstance(value, list):
            tokens = [str(x).strip() for x in value if str(x).strip()]
        else:
            tokens = []
        out: List[str] = []
        seen = set()
        for token in tokens:
            key = _normalize_var_name(token)
            if not key or key in seen:
                continue
            if key not in available_column_names and key not in {
                "USUBJID", "SUBJID", "PARAMCD", "PARAM", "ADT", "ADY", "AVISIT", "AVISITN", "ASEQ", "VISITNUM"
            }:
                continue
            seen.add(key)
            out.append(key)
        return out

    default_rule = {
        "op": "derive",
        "sources": _extract_rule_source_pairs(rule_text),
        "keys": ["USUBJID"],
        "transform": "",
        "aggregate": "",
        "default_value": None,
        "null_policy": "propagate",
        "target": var_name,
    }
    if not isinstance(raw_dsl, dict):
        if var_name.endswith("FL"):
            default_rule["op"] = "flag"
            default_rule["default_value"] = "N"
            default_rule["transform"] = "normalize_flag"
        elif var_name in {"ADT", "TRTSDT", "TRTEDT", "ASTDT", "AENDT"}:
            default_rule["op"] = "date_parse"
            default_rule["transform"] = "to_yyyy_mm_dd"
        return default_rule

    op = str(raw_dsl.get("op", "derive")).strip().lower().replace("-", "_") or "derive"
    op_allowed = {"copy", "derive", "flag", "aggregate", "metadata", "constant", "date_parse"}
    if op not in op_allowed:
        op = "derive"
    transform = str(raw_dsl.get("transform", "") or raw_dsl.get("expression", "")).strip()
    aggregate = str(raw_dsl.get("aggregate", "")).strip().lower()
    default_value = raw_dsl.get("default_value", None)
    null_policy = str(raw_dsl.get("null_policy", "propagate")).strip().lower() or "propagate"
    sources_raw = raw_dsl.get("sources", [])
    if isinstance(sources_raw, str):
        sources_raw = [x.strip() for x in re.split(r"[,;\s]+", sources_raw) if x.strip()]
    if not isinstance(sources_raw, list):
        sources_raw = []
    sources = [str(x).strip().upper() for x in sources_raw if str(x).strip()]
    if not sources:
        sources = _extract_rule_source_pairs(rule_text)

    normalized = _normalize_sdtm_columns(available_sdtm_columns)
    valid_sources = []
    for src in sources:
        if "." not in src:
            continue
        domain, column = src.split(".", 1)
        if domain in normalized and column in normalized[domain]:
            valid_sources.append(f"{domain}.{column}")

    keys = _normalize_key_tokens(raw_dsl.get("keys", []))
    if not keys:
        if var_name in {"STUDYID", "USUBJID", "SUBJID"}:
            keys = ["USUBJID"]
        elif var_name in {"PARAMCD", "PARAM", "AVAL", "BASE", "CHG", "PCHG", "ABLFL"}:
            keys = ["USUBJID", "PARAMCD", "ADT"]
        else:
            keys = ["USUBJID"]

    if var_name.endswith("FL") and not transform:
        transform = "normalize_flag"
    if var_name.endswith("DT") and not transform:
        transform = "to_yyyy_mm_dd"
    if var_name == "PCHG" and not transform:
        transform = "numeric"

    return {
        "op": op,
        "sources": valid_sources,
        "keys": keys,
        "transform": transform,
        "aggregate": aggregate,
        "default_value": default_value,
        "null_policy": null_policy,
        "target": var_name,
    }


def _parse_step2_payload(
    payload: Any,
    approved_variable_names: List[str],
    available_sdtm_columns: Dict[str, List[str]],
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]], str]:
    approved_set = set(approved_variable_names)
    text_rules: Dict[str, str] = {}
    dsl_rules: Dict[str, Dict[str, Any]] = {}

    rows: List[Dict[str, Any]] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("rules"), list):
            rows = [x for x in payload.get("rules", []) if isinstance(x, dict)]
        else:
            # 兼容旧输出：{var: rule_text}
            rows = [{"variable": k, "rule_text": v} for k, v in payload.items()]
    elif isinstance(payload, list):
        rows = [x for x in payload if isinstance(x, dict)]
    else:
        return {}, {}, "step2 payload must be object or array"

    if not rows:
        return {}, {}, "step2 empty rules"

    for item in rows:
        variable = _canonicalize_var_name(item.get("variable") or item.get("target_variable"))
        if variable not in approved_set:
            variable = _normalize_var_name(item.get("variable") or item.get("target_variable"))
        if variable not in approved_set:
            continue

        rule_text = str(item.get("rule_text") or item.get("mapping_logic") or item.get("rule") or "").strip()
        if not rule_text:
            continue
        if not _validate_rule_against_sdtm(rule_text, available_sdtm_columns):
            continue

        text_rules[variable] = rule_text
        dsl_rules[variable] = _normalize_dsl_rule(
            var_name=variable,
            raw_dsl=item.get("rule_dsl", {}),
            rule_text=rule_text,
            available_sdtm_columns=available_sdtm_columns,
        )

    if not text_rules:
        return {}, {}, "step2 no valid rules after validation"
    return text_rules, dsl_rules, ""


def _run_step2_llm_with_repair(
    *,
    prompt: str,
    target_adam_dataset: str,
    approved_variable_names: List[str],
    available_sdtm_columns: Dict[str, List[str]],
    prompt_profile: str,
    leakage_policy: str,
    repair_rounds: int,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]], str]:
    attempts = max(0, int(repair_rounds)) + 1
    current_prompt = prompt
    last_error = ""
    last_response = ""

    for attempt in range(attempts):
        response = call_llm(current_prompt, is_json_output=True, model_name=CHAT_MODEL_NAME, temperature=0.1)
        last_response = response
        parsed, success, error_msg = safe_json_loads(response)
        if not success:
            last_error = f"json_parse_error: {error_msg}"
        else:
            text_rules, dsl_rules, parse_error = _parse_step2_payload(
                payload=parsed,
                approved_variable_names=approved_variable_names,
                available_sdtm_columns=available_sdtm_columns,
            )
            if not parse_error and text_rules:
                return text_rules, dsl_rules, ""
            last_error = parse_error or "step2_unknown_parse_error"

        if attempt < attempts - 1:
            current_prompt = build_step2_repair_prompt(
                prompt_profile=prompt_profile,
                leakage_policy=leakage_policy,
                target_adam_dataset=target_adam_dataset,
                validation_error=last_error,
                previous_output=last_response[:4000],
            )

    return {}, {}, last_error or "step2_unknown_error"


def _generate_rules_batch(
    rag_system: RAGSystem,
    sdtm_definitions_str: str,
    approved_variable_names: List[str],
    available_sdtm_columns: Dict[str, List[str]],
    target_adam_dataset: str,
    adam_class: str,
    adam_spec_str: str,
    schema_hint_columns: Sequence[str] = (),
    on_progress: Callable[[int, int], None] = None,
    prompt_profile: str = "thesis_v1",
    leakage_policy: str = "list_only",
    repair_rounds: int = 2,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    if not approved_variable_names:
        return {}, {}

    sdtm_fields_detail = "\n".join(
        [f"{str(domain).upper()}域字段: {', '.join([str(c).upper() for c in cols])}" for domain, cols in available_sdtm_columns.items()]
    )
    context = _merge_rag_context(
        rag_system=rag_system,
        queries=[
            f"{target_adam_dataset} variable derivation mapping",
            f"{target_adam_dataset} cdisc adam derivation examples",
            f"{target_adam_dataset} population flag derivation",
        ],
        k=4,
        max_chars=4000,
    )
    alias_hint_lines = []
    for canonical, aliases in VARIABLE_ALIAS_GROUPS.items():
        alias_hint_lines.append(f"- {canonical}: {', '.join(aliases)}")
    mapping_hint = _dataset_mapping_hint_text(target_adam_dataset, available_sdtm_columns)
    mapping_hint = f"{mapping_hint}{_qs_filter_guidance(target_adam_dataset)}"
    prompt = build_step2_prompt(
        prompt_profile=prompt_profile,
        leakage_policy=leakage_policy,
        target_adam_dataset=target_adam_dataset,
        adam_class=adam_class,
        approved_variable_names=", ".join(approved_variable_names),
        mapping_hint=mapping_hint,
        sdtm_fields_detail=sdtm_fields_detail,
        alias_hints="\n".join(alias_hint_lines),
        sdtm_definitions_str=sdtm_definitions_str,
        adam_spec_str=adam_spec_str,
        sap_context=context,
    )

    if on_progress:
        on_progress(1, 1)

    text_rules, dsl_rules, error_msg = _run_step2_llm_with_repair(
        prompt=prompt,
        target_adam_dataset=target_adam_dataset,
        approved_variable_names=approved_variable_names,
        available_sdtm_columns=available_sdtm_columns,
        prompt_profile=prompt_profile,
        leakage_policy=leakage_policy,
        repair_rounds=repair_rounds,
    )
    if error_msg:
        print(f"批量生成解析失败: {error_msg}")
    return text_rules, dsl_rules


def _complete_missing_rules(
    existing_rules: Dict[str, str],
    existing_dsl_rules: Dict[str, Dict[str, Any]],
    approved_variable_names: List[str],
    rag_system: RAGSystem,
    sdtm_definitions_str: str,
    available_sdtm_columns: Dict[str, List[str]],
    target_adam_dataset: str,
    adam_class: str,
    adam_spec_str: str,
    on_progress: Callable[[int, int], None] = None,
    prompt_profile: str = "thesis_v1",
    leakage_policy: str = "list_only",
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    expert = ADaMRuleExpert()
    rules = {str(k).upper(): str(v).strip() for k, v in (existing_rules or {}).items() if str(k).strip() and str(v).strip()}
    dsl_rules = {str(k).upper(): dict(v) for k, v in (existing_dsl_rules or {}).items() if str(k).strip() and isinstance(v, dict)}
    approved_set = set(approved_variable_names)

    # 对已有规则做一次过滤，防止不在目标集中的键混入。
    rules = {k: v for k, v in rules.items() if k in approved_set}
    dsl_rules = {k: v for k, v in dsl_rules.items() if k in approved_set}

    total_vars = max(1, len(approved_variable_names))
    for idx, var_name in enumerate(approved_variable_names):
        if var_name in rules:
            if on_progress:
                on_progress(idx + 1, total_vars)
            continue

        rule = expert.get_rule_for_variable(
            var_name=var_name,
            target_adam_dataset=target_adam_dataset,
            adam_class=adam_class,
            available_sdtm=available_sdtm_columns,
        )
        if rule.startswith("需要结合SAP与"):
            rule = _generate_custom_rule(
                var_name=var_name,
                target_adam_dataset=target_adam_dataset,
                adam_class=adam_class,
                available_sdtm=available_sdtm_columns,
                rag_system=rag_system,
                adam_spec_str=adam_spec_str,
                sdtm_definitions_str=sdtm_definitions_str,
                prompt_profile=prompt_profile,
                leakage_policy=leakage_policy,
            )
        rules[var_name] = rule
        dsl_rules[var_name] = _normalize_dsl_rule(
            var_name=var_name,
            raw_dsl=dsl_rules.get(var_name, {}),
            rule_text=rule,
            available_sdtm_columns=available_sdtm_columns,
        )
        if on_progress:
            on_progress(idx + 1, total_vars)
    return rules, dsl_rules


def _generate_custom_rule(
    var_name: str,
    target_adam_dataset: str,
    adam_class: str,
    available_sdtm: Dict[str, List[str]],
    rag_system: RAGSystem,
    adam_spec_str: str,
    sdtm_definitions_str: str,
    prompt_profile: str = "thesis_v1",
    leakage_policy: str = "list_only",
) -> str:
    combined_context = _merge_rag_context(
        rag_system=rag_system,
        queries=[
            f"{target_adam_dataset} {var_name} derivation",
            f"{var_name} CDISC ADaM rule",
            f"{target_adam_dataset} {var_name} SAP",
        ],
        k=3,
        max_chars=1200,
    )

    sdtm_fields_detail = "\n".join(
        [f"{str(domain).upper()}域字段: {', '.join([str(c).upper() for c in cols])}" for domain, cols in available_sdtm.items()]
    )
    mapping_hint = _dataset_mapping_hint_text(target_adam_dataset, available_sdtm)
    mapping_hint = f"{mapping_hint}{_qs_filter_guidance(target_adam_dataset)}"

    prompt = build_step2_prompt(
        prompt_profile=prompt_profile,
        leakage_policy=leakage_policy,
        target_adam_dataset=target_adam_dataset,
        adam_class=adam_class,
        approved_variable_names=var_name,
        mapping_hint=mapping_hint,
        sdtm_fields_detail=sdtm_fields_detail,
        alias_hints="",
        sdtm_definitions_str=sdtm_definitions_str,
        adam_spec_str=adam_spec_str,
        sap_context=combined_context,
    )

    try:
        response = call_llm(prompt, is_json_output=True, model_name=CHAT_MODEL_NAME, temperature=0.1)
        parsed, success, _ = safe_json_loads(response)
        if success:
            parsed_text, _, _ = _parse_step2_payload(
                payload=parsed,
                approved_variable_names=[var_name],
                available_sdtm_columns=available_sdtm,
            )
            if var_name in parsed_text:
                rule = parsed_text[var_name]
            else:
                rule = ""
        else:
            rule = ""
        if len(rule) < 16:
            return f"{var_name}：根据SAP定义并结合可用SDTM字段推导，缺失值保持为空。"
        if not _validate_rule_against_sdtm(rule, available_sdtm):
            return f"{var_name}：基于可用SDTM同名/近义字段推导，缺失值保持为空。"
        return rule
    except Exception as e:
        return f"{var_name}：规则生成失败({e})，请人工补充。"
