import json
import os
from typing import List, Dict, Any, Optional, Tuple
import re

from src.utils.llm_handler import call_llm
from src.utils.adam_policy_loader import load_planning_policy
from src.utils.rag_system import RAGSystem
from config import CHAT_MODEL_NAME
from src.logic.step1_select_variables import _infer_dataset_type


ADAM_SDTM_ONE_TO_ONE_MAP: List[Dict[str, str]] = [
    {"adam_dataset": "ADSL", "sdtm_domain": "SL", "adam_class": "ADSL"},
    {"adam_dataset": "ADSL2", "sdtm_domain": "SL2", "adam_class": "ADSL"},
    {"adam_dataset": "ADSL3", "sdtm_domain": "SL3", "adam_class": "ADSL"},
    {"adam_dataset": "ADSL4", "sdtm_domain": "SL4", "adam_class": "ADSL"},
    {"adam_dataset": "ADSLL", "sdtm_domain": "SL", "adam_class": "ADSL"},
    {"adam_dataset": "ADACR", "sdtm_domain": "ACR", "adam_class": "BDS"},
    {"adam_dataset": "ADACR2", "sdtm_domain": "ACR2", "adam_class": "BDS"},
    {"adam_dataset": "ADACR3", "sdtm_domain": "ACR3", "adam_class": "BDS"},
    {"adam_dataset": "ADAE", "sdtm_domain": "AE", "adam_class": "OCCDS"},
    {"adam_dataset": "ADAEHQ", "sdtm_domain": "AEHQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADANS", "sdtm_domain": "ANS", "adam_class": "BDS"},
    {"adam_dataset": "ADBM", "sdtm_domain": "BM", "adam_class": "BDS"},
    {"adam_dataset": "ADCLTR", "sdtm_domain": "CLTR", "adam_class": "BDS"},
    {"adam_dataset": "ADCLTR2", "sdtm_domain": "CLTR2", "adam_class": "BDS"},
    {"adam_dataset": "ADCM", "sdtm_domain": "CM", "adam_class": "OCCDS"},
    {"adam_dataset": "ADCMHQ", "sdtm_domain": "CMHQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADCO", "sdtm_domain": "CO", "adam_class": "OCCDS"},
    {"adam_dataset": "ADCOM", "sdtm_domain": "COM", "adam_class": "OCCDS"},
    {"adam_dataset": "ADDC", "sdtm_domain": "DC", "adam_class": "BDS"},
    {"adam_dataset": "ADDC2", "sdtm_domain": "DC2", "adam_class": "BDS"},
    {"adam_dataset": "ADDE", "sdtm_domain": "DE", "adam_class": "BDS"},
    {"adam_dataset": "ADDEHQ", "sdtm_domain": "DEHQ", "adam_class": "BDS"},
    {"adam_dataset": "ADDM", "sdtm_domain": "DM", "adam_class": "BDS"},
    {"adam_dataset": "ADDS", "sdtm_domain": "DS", "adam_class": "OCCDS"},
    {"adam_dataset": "ADDS3", "sdtm_domain": "DS3", "adam_class": "BDS"},
    {"adam_dataset": "ADDS4", "sdtm_domain": "DS4", "adam_class": "BDS"},
    {"adam_dataset": "ADDV", "sdtm_domain": "DV", "adam_class": "BDS"},
    {"adam_dataset": "ADDVHQ", "sdtm_domain": "DVHQ", "adam_class": "BDS"},
    {"adam_dataset": "ADECD", "sdtm_domain": "ECD", "adam_class": "BDS"},
    {"adam_dataset": "ADECD2", "sdtm_domain": "ECD2", "adam_class": "BDS"},
    {"adam_dataset": "ADEG", "sdtm_domain": "EG", "adam_class": "BDS"},
    {"adam_dataset": "ADEOCT", "sdtm_domain": "EOCT", "adam_class": "BDS"},
    {"adam_dataset": "ADEOCT2", "sdtm_domain": "EOCT2", "adam_class": "BDS"},
    {"adam_dataset": "ADEOCT3", "sdtm_domain": "EOCT3", "adam_class": "BDS"},
    {"adam_dataset": "ADEOCT4", "sdtm_domain": "EOCT4", "adam_class": "BDS"},
    {"adam_dataset": "ADIE", "sdtm_domain": "IE", "adam_class": "OCCDS"},
    {"adam_dataset": "ADII", "sdtm_domain": "II", "adam_class": "BDS"},
    {"adam_dataset": "ADIL", "sdtm_domain": "IL", "adam_class": "BDS"},
    {"adam_dataset": "ADLBBB", "sdtm_domain": "LBBB", "adam_class": "BDS"},
    {"adam_dataset": "ADLBBHCG", "sdtm_domain": "LBBHCG", "adam_class": "BDS"},
    {"adam_dataset": "ADLBBR", "sdtm_domain": "LBBR", "adam_class": "BDS"},
    {"adam_dataset": "ADLBCG", "sdtm_domain": "LBCG", "adam_class": "BDS"},
    {"adam_dataset": "ADLBSER", "sdtm_domain": "LBSER", "adam_class": "BDS"},
    {"adam_dataset": "ADLBUR", "sdtm_domain": "LBUR", "adam_class": "BDS"},
    {"adam_dataset": "ADLCV", "sdtm_domain": "LCV", "adam_class": "BDS"},
    {"adam_dataset": "ADMD", "sdtm_domain": "MD", "adam_class": "BDS"},
    {"adam_dataset": "ADMH", "sdtm_domain": "MH", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH2", "sdtm_domain": "MH2", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH5", "sdtm_domain": "MH5", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH5HQ", "sdtm_domain": "MH5HQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH6", "sdtm_domain": "MH6", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH6HQ", "sdtm_domain": "MH6HQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH7", "sdtm_domain": "MH7", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMH7HQ", "sdtm_domain": "MH7HQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMHHQ", "sdtm_domain": "MHHQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADMO", "sdtm_domain": "MO", "adam_class": "BDS"},
    {"adam_dataset": "ADMO2", "sdtm_domain": "MO2", "adam_class": "BDS"},
    {"adam_dataset": "ADMO3", "sdtm_domain": "MO3", "adam_class": "BDS"},
    {"adam_dataset": "ADMO4", "sdtm_domain": "MO4", "adam_class": "BDS"},
    {"adam_dataset": "ADMO5", "sdtm_domain": "MO5", "adam_class": "BDS"},
    {"adam_dataset": "ADNC", "sdtm_domain": "NC", "adam_class": "BDS"},
    {"adam_dataset": "ADNC2", "sdtm_domain": "NC2", "adam_class": "BDS"},
    {"adam_dataset": "ADNC3", "sdtm_domain": "NC3", "adam_class": "BDS"},
    {"adam_dataset": "ADOO", "sdtm_domain": "OO", "adam_class": "BDS"},
    {"adam_dataset": "ADOO2", "sdtm_domain": "OO2", "adam_class": "BDS"},
    {"adam_dataset": "ADOO3", "sdtm_domain": "OO3", "adam_class": "BDS"},
    {"adam_dataset": "ADPD", "sdtm_domain": "PD", "adam_class": "BDS"},
    {"adam_dataset": "ADPD2", "sdtm_domain": "PD2", "adam_class": "BDS"},
    {"adam_dataset": "ADPR", "sdtm_domain": "PR", "adam_class": "OCCDS"},
    {"adam_dataset": "ADPR2", "sdtm_domain": "PR2", "adam_class": "OCCDS"},
    {"adam_dataset": "ADPR3", "sdtm_domain": "PR3", "adam_class": "OCCDS"},
    {"adam_dataset": "ADPR4", "sdtm_domain": "PR4", "adam_class": "OCCDS"},
    {"adam_dataset": "ADQRS", "sdtm_domain": "QRS", "adam_class": "BDS"},
    {"adam_dataset": "ADREOP", "sdtm_domain": "REOP", "adam_class": "OCCDS"},
    {"adam_dataset": "ADREOPHQ", "sdtm_domain": "REOPHQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADSAE", "sdtm_domain": "SAE", "adam_class": "OCCDS"},
    {"adam_dataset": "ADSAEHQ", "sdtm_domain": "SAEHQ", "adam_class": "OCCDS"},
    {"adam_dataset": "ADSE", "sdtm_domain": "SE", "adam_class": "BDS"},
    {"adam_dataset": "ADSO", "sdtm_domain": "SO", "adam_class": "BDS"},
    {"adam_dataset": "ADSO2", "sdtm_domain": "SO2", "adam_class": "BDS"},
    {"adam_dataset": "ADSO3", "sdtm_domain": "SO3", "adam_class": "BDS"},
    {"adam_dataset": "ADSV", "sdtm_domain": "SV", "adam_class": "BDS"},
    {"adam_dataset": "ADSV2", "sdtm_domain": "SV2", "adam_class": "BDS"},
    {"adam_dataset": "ADSV2HQ", "sdtm_domain": "SV2HQ", "adam_class": "BDS"},
    {"adam_dataset": "ADSV3", "sdtm_domain": "SV3", "adam_class": "BDS"},
    {"adam_dataset": "ADSV4", "sdtm_domain": "SV4", "adam_class": "BDS"},
    {"adam_dataset": "ADSV5", "sdtm_domain": "SV5", "adam_class": "BDS"},
    {"adam_dataset": "ADVA", "sdtm_domain": "VA", "adam_class": "BDS"},
    {"adam_dataset": "ADVE", "sdtm_domain": "VE", "adam_class": "BDS"},
    {"adam_dataset": "ADVIS", "sdtm_domain": "VIS", "adam_class": "BDS"},
    {"adam_dataset": "ADVIS2", "sdtm_domain": "VIS2", "adam_class": "BDS"},
    {"adam_dataset": "ADVIS3", "sdtm_domain": "VIS3", "adam_class": "BDS"},
    {"adam_dataset": "ADVS", "sdtm_domain": "VS", "adam_class": "BDS"},
]

def _build_fine_grained_specs(
    one_to_one_map: List[Dict[str, str]],
) -> Tuple[List[str], Dict[str, List[Dict[str, str]]]]:
    order = [str(item.get("adam_dataset", "")).strip().upper() for item in one_to_one_map if str(item.get("adam_dataset", "")).strip()]
    specs: Dict[str, List[Dict[str, str]]] = {}
    for item in one_to_one_map:
        source = str(item.get("sdtm_domain", "")).strip().upper()
        if not source:
            continue
        specs.setdefault(source, []).append(
            {
                "adam_dataset": str(item.get("adam_dataset", "")).strip().upper(),
                "adam_class": str(item.get("adam_class", "")).strip().upper(),
            }
        )
    return order, specs


FINE_GRAINED_ORDER, FINE_GRAINED_DATASET_SPECS = _build_fine_grained_specs(ADAM_SDTM_ONE_TO_ONE_MAP)


def _normalize_domain(domain: str) -> str:
    return str(domain or "").strip().upper()


def _domain_base(domain: str) -> str:
    dom = _normalize_domain(domain)
    if not dom:
        return ""
    # DS3/DS4保留独立含义，其余数字后缀统一归并到主域。
    if dom in {"DS3", "DS4"}:
        return dom
    dom = re.sub(r"HQ$", "", dom)
    dom = re.sub(r"\d+$", "", dom)
    return dom


def _build_domain_groups(available_sdtm_domains: List[str]) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for domain in available_sdtm_domains or []:
        dom_up = _normalize_domain(domain)
        base = _domain_base(dom_up)
        if not base:
            continue
        groups.setdefault(base, [])
        if dom_up not in groups[base]:
            groups[base].append(dom_up)
    for base in list(groups.keys()):
        groups[base] = sorted(groups[base])
    return groups


def _primary_required_domain_for_dataset(dataset: str, groups: Dict[str, List[str]]) -> str:
    ds = _normalize_domain(dataset)
    if not ds:
        return ""

    suffix = ds[2:] if ds.startswith("AD") and len(ds) > 2 else ""
    if not suffix:
        return ""
    base = _domain_base(suffix)
    matched = groups.get(base, [])
    if not matched:
        return ""
    if suffix in matched:
        return suffix
    return matched[0]


def _order_required_sdtm(dataset: str, required_sdtm: List[str], groups: Dict[str, List[str]]) -> List[str]:
    cleaned: List[str] = []
    seen = set()
    for dom in required_sdtm or []:
        d = _normalize_domain(dom)
        if not d or d in seen:
            continue
        seen.add(d)
        cleaned.append(d)
    if not cleaned:
        return cleaned

    primary = _primary_required_domain_for_dataset(dataset, groups)
    if primary and primary in cleaned:
        others = sorted([d for d in cleaned if d != primary])
        return [primary] + others
    return sorted(cleaned)


def _build_fine_grained_candidates(available_sdtm_domains: List[str]) -> List[Dict[str, Any]]:
    groups = _build_domain_groups(available_sdtm_domains)
    available_exact = sorted({_normalize_domain(x) for x in (available_sdtm_domains or []) if _normalize_domain(x)})
    available_set = set(available_exact)
    candidates: Dict[str, Dict[str, Any]] = {}

    for source_domain, specs in FINE_GRAINED_DATASET_SPECS.items():
        source = _normalize_domain(source_domain)
        if source not in available_set:
            continue
        required_domain = source
        for spec in specs:
            ds = _normalize_domain(spec.get("adam_dataset"))
            if not ds:
                continue
            row = candidates.get(ds)
            if not row:
                row = {
                    "adam_dataset": ds,
                    "adam_class": _normalize_domain(spec.get("adam_class")) or ("ADSL" if ds == "ADSL" else "BDS"),
                    "required_sdtm": [],
                    "dependencies": [] if ds == "ADSL" else ["ADSL"],
                    "reason": "基于可用SDTM域的细粒度候选。",
                }
                candidates[ds] = row
            if required_domain not in row["required_sdtm"]:
                row["required_sdtm"].append(required_domain)

    # ADSL为强制基础集。
    if "ADSL" not in candidates:
        sl_matched = ["SL"] if "SL" in available_set else groups.get("SL", [])
        candidates["ADSL"] = {
            "adam_dataset": "ADSL",
            "adam_class": "ADSL",
            "required_sdtm": sl_matched if sl_matched else ["SL"],
            "dependencies": [],
            "reason": "基础受试者级数据集。",
        }

    ordered: List[Dict[str, Any]] = []
    seen = set()
    for ds in FINE_GRAINED_ORDER:
        if ds in candidates:
            row = candidates[ds]
            row["required_sdtm"] = _order_required_sdtm(ds, row.get("required_sdtm", []), groups)
            ordered.append(row)
            seen.add(ds)
    for ds in sorted(candidates.keys()):
        if ds in seen:
            continue
        row = candidates[ds]
        row["required_sdtm"] = _order_required_sdtm(ds, row.get("required_sdtm", []), groups)
        ordered.append(row)
    return ordered

# ---------------------------------------------------------------------------
# Multi-source SDTM domain inference (used by reference-driven plan builder)
# ---------------------------------------------------------------------------

# Datasets that require multiple SDTM source domains
_MULTI_SOURCE_SDTM: Dict[str, List[str]] = {
    "ADTTE":  ["DM", "DS", "AE"],
    "ADTTE2": ["DM", "DS", "AE"],
}

# Datasets whose primary source domain differs from the AD→xx naming rule
_PRIMARY_SOURCE_OVERRIDE: Dict[str, str] = {
    "ADSL":     "DM",
    "ADSL2":    "DM",
    "ADSL3":    "DM",
    "ADSL4":    "DM",
    "ADSLL":    "DM",
    "ADLBC":    "LB",
    "ADLBH":    "LB",
    "ADLBHY":   "LB",
    "ADQSADAS": "QS",
    "ADQSCIBC": "QS",
    "ADQSNPIX": "QS",
}


def _normalize_one_to_one_map(raw: Any) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        adam_dataset = str(item.get("adam_dataset", "")).strip().upper()
        sdtm_domain = str(item.get("sdtm_domain", "")).strip().upper()
        adam_class = str(item.get("adam_class", "")).strip().upper()
        if not adam_dataset or not sdtm_domain:
            continue
        rows.append(
            {
                "adam_dataset": adam_dataset,
                "sdtm_domain": sdtm_domain,
                "adam_class": adam_class or ("ADSL" if adam_dataset == "ADSL" else "BDS"),
            }
        )
    return rows


def _normalize_string_dict(raw: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        key = str(k or "").strip().upper()
        value = str(v or "").strip().upper()
        if not key or not value:
            continue
        out[key] = value
    return out


def _normalize_multi_source_dict(raw: Any) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        key = str(k or "").strip().upper()
        if not key:
            continue
        vals: List[str] = []
        seen = set()
        for item in (v if isinstance(v, list) else [v]):
            domain = str(item or "").strip().upper()
            if not domain or domain in seen:
                continue
            seen.add(domain)
            vals.append(domain)
        if vals:
            out[key] = vals
    return out


_PLANNING_POLICY, PLANNING_POLICY_LOAD_STATUS = load_planning_policy()
_POLICY_ONE_TO_ONE_MAP = _normalize_one_to_one_map(_PLANNING_POLICY.get("adam_sdtm_one_to_one_map", []))
_POLICY_MULTI_SOURCE = _normalize_multi_source_dict(_PLANNING_POLICY.get("multi_source_sdtm", {}))
_POLICY_PRIMARY_OVERRIDE = _normalize_string_dict(_PLANNING_POLICY.get("primary_source_override", {}))

if _POLICY_ONE_TO_ONE_MAP:
    ADAM_SDTM_ONE_TO_ONE_MAP = _POLICY_ONE_TO_ONE_MAP
if _POLICY_MULTI_SOURCE:
    _MULTI_SOURCE_SDTM = _POLICY_MULTI_SOURCE
if _POLICY_PRIMARY_OVERRIDE:
    _PRIMARY_SOURCE_OVERRIDE = _POLICY_PRIMARY_OVERRIDE

FINE_GRAINED_ORDER, FINE_GRAINED_DATASET_SPECS = _build_fine_grained_specs(ADAM_SDTM_ONE_TO_ONE_MAP)


def _infer_required_sdtm_for_dataset(
    dataset: str,
    available_domains: set,
) -> List[str]:
    """Infer the required SDTM source domains for a given ADaM dataset.

    Handles multi-source datasets (e.g. ADTTE → DM+DS+AE) and datasets
    whose primary source domain does not follow the simple AD→xx rule
    (e.g. ADLBC → LB, ADSL → DM).
    """
    ds = _normalize_domain(dataset)
    if not ds:
        return []

    # 1) Check explicit multi-source mapping
    if ds in _MULTI_SOURCE_SDTM:
        return [d for d in _MULTI_SOURCE_SDTM[ds] if d in available_domains]

    # 2) Check primary-source override
    if ds in _PRIMARY_SOURCE_OVERRIDE:
        primary = _PRIMARY_SOURCE_OVERRIDE[ds]
        return [primary] if primary in available_domains else []

    # 3) Default: derive from AD-prefix naming convention (ADxx → xx)
    source_hint = ds[2:] if ds.startswith("AD") and len(ds) > 2 else ""
    if source_hint and source_hint in available_domains:
        return [source_hint]

    # 4) Try base domain (strip numeric/HQ suffix)
    base = _domain_base(source_hint) if source_hint else ""
    if base and base in available_domains:
        return [base]

    return []


def _build_candidates_from_reference(
    reference_adam_dir: str,
    available_sdtm_domains: List[str],
) -> List[Dict[str, Any]]:
    """Build candidate ADaM dataset list by scanning a reference ADaM directory.

    Supports both .xpt and .sas7bdat files.  When the same dataset name
    exists in both formats, SAS7BDAT takes priority.
    """
    if not reference_adam_dir or not os.path.isdir(reference_adam_dir):
        return []

    available_set = {_normalize_domain(d) for d in (available_sdtm_domains or []) if _normalize_domain(d)}

    # Scan files — XPT first, then SAS7BDAT overwrites (priority)
    by_name: Dict[str, str] = {}
    for fname in sorted(os.listdir(reference_adam_dir)):
        lower = fname.lower()
        if lower.endswith(".xpt"):
            ds = _normalize_domain(fname[:-4])
            if ds and ds not in by_name:
                by_name[ds] = os.path.join(reference_adam_dir, fname)
        elif lower.endswith(".sas7bdat"):
            ds = _normalize_domain(fname[:-9])
            if ds:
                by_name[ds] = os.path.join(reference_adam_dir, fname)

    # Build candidate entries for AD-prefixed files only
    candidates: List[Dict[str, Any]] = []
    seen = set()
    for ds in sorted(by_name.keys()):
        if not ds.startswith("AD") or ds in seen:
            continue
        seen.add(ds)

        adam_class = _infer_dataset_type(ds)
        required_sdtm = _infer_required_sdtm_for_dataset(ds, available_set)
        dependencies = [] if adam_class == "ADSL" else ["ADSL"]

        candidates.append({
            "adam_dataset": ds,
            "adam_class": adam_class,
            "required_sdtm": required_sdtm,
            "dependencies": dependencies,
            "reason": "基于参考ADaM目录中的数据集文件自动构建。",
        })

    # Ensure ADSL is present and comes first
    ds_names = {c["adam_dataset"] for c in candidates}
    if "ADSL" not in ds_names:
        dm_required = ["DM"] if "DM" in available_set else []
        candidates.insert(0, {
            "adam_dataset": "ADSL",
            "adam_class": "ADSL",
            "required_sdtm": dm_required,
            "dependencies": [],
            "reason": "补充基础受试者级数据集。",
        })
    else:
        # Move ADSL to front
        adsl_idx = next((i for i, c in enumerate(candidates) if c["adam_dataset"] == "ADSL"), -1)
        if adsl_idx > 0:
            candidates.insert(0, candidates.pop(adsl_idx))

    return candidates



def _candidate_summary_lines(candidates: List[Dict[str, Any]]) -> str:
    lines = []
    for row in candidates:
        lines.append(
            f"- {row['adam_dataset']} | class={row['adam_class']} | required_sdtm={','.join(row.get('required_sdtm', []))}"
        )
    return "\n".join(lines)


def _normalize_plan_with_candidates(
    raw_plan: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    candidate_map = {str(row.get("adam_dataset", "")).strip().upper(): dict(row) for row in candidates}
    normalized: List[Dict[str, Any]] = []
    seen = set()

    for item in raw_plan or []:
        if not isinstance(item, dict):
            continue
        ds = str(item.get("adam_dataset", "")).strip().upper()
        if not ds or ds not in candidate_map or ds in seen:
            continue
        row = dict(candidate_map[ds])
        reason = str(item.get("reason", "")).strip()
        if reason:
            row["reason"] = reason
        normalized.append(row)
        seen.add(ds)

    if "ADSL" not in seen and "ADSL" in candidate_map:
        normalized.insert(0, dict(candidate_map["ADSL"]))
        seen.add("ADSL")

    return normalized


def _should_force_fine_grained_fallback(
    plan: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> bool:
    candidate_count = len(candidates)
    if candidate_count <= 0:
        return False
    # 在候选足够丰富时，若LLM只返回极少条目，视为“过度合并”，自动回退。
    min_expected = min(20, max(12, int(candidate_count * 0.5)))
    return len(plan) < min_expected

def robust_json_loads(json_string: str) -> List[Dict]:
    """
    一个健壮的JSON解析器，用于处理LLM可能返回的、不纯净的JSON字符串。
    """
    if not isinstance(json_string, str):
        # 如果输入已经是Python对象，直接返回
        if isinstance(json_string, (list, dict)):
             return json_string
        raise TypeError(f"Expected a string, but got {type(json_string)}")

    # 尝试从Markdown代码块中提取
    match = re.search(r'```(json)?\s*([\s\S]*?)\s*```', json_string)
    if match:
        json_string = match.group(2)

    # 查找第一个 '{' 或 '['
    start_brace = json_string.find('{')
    start_bracket = json_string.find('[')

    if start_brace == -1 and start_bracket == -1:
        raise json.JSONDecodeError("在字符串中未找到JSON对象或数组的起始符号。", json_string, 0)

    # 确定JSON内容的起始位置
    start_pos = -1
    if start_brace != -1 and start_bracket != -1:
        start_pos = min(start_brace, start_bracket)
    elif start_brace != -1:
        start_pos = start_brace
    else:
        start_pos = start_bracket

    # 尝试从起始位置解码
    json_substring = json_string[start_pos:]
    try:
        decoder = json.JSONDecoder()
        parsed_data, _ = decoder.raw_decode(json_substring)
        return parsed_data
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"从提取的子字符串中解码JSON失败。错误: {e.msg}", json_string, e.pos)


def get_adam_generation_plan(
    rag_system: RAGSystem,
    sdtm_definitions_str: str,
    available_sdtm_domains: List[str],
    reference_adam_dir: Optional[str] = None,
) -> List[Dict]:
    """
    系统的"总规划师"。分析所有可用信息，生成一个完整的ADaM创建计划。
    这是一个数据驱动的决策过程。

    当 *reference_adam_dir* 可用时，优先使用参考目录驱动的候选列表；
    否则回退到硬编码映射 (ADAM_SDTM_ONE_TO_ONE_MAP) 构建的细粒度候选。
    """

    # 1. 通过RAG从SAP中检索高层级的分析目标
    sap_context_query = "这个临床试验的主要分析目标是什么？包括但不限于安全性分析、有效性分析、生存期分析、实验室检查分析、不良事件分析等。"
    sap_context = rag_system.search(sap_context_query, k=5)

    # 2. 构建候选池：优先参考目录，fallback 到硬编码映射
    use_reference = False
    if reference_adam_dir:
        candidate_pool = _build_candidates_from_reference(
            reference_adam_dir, available_sdtm_domains
        )
        if candidate_pool:
            use_reference = True

    if not use_reference:
        candidate_pool = _build_fine_grained_candidates(available_sdtm_domains)

    candidate_text = _candidate_summary_lines(candidate_pool)

    # 3. 构建 LLM prompt — 参考目录模式下移除 ADxx→xx 一对一命名约束
    if use_reference:
        rules_text = """规则：
1. ADSL 必须在第一项。
2. 数据集的 required_sdtm 已由候选池预填充，请保留。
3. 不要把细粒度候选合并成泛化数据集。
4. adam_class 可以是 ADSL/BDS/OCCDS/ADTTE。
5. 只返回 JSON 数组，不要解释文字。"""
    else:
        rules_text = """规则：
1. ADSL 必须在第一项，且 required_sdtm 第一位遵循 ADxx->xx（即 ADSL->SL）。
2. 对 AD 前缀数据集，一级依赖默认 ADxx -> xx（保留数字/HQ后缀），并放在 required_sdtm 第一位（如 ADAE->AE、ADDC2->DC2、ADAEHQ->AEHQ）。
3. 不要把细粒度候选合并成泛化数据集。
4. 只返回 JSON 数组，不要解释文字。"""

    prompt = f"""
你是临床统计程序员，请基于给定材料输出 ADaM 创建计划。

材料1：可用SDTM域
{', '.join(available_sdtm_domains)}

材料2：SAP摘要
{sap_context}

材料3：SDTM定义
{sdtm_definitions_str}

材料4：候选ADaM数据集池（只能从这里选）
{candidate_text}

{rules_text}

每个元素必须包含：
- adam_dataset
- adam_class (ADSL/BDS/OCCDS/ADTTE)
- required_sdtm
- dependencies
- reason
"""

    # 调用LLM并进行健壮的JSON解析
    response = call_llm(prompt, is_json_output=True, model_name=CHAT_MODEL_NAME)

    try:
        plan = robust_json_loads(response)
        if not isinstance(plan, list):
             if isinstance(plan, dict) and 'plan' in plan and isinstance(plan['plan'], list):
                 plan = plan['plan']
             else:
                 raise ValueError("解析后的JSON根对象不是一个列表。")

        normalized = _normalize_plan_with_candidates(plan, candidate_pool)

        # 参考目录模式下不触发细粒度回退（候选数量通常较少）
        if not use_reference and _should_force_fine_grained_fallback(normalized, candidate_pool):
            print(
                "[WARN] Step0返回数据集数量过少，触发细粒度候选回退。"
                f" llm_count={len(normalized)}, candidate_count={len(candidate_pool)}"
            )
            return candidate_pool
        return normalized
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        print(f"解析ADaM生成计划失败: {e}")
        print(f"原始LLM输出: {response}")
        if candidate_pool:
            print(
                "[WARN] Step0解析失败，回退到候选池。"
                f" candidate_count={len(candidate_pool)}"
            )
            return candidate_pool
        return [{
            "adam_dataset": "ERROR",
            "adam_class": "ERROR",
            "required_sdtm": [],
            "dependencies": [],
            "reason": f"无法解析LLM的响应。错误: {e}. 请检查LLM输出或重试。"
        }]
