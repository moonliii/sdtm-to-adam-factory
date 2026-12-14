"""Fact extraction and evidence profiling for CSR generation."""

from __future__ import annotations

import html
import re
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional, Tuple


_CODE_HINTS = (
    "proc ",
    "data ",
    "run;",
    "quit;",
    "ods ",
    "set ",
    "array ",
    "format ",
    "lib=",
    "if ",
    "then ",
)

_DOMAIN_KEYWORDS = {
    "efficacy": (
        "疗效",
        "终点",
        "离焦",
        "焦深",
        "视力",
        "bcdva",
        "dciva",
        "ucdva",
        "logmar",
    ),
    "safety": (
        "安全",
        "不良事件",
        "严重不良",
        "器械缺陷",
        "眼压",
        "裂隙灯",
        "生命体征",
        "实验室",
        "ae",
        "sae",
    ),
    "patients": (
        "人口学",
        "基线",
        "受试者",
        "入组",
        "完成",
        "脱落",
        "方案偏离",
        "病史",
        "合并用药",
    ),
    "methods": (
        "统计方法",
        "随机",
        "盲法",
        "样本量",
        "访视",
        "研究设计",
        "分析集",
    ),
}

NUMERIC_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")
P_VALUE_PATTERN = re.compile(r"(?:P\s*值|p\s*value|p)\s*[=:：]?\s*([<>]?\s*[0-9]*\.?[0-9]+)", re.IGNORECASE)
ZH_REF_PATTERN = re.compile(r"(表|图|清单)\s*([0-9]+(?:[.-][0-9]+)*(?:\s*[-~至]\s*[0-9]+(?:[.-][0-9]+)*)?)")
EN_REF_PATTERN = re.compile(
    r"\b(Table|Figure|Listing|List)\.?\s*([0-9]+(?:[.-][0-9]+)*(?:\s*(?:-|~|to)\s*[0-9]+(?:[.-][0-9]+)*)?)",
    re.IGNORECASE,
)
REFERENCE_TOKEN_PATTERN = re.compile(r"^(表|图|清单|Table|Figure|Listing|List)\s*(.+)$", re.IGNORECASE)

REFERENCE_FAMILY = {
    "表": "TABLE",
    "table": "TABLE",
    "图": "FIGURE",
    "figure": "FIGURE",
    "清单": "LISTING",
    "listing": "LISTING",
    "list": "LISTING",
}

REFERENCE_DISPLAY = {
    "TABLE": {"zh": "表", "en": "Table"},
    "FIGURE": {"zh": "图", "en": "Figure"},
    "LISTING": {"zh": "清单", "en": "Listing"},
}


def clean_text(text: str) -> str:
    return " ".join((text or "").split())


def strip_html_tags(text: str) -> str:
    plain = re.sub(r"<[^>]+>", " ", text or "")
    return clean_text(html.unescape(plain))


def extract_table_reference(text: str) -> str:
    refs = extract_table_references(text, max_refs=1)
    return refs[0] if refs else ""


def _normalize_ref_number(id_text: str) -> str:
    text = re.sub(r"\s+", "", str(id_text or ""))
    text = text.rstrip(".,;:)")
    return text


def _normalize_ref_kind(raw_kind: str) -> Tuple[str, str]:
    kind = str(raw_kind or "").strip()
    family = REFERENCE_FAMILY.get(kind.lower()) or REFERENCE_FAMILY.get(kind, "")
    if not family:
        return "", ""
    lang = "zh" if kind in {"表", "图", "清单"} else "en"
    return family, lang


def _normalize_ref_from_match(raw_kind: str, raw_id: str) -> str:
    family, lang = _normalize_ref_kind(raw_kind)
    if not family:
        return ""
    number = _normalize_ref_number(raw_id)
    if not number:
        return ""
    return f"{REFERENCE_DISPLAY[family][lang]}{number}"


def parse_reference_token(ref: str) -> Tuple[str, str, str]:
    match = REFERENCE_TOKEN_PATTERN.match(str(ref or "").strip())
    if not match:
        return "", "", ""
    raw_kind = match.group(1)
    raw_number = _normalize_ref_number(match.group(2))
    family, lang = _normalize_ref_kind(raw_kind)
    return family, raw_number, lang


def canonical_reference_id(ref: str) -> str:
    family, number, _ = parse_reference_token(ref)
    if not family or not number:
        return ""
    return f"{family}:{number}"


def expand_reference_token(ref: str, max_span: int = 120) -> List[str]:
    family, number, lang = parse_reference_token(ref)
    if not family or not number:
        return []
    range_match = re.match(r"^(\d+)\s*[-~至]\s*(\d+)$", number)
    if not range_match:
        return [f"{REFERENCE_DISPLAY[family][lang]}{number}"]
    start = int(range_match.group(1))
    end = int(range_match.group(2))
    if start <= 0 or end < start or end - start > max_span:
        return [f"{REFERENCE_DISPLAY[family][lang]}{number}"]
    return [f"{REFERENCE_DISPLAY[family][lang]}{i}" for i in range(start, end + 1)]


def extract_table_references(text: str, max_refs: int = 200) -> List[str]:
    content = str(text or "")
    hits: List[Tuple[int, str]] = []
    for match in ZH_REF_PATTERN.finditer(content):
        ref = _normalize_ref_from_match(match.group(1), match.group(2))
        if ref:
            hits.append((match.start(), ref))
    for match in EN_REF_PATTERN.finditer(content):
        ref = _normalize_ref_from_match(match.group(1), match.group(2))
        if ref:
            hits.append((match.start(), ref))

    hits.sort(key=lambda x: x[0])
    seen = set()
    refs: List[str] = []
    for _, ref in hits:
        if ref in seen:
            continue
        seen.add(ref)
        refs.append(ref)
        if len(refs) >= max_refs:
            break
    return refs


def is_code_like_text(text: str) -> bool:
    content = clean_text(text).lower()
    if not content:
        return False

    score = 0
    for hint in _CODE_HINTS:
        if hint in content:
            score += 1
    if content.count(";") >= 5:
        score += 2
    if re.search(r"\b(proc|data|run|quit|ods|format|rename)\b", content):
        score += 2
    if re.search(r"\b(if|then|else|end)\b", content) and ";" in content:
        score += 1
    return score >= 3


def _extract_result_sentences(raw_text: str, max_sentences: int = 6) -> List[str]:
    plain = strip_html_tags(raw_text)
    if not plain:
        return []

    candidates = re.split(r"[。\n；;]+", plain)
    selected: List[str] = []
    for sentence in candidates:
        text = clean_text(sentence)
        if len(text) < 5 or len(text) > 420:
            continue
        if is_code_like_text(text):
            continue
        if not re.search(r"\d", text):
            continue
        selected.append(text)
        if len(selected) >= max_sentences:
            break
    return selected


def _normalize_fact_name(raw_name: str, suffix: str = "") -> str:
    name = clean_text(raw_name or "")
    if not name:
        name = "指标"
    name = re.sub(r"[^\w\u4e00-\u9fff]+", "_", name, flags=re.UNICODE).strip("_")
    if not name:
        name = "indicator"
    if suffix and not name.endswith(suffix):
        name = f"{name}_{suffix}"
    return name[:64]


def _normalize_decimal_string(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    raw = raw.replace(",", "")
    try:
        dec = Decimal(raw)
    except InvalidOperation:
        return raw
    text = format(dec.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in {"-0", "+0", ""}:
        return "0"
    return text


def normalize_numeric_token(value: str) -> str:
    text = clean_text(value)
    if not text:
        return ""
    match = re.match(r"^(<=|>=|<|>)?\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%)?$", text)
    if not match:
        return ""
    comparator = match.group(1) or ""
    number = _normalize_decimal_string(match.group(2))
    if not number:
        return ""
    suffix = "%" if match.group(3) else ""
    return f"{comparator}{number}{suffix}"


def extract_normalized_numeric_tokens(text: str, max_tokens: int = 120) -> List[str]:
    out: List[str] = []
    seen = set()
    for match in NUMERIC_TOKEN_PATTERN.finditer(strip_html_tags(text)):
        normalized = normalize_numeric_token(match.group(0))
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(normalized)
        if len(out) >= max_tokens:
            break
    return out


def extract_normalized_p_values(text: str, max_values: int = 40) -> List[str]:
    out: List[str] = []
    seen = set()
    for match in P_VALUE_PATTERN.finditer(strip_html_tags(text)):
        normalized = normalize_numeric_token(match.group(1))
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(normalized)
        if len(out) >= max_values:
            break
    return out


def extract_numeric_facts(text: str, max_facts: int = 14) -> List[Dict]:
    content = strip_html_tags(text)
    facts: List[Dict] = []
    seen = set()

    def _append(name: str, value: str, unit: str = "") -> bool:
        norm_value = normalize_numeric_token(f"{value}{unit}".strip())
        key = (name, norm_value or value, unit)
        if key in seen:
            return False
        seen.add(key)
        facts.append({"name": name, "value": value, "unit": unit})
        return len(facts) >= max_facts

    # n=120 / N:80 / FAS n=120
    for match in re.finditer(r"\b([A-Za-z\u4e00-\u9fff]{0,24})?\s*(?:n|N)\s*[=:：]\s*(\d+)\b", content):
        label = clean_text(match.group(1) or "样本量")
        if _append(_normalize_fact_name(label, "n"), match.group(2).strip(), ""):
            return facts

    # N(Missing) 112(0)
    for match in re.finditer(r"N\s*\(\s*Missing\s*\)\s*([0-9]+)\s*\(([0-9]+)\)", content, re.IGNORECASE):
        if _append("n_total", match.group(1).strip(), ""):
            return facts
        if _append("n_missing", match.group(2).strip(), ""):
            return facts

    # Mean(SD) 0.06(0.16)
    for match in re.finditer(r"Mean\s*\(\s*SD\s*\)\s*([\-]?\d+(?:\.\d+)?)\s*\(([\-]?\d+(?:\.\d+)?)\)", content, re.IGNORECASE):
        if _append("mean", match.group(1).strip(), ""):
            return facts
        if _append("sd", match.group(2).strip(), ""):
            return facts

    # Median 0.5
    for match in re.finditer(r"Median\s*([\-]?\d+(?:\.\d+)?)", content, re.IGNORECASE):
        if _append("median", match.group(1).strip(), ""):
            return facts

    # P 值 0.027 / p=0.03
    for match in re.finditer(r"(?:P\s*值|p\s*value|p)\s*[=:：]?\s*([0-9]*\.?[0-9]+)", content, re.IGNORECASE):
        if _append("p_value", match.group(1).strip(), ""):
            return facts

    # 百分比
    for match in re.finditer(r"([A-Za-z\u4e00-\u9fff（）()/\\-]{1,30})?\s*[：: ]?\s*([\-]?\d+(?:\.\d+)?)\s*%", content):
        label = clean_text(match.group(1) or "比例")
        if _append(_normalize_fact_name(label, "pct"), match.group(2).strip(), "%"):
            return facts

    return facts


def classify_tfl_domain(table_name: str, evidence_text: str) -> str:
    hay = f"{table_name} {evidence_text}".lower()
    best_domain = "general"
    best_score = 0
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword.lower() in hay:
                score += 1
        if score > best_score:
            best_score = score
            best_domain = domain
    return best_domain


def _estimate_quality_score(quality_tag: str, fact_count: int, sentence_count: int) -> float:
    base = {
        "summary_result": 0.95,
        "derived_result": 0.86,
        "mixed_result": 0.75,
        "code_only": 0.3,
        "missing_summary": 0.2,
    }.get(quality_tag, 0.5)
    bonus = min(0.22, fact_count * 0.02 + sentence_count * 0.01)
    return round(min(1.0, base + bonus), 4)


def build_tfl_fact_record(table_name: str, result: Optional[Dict], max_evidence_len: int = 640) -> Dict:
    result = result or {}
    summary_raw = result.get("summary", "") or ""
    html_content = result.get("html_content", "") or ""
    summary = clean_text(summary_raw)
    html_text = strip_html_tags(html_content)

    summary_sentences = _extract_result_sentences(summary)
    html_sentences = _extract_result_sentences(html_text)

    result_sentences: List[str] = []
    if summary_sentences:
        result_sentences.extend(summary_sentences)
    for sentence in html_sentences:
        if sentence not in result_sentences:
            result_sentences.append(sentence)
        if len(result_sentences) >= 6:
            break

    if summary and not is_code_like_text(summary):
        evidence_text = summary[:max_evidence_len]
        quality_tag = "summary_result"
    elif result_sentences:
        evidence_text = f"{table_name} 关键结果：{'；'.join(result_sentences[:4])}"[:max_evidence_len]
        quality_tag = "derived_result"
    elif summary:
        evidence_text = f"{table_name} 已生成，但当前摘要以程序或格式信息为主，缺少可直接复述的统计结果。"
        quality_tag = "code_only"
    else:
        evidence_text = f"{table_name} 已生成，但未提取到可用摘要。"
        quality_tag = "missing_summary"

    facts = extract_numeric_facts("；".join(result_sentences) if result_sentences else evidence_text)
    if quality_tag == "summary_result" and result_sentences and is_code_like_text(summary):
        quality_tag = "mixed_result"
    domain = classify_tfl_domain(table_name, evidence_text)
    quality_score = _estimate_quality_score(quality_tag, len(facts), len(result_sentences))

    return {
        "table_name": table_name,
        "table_ref": extract_table_reference(table_name),
        "quality_tag": quality_tag,
        "quality_score": quality_score,
        "domain": domain,
        "evidence_text": evidence_text,
        "result_sentences": result_sentences[:6],
        "facts": facts,
        "fact_count": len(facts),
    }


def build_tfl_fact_index(tfl_context: Dict, selected_tables: Optional[List[str]] = None) -> Dict[str, Dict]:
    table_mapping = tfl_context.get("table_mapping", {})
    generated_tfls = tfl_context.get("generated_tfls", {})

    if selected_tables:
        names = [name for name in selected_tables if name in table_mapping]
    else:
        names = sorted(table_mapping.keys())

    out: Dict[str, Dict] = {}
    for table_name in names:
        out[table_name] = build_tfl_fact_record(table_name, generated_tfls.get(table_name, {}))
    return out
