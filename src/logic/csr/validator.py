"""Quality validation for generated CSR chapter payloads."""

from __future__ import annotations

import re
from typing import Dict, List, Set

from src.logic.csr.facts import (
    canonical_reference_id,
    extract_normalized_numeric_tokens,
    extract_table_references,
    normalize_numeric_token,
)


_RESULT_PLACEHOLDER_PATTERN = re.compile(
    r"(待确认|尚未|未提供|暂无|无法形成|TODO|TBD|to\s+be\s+confirmed|not\s+available|placeholder)",
    re.IGNORECASE,
)

_SUBSECTION_ALIAS = {
    # ---- Title Page (Chapter 1) ----
    "研究标题": ["study title", "title of the study"],
    "试验产品": ["investigational product", "test product", "product tested"],
    "适应症": ["indication", "indication for use"],
    "研究设计摘要": ["study design summary", "summary of study design", "study design overview"],
    "方案编号": ["protocol number", "protocol no", "protocol no."],
    "报告日期与版本": ["report date", "report date and version", "version and date", "date of report"],
    # ---- IOL (default) Chinese subsection aliases ----
    "受试者流向": ["subject disposition"],
    "入组与完成情况": ["enrollment and completion", "enrolment and completion"],
    "方案偏离": ["protocol deviations", "protocol deviation"],
    "人口学及基线特征": ["demographic and baseline characteristics", "demographics and baseline"],
    "既往病史与合并用药": ["medical history and concomitant medication", "prior medical history and medications"],
    "疗效分析集": ["efficacy analysis set"],
    "主要终点分析": ["primary endpoint analysis", "primary efficacy endpoint"],
    "次要终点分析": ["secondary endpoint analysis", "secondary efficacy endpoints"],
    "离焦曲线及视觉质量": ["defocus curve and visual quality", "defocus curve"],
    "疗效结论": ["efficacy conclusion"],
    "安全性分析集": ["safety analysis set"],
    "不良事件概述": ["adverse events overview", "adverse event overview"],
    "严重不良事件": ["serious adverse events"],
    "术后检查与器械缺陷": ["postoperative examinations and device deficiencies", "device deficiencies"],
    "安全性结论": ["safety conclusion"],
    "疗效结果解读": ["interpretation of efficacy results"],
    "安全性结果解读": ["interpretation of safety results"],
    "获益-风险评估": ["benefit-risk assessment", "benefit risk assessment"],
    "研究局限性": ["study limitations"],
    "总体结论": ["overall conclusions", "overall conclusion"],
    "关键人口学图表": ["key demographic tables and figures"],
    "关键疗效图表": ["key efficacy tables and figures"],
    "关键安全性图表": ["key safety tables and figures"],
    "重要清单索引": ["important listings index", "key listings index"],
    # ---- pilot_900172 (Alzheimer's trial) English subsection aliases ----
    # Chapter 7
    "Background and Rationale": ["background", "rationale", "study background"],
    "Known Benefits and Risks": ["benefits and risks", "known benefits", "known risks"],
    "Unmet Clinical Need": ["unmet need", "clinical need"],
    # Chapter 8
    "Primary Objective": ["primary objective", "study objective"],
    "Secondary Objectives": ["secondary objective", "secondary objectives"],
    "Exploratory Objectives": ["exploratory objective", "exploratory objectives"],
    # Chapter 9
    "Overall Study Design": ["study design", "overall design"],
    "Randomization and Blinding": ["randomization", "blinding", "randomisation"],
    "Treatment Regimen": ["treatment regimen", "treatment", "dosing regimen"],
    "Visit Schedule": ["visit schedule", "study visits"],
    "Statistical Methods": ["statistical methods", "statistical analysis", "analysis methods"],
    "Data Handling": ["data handling", "missing data", "data management"],
    # Chapter 10
    "Subject Disposition": ["subject disposition", "patient disposition", "disposition"],
    "Enrollment and Completion": ["enrollment", "enrolment", "completion", "enrollment and completion"],
    "Protocol Deviations": ["protocol deviations", "protocol deviation"],
    "Demographic and Baseline Characteristics": ["demographics", "baseline characteristics", "demographic"],
    "Prior and Concomitant Medications": ["prior medications", "concomitant medications", "prior and concomitant"],
    # Chapter 11
    "Efficacy Analysis Set": ["efficacy analysis set", "analysis set", "efficacy population"],
    "Primary Endpoint Analysis (ADAS-Cog 11)": ["primary endpoint", "adas-cog", "primary efficacy", "adas-cog 11"],
    "Secondary Endpoint Analysis (CIBIC+)": ["secondary endpoint", "cibic+", "cibic"],
    "Secondary Endpoint Analysis (NPI-X)": ["npi-x", "npi", "neuropsychiatric inventory"],
    "Efficacy Conclusions": ["efficacy conclusion", "efficacy conclusions"],
    # Chapter 12
    "Safety Analysis Set": ["safety analysis set", "safety population"],
    "Adverse Events Overview": ["adverse events overview", "adverse event overview", "adverse events"],
    "Serious Adverse Events": ["serious adverse events", "serious adverse event", "sae"],
    "Deaths": ["death", "mortality", "deaths"],
    "Laboratory Evaluations": ["laboratory", "lab evaluations", "clinical laboratory", "laboratory evaluations"],
    "Vital Signs": ["vital signs", "blood pressure", "heart rate"],
    "ECG Findings": ["ecg findings", "ecg", "electrocardiogram"],
    "Safety Conclusions": ["safety conclusion", "safety conclusions"],
    # Chapter 13
    "Interpretation of Efficacy Results": ["efficacy interpretation", "interpretation of efficacy"],
    "Interpretation of Safety Results": ["safety interpretation", "interpretation of safety"],
    "Benefit-Risk Assessment": ["benefit-risk", "benefit risk", "benefit-risk assessment"],
    "Study Limitations": ["study limitations", "limitations"],
    "Overall Conclusions": ["overall conclusions", "overall conclusion", "conclusions"],
}


def _normalize_fact_key(label: str) -> str:
    key = re.sub(r"\s+", "", (label or "").lower())
    key = re.sub(r"[^a-z0-9\u4e00-\u9fff_]", "", key)
    return key[:64]


def _normalize_reference(ref: str) -> str:
    return re.sub(r"\s+", "", str(ref or ""))


def extract_references(text: str) -> List[str]:
    return [_normalize_reference(x) for x in extract_table_references(text, max_refs=400)]


def _count_numeric_mentions(text: str) -> int:
    if not text:
        return 0
    values = re.findall(r"\b\d+(?:\.\d+)?%?\b|\b(?:n|N)\s*[=:：]\s*\d+\b", text)
    return len(values)


def _count_placeholders(text: str) -> int:
    return len(_RESULT_PLACEHOLDER_PATTERN.findall(text or ""))


def _normalized_fact_value(raw_value: str) -> str:
    normalized = normalize_numeric_token(raw_value)
    if normalized:
        return normalized
    tokens = extract_normalized_numeric_tokens(raw_value, max_tokens=1)
    return tokens[0] if tokens else ""


def _contains_subsection(markdown_text: str, subtitle: str) -> bool:
    markdown_lower = str(markdown_text or "").lower()
    title = str(subtitle or "").strip()
    if not title:
        return True
    if title.lower() in markdown_lower:
        return True
    for alias in _SUBSECTION_ALIAS.get(title, []):
        if str(alias).lower() in markdown_lower:
            return True
    return False


class CSRContentValidator:
    def summarize_evidence_quality(self, chapter: Dict, chapter_schema: Dict) -> Dict:
        paragraphs = chapter.get("paragraphs", [])
        citations = {c.get("citation_id"): c for c in chapter.get("citations", []) if c.get("citation_id")}
        citation_links = 0
        cited_ids: Set[str] = set()

        if isinstance(paragraphs, list):
            for row in paragraphs:
                if not isinstance(row, dict):
                    continue
                ids = row.get("citation_ids", [])
                if not isinstance(ids, list):
                    continue
                clean_ids = [str(x).strip() for x in ids if str(x).strip() in citations]
                citation_links += len(clean_ids)
                cited_ids.update(clean_ids)

        extracted_facts = chapter.get("extracted_facts", [])
        numeric_fact_count = 0
        if isinstance(extracted_facts, list):
            for fact in extracted_facts:
                if not isinstance(fact, dict):
                    continue
                fact_key = str(fact.get("fact_key", ""))
                if fact_key.startswith("reference_"):
                    continue
                fact_value = str(fact.get("fact_value", ""))
                if _normalized_fact_value(fact_value):
                    numeric_fact_count += 1

        chapter_type = str(chapter_schema.get("chapter_type", "")).upper()
        tfl_evidence_count = 0
        tfl_pdf_evidence_count = 0
        tfl_pdf_high_quality_count = 0
        for cid in cited_ids:
            row = citations.get(cid, {})
            source_file = str(row.get("source_file", ""))
            if source_file.startswith("tfl::") or source_file.startswith("tfl_pdf::"):
                tfl_evidence_count += 1
            if source_file.startswith("tfl_pdf::"):
                tfl_pdf_evidence_count += 1
                if int(row.get("page", 0) or 0) > 0 and int(row.get("fact_count", 0) or 0) > 0:
                    tfl_pdf_high_quality_count += 1

        paragraph_count = len(paragraphs) if isinstance(paragraphs, list) else 0
        citation_density = max(1, int(chapter_schema.get("citation_density", 1) or 1))
        min_evidence = max(0, int(chapter_schema.get("min_evidence", 0) or 0))
        min_numeric_facts = max(0, int(chapter_schema.get("min_numeric_facts", 0) or 0))
        required_citation_links = paragraph_count * citation_density

        return {
            "chapter_type": chapter_type,
            "chapter_id": int(chapter.get("chapter_id", chapter_schema.get("chapter_id", 0)) or 0),
            "paragraph_count": paragraph_count,
            "citation_density": citation_density,
            "citation_links": citation_links,
            "required_citation_links": required_citation_links,
            "evidence_count": len(cited_ids),
            "min_evidence": min_evidence,
            "numeric_fact_count": numeric_fact_count,
            "min_numeric_facts": min_numeric_facts,
            "tfl_evidence_count": tfl_evidence_count,
            "tfl_pdf_evidence_count": tfl_pdf_evidence_count,
            "tfl_pdf_high_quality_count": tfl_pdf_high_quality_count,
        }

    def build_numeric_traceability(self, chapter: Dict) -> Dict:
        paragraphs = chapter.get("paragraphs", [])
        citations = {c.get("citation_id"): c for c in chapter.get("citations", []) if c.get("citation_id")}
        paragraph_citations: Dict[str, List[str]] = {}
        if isinstance(paragraphs, list):
            for row in paragraphs:
                if not isinstance(row, dict):
                    continue
                paragraph_id = str(row.get("paragraph_id", "")).strip()
                ids = row.get("citation_ids", [])
                if not isinstance(ids, list):
                    ids = []
                paragraph_citations[paragraph_id] = [str(x).strip() for x in ids if str(x).strip() in citations]

        excerpt_tokens_cache: Dict[str, Set[str]] = {}

        def _excerpt_tokens(citation_id: str) -> Set[str]:
            if citation_id in excerpt_tokens_cache:
                return excerpt_tokens_cache[citation_id]
            row = citations.get(citation_id, {})
            excerpt = str(row.get("excerpt", ""))
            tokens = set(extract_normalized_numeric_tokens(excerpt, max_tokens=180))
            excerpt_tokens_cache[citation_id] = tokens
            return tokens

        total_numeric_facts = 0
        traceable_numeric_facts = 0
        trace_rows: List[Dict] = []
        extracted_facts = chapter.get("extracted_facts", [])
        if not isinstance(extracted_facts, list):
            extracted_facts = []

        for fact in extracted_facts:
            if not isinstance(fact, dict):
                continue
            fact_key = str(fact.get("fact_key", ""))
            if fact_key.startswith("reference_"):
                continue
            fact_value = str(fact.get("fact_value", ""))
            normalized_value = _normalized_fact_value(fact_value)
            if not normalized_value:
                continue

            paragraph_id = str(fact.get("paragraph_id", "")).strip()
            source_ids = fact.get("source_citation_ids", [])
            if not isinstance(source_ids, list):
                source_ids = []
            source_ids = [str(x).strip() for x in source_ids if str(x).strip() in citations]
            if not source_ids and paragraph_id:
                source_ids = list(paragraph_citations.get(paragraph_id, []))
            if not source_ids:
                source_ids = list(citations.keys())

            total_numeric_facts += 1
            hit = any(normalized_value in _excerpt_tokens(cid) for cid in source_ids)
            if hit:
                traceable_numeric_facts += 1
            if len(trace_rows) < 20:
                trace_rows.append(
                    {
                        "fact_key": fact_key,
                        "fact_value": fact_value,
                        "normalized_value": normalized_value,
                        "source_citation_ids": source_ids[:6],
                        "traceable": hit,
                    }
                )

        rate = 0.0 if total_numeric_facts == 0 else round(traceable_numeric_facts / total_numeric_facts, 4)
        return {
            "total_numeric_facts": total_numeric_facts,
            "traceable_numeric_facts": traceable_numeric_facts,
            "traceability_rate": rate,
            "traceability_rate_pct": round(rate * 100, 2),
            "examples": trace_rows,
        }

    def validate(
        self,
        chapter: Dict,
        chapter_schema: Dict,
        valid_reference_set: Set[str] | None = None,
    ) -> List[Dict]:
        flags: List[Dict] = []
        markdown = chapter.get("edited_markdown") or chapter.get("draft_markdown") or ""
        paragraphs = chapter.get("paragraphs", [])
        citations = {c.get("citation_id"): c for c in chapter.get("citations", [])}
        chapter_type = str(chapter_schema.get("chapter_type", "METHODS")).upper()
        chapter_id = int(chapter.get("chapter_id", chapter_schema.get("chapter_id", 0)) or 0)

        if not isinstance(paragraphs, list) or not paragraphs:
            flags.append({"type": "missing_paragraphs", "message": "章节未提取到段落结构。", "severity": "high"})
            paragraphs = []

        for idx, paragraph in enumerate(paragraphs, start=1):
            text = str(paragraph.get("text", ""))
            citation_ids = paragraph.get("citation_ids", [])
            if not isinstance(citation_ids, list):
                citation_ids = []
            if not citation_ids:
                flags.append(
                    {
                        "type": "missing_citation",
                        "message": f"段落 p{idx} 缺少证据引用。",
                        "severity": "high",
                    }
                )
                continue

            has_number = bool(re.search(r"\d", text))
            has_tfl = any(
                str(citations.get(cid, {}).get("source_file", "")).startswith("tfl::")
                or str(citations.get(cid, {}).get("source_file", "")).startswith("tfl_pdf::")
                for cid in citation_ids
            )
            if has_number and not has_tfl:
                flags.append(
                    {
                        "type": "low_confidence_numeric",
                        "message": f"段落 p{idx} 含数值但未绑定TFL证据。",
                        "severity": "medium",
                    }
                )

        evidence_map = chapter.get("evidence_map", [])
        if not isinstance(evidence_map, list) or not evidence_map:
            flags.append({"type": "missing_evidence_map", "message": "缺少段落级 evidence_map。", "severity": "medium"})

        for subtitle in chapter_schema.get("required_subsections", []):
            if not _contains_subsection(markdown, subtitle):
                flags.append(
                    {
                        "type": "missing_required_subsection",
                        "message": f"缺少必填小节：{subtitle}",
                        "severity": "high",
                    }
                )

        if "TODO" in markdown.upper() or "TBD" in markdown.upper() or "待确认" in markdown:
            flags.append({"type": "incomplete_content", "message": "章节包含占位文本。", "severity": "medium"})

        if chapter_type in {"RESULTS", "SAFETY"}:
            tfl_citations = [
                c
                for c in citations.values()
                if str(c.get("source_file", "")).startswith("tfl::")
                or str(c.get("source_file", "")).startswith("tfl_pdf::")
            ]
            if not tfl_citations:
                flags.append(
                    {
                        "type": "missing_tfl_evidence",
                        "message": "结果/安全性章节未绑定任何TFL证据。",
                        "severity": "high",
                    }
                )

            tfl_tags = {str(row.get("quality_tag", "")) for row in tfl_citations if row}
            if tfl_tags and tfl_tags.issubset({"code_only", "missing_summary", "pdf_context"}):
                flags.append(
                    {
                        "type": "code_only_tfl_evidence",
                        "message": "引用证据均为代码型或低质量上下文，无法支撑结果转述。",
                        "severity": "high",
                    }
                )

            explicit_facts = chapter.get("extracted_facts", [])
            numeric_fact_count = 0
            if isinstance(explicit_facts, list):
                for item in explicit_facts:
                    if not isinstance(item, dict):
                        continue
                    key = str(item.get("fact_key", ""))
                    value = str(item.get("fact_value", ""))
                    if key.startswith("reference_"):
                        continue
                    if key and re.search(r"\d", value):
                        numeric_fact_count += 1

            if numeric_fact_count == 0:
                flags.append(
                    {
                        "type": "missing_numeric_result_fact",
                        "message": "结果/安全性章节缺少可核验数值事实。",
                        "severity": "high",
                    }
                )

            numeric_mentions = _count_numeric_mentions(markdown)
            if numeric_mentions < 2:
                flags.append(
                    {
                        "type": "insufficient_numeric_density",
                        "message": "结果/安全性章节数值信息密度不足。",
                        "severity": "high",
                    }
                )

            placeholder_count = _count_placeholders(markdown)
            if placeholder_count > 0:
                flags.append(
                    {
                        "type": "result_placeholder_not_allowed",
                        "message": f"结果/安全性章节出现占位表达 {placeholder_count} 处。",
                        "severity": "high",
                    }
                )

        if chapter_id == 14:
            range_refs: List[str] = []
            for match in re.finditer(
                r"((?:表|图|清单|Table|Figure|Listing|List)\s*([0-9]+)\s*[-~至]\s*([0-9]+))",
                markdown,
                flags=re.IGNORECASE,
            ):
                left = int(match.group(2))
                right = int(match.group(3))
                if left < right and (right - left) <= 500:
                    range_refs.append(match.group(1))
            if range_refs:
                flags.append(
                    {
                        "type": "aggregated_reference_range_not_allowed",
                        "message": f"第14章不允许使用聚合范围引用，检测到 {len(range_refs)} 处。",
                        "severity": "high",
                        "examples": range_refs[:6],
                    }
                )

        quality_summary = self.summarize_evidence_quality(chapter, chapter_schema)
        chapter["evidence_quality_summary"] = quality_summary

        if quality_summary["evidence_count"] < quality_summary["min_evidence"]:
            flags.append(
                {
                    "type": "insufficient_evidence_minimum",
                    "message": (
                        f"证据数量不足：{quality_summary['evidence_count']} < "
                        f"min_evidence={quality_summary['min_evidence']}"
                    ),
                    "severity": "high",
                }
            )

        if quality_summary["numeric_fact_count"] < quality_summary["min_numeric_facts"]:
            flags.append(
                {
                    "type": "insufficient_numeric_facts_minimum",
                    "message": (
                        f"数值事实不足：{quality_summary['numeric_fact_count']} < "
                        f"min_numeric_facts={quality_summary['min_numeric_facts']}"
                    ),
                    "severity": "high",
                }
            )

        if quality_summary["citation_links"] < quality_summary["required_citation_links"]:
            flags.append(
                {
                    "type": "insufficient_citation_density",
                    "message": (
                        f"引用密度不足：citation_links={quality_summary['citation_links']} < "
                        f"required={quality_summary['required_citation_links']}"
                    ),
                    "severity": "high",
                }
            )

        numeric_traceability = self.build_numeric_traceability(chapter)
        chapter["numeric_traceability"] = numeric_traceability
        if (
            chapter_type in {"RESULTS", "SAFETY"}
            and numeric_traceability["total_numeric_facts"] > 0
            and float(numeric_traceability["traceability_rate"]) < 0.6
        ):
            flags.append(
                {
                    "type": "low_numeric_traceability",
                    "message": (
                        "数值证据可追溯率过低："
                        f"{numeric_traceability['traceable_numeric_facts']}/"
                        f"{numeric_traceability['total_numeric_facts']}"
                    ),
                    "severity": "high",
                }
            )

        if valid_reference_set:
            flags.extend(self.validate_reference_integrity(markdown, valid_reference_set))

        return flags

    def extract_facts_from_markdown(self, markdown_text: str) -> List[Dict]:
        facts: List[Dict] = []
        seen = set()
        for line in (markdown_text or "").splitlines():
            text = line.strip()
            if not text:
                continue

            for match in re.finditer(r"\b(FAS|PPS|SS|ITT)\b[^。\n]{0,24}?(?:n|N)\s*[=：:]\s*(\d+)", text):
                key = f"{match.group(1).lower()}_n"
                value = match.group(2)
                unique_key = (key, value)
                if unique_key in seen:
                    continue
                seen.add(unique_key)
                facts.append(
                    {
                        "fact_key": key,
                        "fact_value": value,
                        "confidence": "high",
                        "snippet": text[:140],
                    }
                )

            for match in re.finditer(r"([A-Za-z\u4e00-\u9fff（）()/\-]{2,28})\s*[：:]\s*([0-9]+(?:\.[0-9]+)?%?)", text):
                label = match.group(1).strip()
                value = match.group(2).strip()
                key = _normalize_fact_key(label)
                if not key:
                    continue
                if re.search(r"(样本量|总人数|受试者|例数|人数|n)", label, flags=re.IGNORECASE) and not key.endswith("_n"):
                    key = f"{key}_n"
                unique_key = (key, value)
                if unique_key in seen:
                    continue
                seen.add(unique_key)
                facts.append(
                    {
                        "fact_key": key,
                        "fact_value": value,
                        "confidence": "medium",
                        "snippet": text[:140],
                    }
                )
        return facts

    def collect_payload_facts(self, payload: Dict) -> List[Dict]:
        explicit = payload.get("extracted_facts", [])
        out: List[Dict] = []
        if isinstance(explicit, list):
            for fact in explicit:
                if not isinstance(fact, dict):
                    continue
                fact_key = _normalize_fact_key(str(fact.get("fact_key", "")))
                fact_value = str(fact.get("fact_value", "")).strip()
                if not fact_key or not fact_value:
                    continue
                out.append(
                    {
                        "fact_key": fact_key,
                        "fact_value": fact_value,
                        "confidence": "high" if fact_key.endswith("_n") else "medium",
                        "snippet": "",
                    }
                )
        if out:
            return out

        markdown = payload.get("final_markdown") or payload.get("edited_markdown") or payload.get("draft_markdown") or ""
        return self.extract_facts_from_markdown(markdown)

    def validate_cross_chapter_consistency(self, chapter_texts: Dict[int, str]) -> List[Dict]:
        facts_by_key: Dict[str, List[Dict]] = {}
        for chapter_id, text in chapter_texts.items():
            for fact in self.extract_facts_from_markdown(text):
                fact_key = fact.get("fact_key", "")
                if not fact_key:
                    continue
                facts_by_key.setdefault(fact_key, [])
                facts_by_key[fact_key].append(
                    {
                        "chapter_id": chapter_id,
                        "fact_value": fact.get("fact_value", ""),
                        "confidence": fact.get("confidence", "low"),
                        "snippet": fact.get("snippet", ""),
                    }
                )

        flags: List[Dict] = []
        for fact_key, rows in facts_by_key.items():
            if len(rows) < 2:
                continue
            values = sorted({str(row.get("fact_value", "")).strip() for row in rows if str(row.get("fact_value", "")).strip()})
            if len(values) <= 1:
                continue
            chapters = sorted({int(row.get("chapter_id", 0)) for row in rows})
            severity = "high" if fact_key.endswith("_n") else "medium"
            flags.append(
                {
                    "type": "cross_chapter_numeric_conflict",
                    "message": f"事实 `{fact_key}` 在章节 {chapters} 中出现冲突值: {values}",
                    "severity": severity,
                    "fact_key": fact_key,
                    "chapters": chapters,
                    "values": values,
                }
            )
        return flags

    @staticmethod
    def build_valid_reference_set(table_mapping: Dict) -> Set[str]:
        refs: Set[str] = set()
        for table_name in table_mapping.keys():
            refs.update(extract_references(str(table_name)))
        return refs

    def validate_reference_integrity(self, markdown_text: str, valid_reference_set: Set[str]) -> List[Dict]:
        flags: List[Dict] = []
        if not valid_reference_set:
            return flags
        canonical_valid = {
            canonical_reference_id(ref) or _normalize_reference(ref)
            for ref in valid_reference_set
            if str(ref).strip()
        }
        for ref in extract_references(markdown_text):
            key = canonical_reference_id(ref) or _normalize_reference(ref)
            if key in canonical_valid:
                continue
            flags.append(
                {
                    "type": "invalid_reference",
                    "message": f"文本引用 `{ref}` 不在已生成TFL清单中。",
                    "severity": "high",
                    "reference": ref,
                }
            )
        return flags

    def validate_reference_coverage(self, chapter_texts: Dict[int, str], valid_reference_set: Set[str]) -> List[Dict]:
        flags: List[Dict] = []
        if not valid_reference_set:
            return flags
        canonical_valid = {
            canonical_reference_id(ref) or _normalize_reference(ref)
            for ref in valid_reference_set
            if str(ref).strip()
        }
        used_refs: Set[str] = set()
        for text in chapter_texts.values():
            for ref in extract_references(text):
                key = canonical_reference_id(ref) or _normalize_reference(ref)
                if key:
                    used_refs.add(key)
        orphan_refs = sorted(canonical_valid - used_refs)
        if orphan_refs:
            flags.append(
                {
                    "type": "orphan_tfl_reference",
                    "message": f"存在未在正文引用的图表/清单: {orphan_refs[:12]}",
                    "severity": "medium",
                    "count": len(orphan_refs),
                }
            )
        return flags

    @staticmethod
    def has_high_severity(flags: List[Dict]) -> bool:
        return any(str(flag.get("severity", "")).lower() == "high" for flag in flags)
