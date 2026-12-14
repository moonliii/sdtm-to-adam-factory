"""Agent for chapter-level CSR generation."""

from __future__ import annotations

from typing import Dict, List, Set

from src.logic.csr.facts import extract_table_reference
from src.logic.csr.retriever import CSRKnowledgeRetriever
from src.logic.csr.validator import CSRContentValidator
from src.logic.csr.writer import CSRWriter


CHAPTER_QUERY_TEMPLATES = {
    10: "受试者流向 入组 完成 脱落 方案偏离 人口学 基线特征",
    11: "主要终点 次要终点 离焦曲线 BCDVA DCIVA 统计显著性 P值 置信区间",
    12: "不良事件 SAE 器械缺陷 眼压 裂隙灯 二次手术 安全性结论",
    13: "疗效证据解读 安全性证据解读 获益风险 研究局限 总体结论",
    14: "图表索引 清单索引 表题 图题 按条目枚举 不使用范围聚合",
}

CHAPTER_QUERY_TEMPLATES_EN = {
    10: "subject disposition enrollment completion protocol deviations demographics baseline characteristics",
    11: "primary endpoint secondary endpoint defocus curve visual acuity p value confidence interval",
    12: "adverse events serious adverse events device deficiency intraocular pressure slit lamp",
    13: "efficacy interpretation safety interpretation benefit risk limitations overall conclusions",
    14: "tables figures listings index enumerate each item and title no range aggregation",
}

# Profile-driven query templates: {profile_name: {language: {chapter_id: query}}}
PROFILE_QUERY_TEMPLATES = {
    "default": {
        "zh": CHAPTER_QUERY_TEMPLATES,
        "en": CHAPTER_QUERY_TEMPLATES_EN,
    },
    "pilot_900172": {
        "en": {
            10: "subject disposition enrollment completion demographics baseline MMSE concomitant medications protocol deviations",
            11: "ADAS-Cog 11 CIBIC+ NPI-X primary endpoint secondary endpoint ANCOVA LOCF p-value confidence interval cognitive function",
            12: "adverse events serious adverse events deaths laboratory evaluations vital signs ECG safety analysis set",
            13: "efficacy interpretation safety interpretation benefit-risk assessment study limitations overall conclusions",
            14: "tables figures listings index enumerate each item and title no range aggregation",
        },
    },
}


class ConfigDrivenChapterAgent:
    def __init__(self, retriever: CSRKnowledgeRetriever, writer: CSRWriter, validator: CSRContentValidator):
        self.retriever = retriever
        self.writer = writer
        self.validator = validator

    def _plan_chapter_task(self, chapter_schema: Dict, context_bundle: Dict) -> Dict:
        chapter_id = int(chapter_schema.get("chapter_id", 0))
        chapter_type = str(chapter_schema.get("chapter_type", "METHODS")).upper()
        required_subsections = list(chapter_schema.get("required_subsections", []))
        task_bindings = list(context_bundle.get("task_bindings", []))
        chapter_keywords = list(chapter_schema.get("topic_keywords", []))
        chapter_domains = list(chapter_schema.get("evidence_domains", []))
        return {
            "nid": chapter_id,
            "status": "ready",
            "binding": {
                "chapter_type": chapter_type,
                "required_subsections": required_subsections,
                "task_bindings": task_bindings,
                "chapter_keywords": chapter_keywords,
                "chapter_domains": chapter_domains,
            },
            "ctx": {
                "global_facts": context_bundle.get("global_facts", {}),
                "reference_slots": chapter_schema.get("reference_slots", []),
            },
        }

    def _build_query(self, chapter_schema: Dict, context_bundle: Dict, task: Dict) -> str:
        chapter_id = int(chapter_schema.get("chapter_id", 0) or 0)
        chapter_title = str(chapter_schema.get("title", ""))
        chapter_type = str(chapter_schema.get("chapter_type", "METHODS"))
        required = " ".join(chapter_schema.get("required_subsections", []))
        keywords = " ".join(chapter_schema.get("topic_keywords", [])[:20])
        bindings = " ".join(task.get("binding", {}).get("task_bindings", [])[:16])
        tfl_focus = str(context_bundle.get("tfl_focus", ""))
        benchmark_profile = context_bundle.get("benchmark_profile", {})
        language_mode = str(benchmark_profile.get("language", "")).strip().lower() if isinstance(benchmark_profile, dict) else ""
        profile_name = str(benchmark_profile.get("name", "default")).strip() if isinstance(benchmark_profile, dict) else "default"

        # Resolve template from PROFILE_QUERY_TEMPLATES with fallback chain:
        # 1. profile + language  2. "default" + language  3. legacy dicts
        lang_key = language_mode if language_mode else "zh"
        profile_templates = PROFILE_QUERY_TEMPLATES.get(profile_name, {}).get(lang_key)
        if profile_templates is None:
            profile_templates = PROFILE_QUERY_TEMPLATES.get("default", {}).get(lang_key)
        if profile_templates is None:
            profile_templates = CHAPTER_QUERY_TEMPLATES_EN if lang_key == "en" else CHAPTER_QUERY_TEMPLATES
        chapter_template = profile_templates.get(chapter_id, "")
        return " ".join([chapter_title, chapter_type, required, keywords, bindings, chapter_template, tfl_focus]).strip()

    @staticmethod
    def _fallback_citation() -> List[Dict]:
        return [
            {
                "citation_id": "SYS_1",
                "source_file": "system::fallback",
                "source_group": "system",
                "table_ref": "",
                "page": 0,
                "chunk_id": "system-fallback",
                "quality_tag": "fallback",
                "fact_count": 0,
                "quality_score": 0.0,
                "excerpt": "当前未检索到高质量证据，文本将保留证据边界说明。",
                "score": 0.0,
            }
        ]

    @staticmethod
    def _table_name_from_source(source_file: str) -> str:
        source_file = str(source_file or "")
        if source_file.startswith("tfl::"):
            return source_file.split("tfl::", 1)[1]
        return ""

    @staticmethod
    def _allowed_refs(allowed_tables: Set[str]) -> Set[str]:
        refs = set()
        for table_name in allowed_tables:
            ref = extract_table_reference(table_name)
            if ref:
                refs.add(ref)
        return refs

    def _prioritize_citations(self, citations: List[Dict], chapter_type: str, allowed_tables: List[str]) -> List[Dict]:
        if not citations:
            return []

        allowed_table_set = {str(name).strip() for name in allowed_tables if str(name).strip()}
        allowed_refs = self._allowed_refs(allowed_table_set)

        def _priority(cite: Dict):
            source_file = str(cite.get("source_file", ""))
            table_name = self._table_name_from_source(source_file)
            table_ref = str(cite.get("table_ref", "")).strip()
            quality_tag = str(cite.get("quality_tag", ""))
            quality_score = float(cite.get("quality_score", 0.0))
            fact_count = int(cite.get("fact_count", 0) or 0)
            score = float(cite.get("score", 0.0) or 0.0)
            is_tfl = source_file.startswith("tfl::")
            is_tfl_pdf = source_file.startswith("tfl_pdf::")
            in_binding = (is_tfl and table_name in allowed_table_set) or (is_tfl_pdf and table_ref in allowed_refs)

            if chapter_type in {"RESULTS", "SAFETY"}:
                page = int(cite.get("page", 0) or 0)
                if is_tfl_pdf and page > 0 and fact_count > 0:
                    source_rank = 0
                elif is_tfl_pdf:
                    source_rank = 1
                elif is_tfl:
                    source_rank = 2 if fact_count > 0 else 3
                else:
                    source_rank = 4
                quality_penalty = 0 if quality_tag not in {"code_only", "missing_summary", "pdf_context"} else 1
                return (
                    source_rank,
                    0 if in_binding else 1,
                    quality_penalty,
                    -quality_score,
                    -page,
                    -fact_count,
                    -score,
                )

            if chapter_type == "DISCUSSION":
                source_rank = 0 if is_tfl or is_tfl_pdf else 1
                return (source_rank, -quality_score, -fact_count, -score)

            source_rank = 0 if source_file.startswith("sap::") else 1 if source_file.startswith("spec") else 2
            return (source_rank, -quality_score, -score)

        ranked = sorted(citations, key=_priority)
        if chapter_type in {"RESULTS", "SAFETY"}:
            has_good_tfl = any(
                (
                    str(row.get("source_file", "")).startswith("tfl::")
                    or str(row.get("source_file", "")).startswith("tfl_pdf::")
                )
                and str(row.get("quality_tag", "")) not in {"code_only", "missing_summary", "pdf_context"}
                for row in ranked
            )
            if has_good_tfl:
                ranked = [
                    row
                    for row in ranked
                    if not (
                        str(row.get("source_file", "")).startswith("tfl::")
                        and str(row.get("quality_tag", "")) in {"code_only", "missing_summary"}
                    )
                ]
            return ranked[:24]
        return ranked[:20]

    def _retrieve_evidence(self, query: str, chapter_schema: Dict, context_bundle: Dict, task: Dict) -> Dict:
        chapter_type = str(chapter_schema.get("chapter_type", "METHODS")).upper()
        allowed_tables = list(task.get("binding", {}).get("task_bindings", []))
        query_context = {
            "chapter_id": int(chapter_schema.get("chapter_id", 0) or 0),
            "chapter_type": chapter_type,
            "required_subsections": chapter_schema.get("required_subsections", []),
            "chapter_keywords": chapter_schema.get("topic_keywords", []),
            "chapter_domains": chapter_schema.get("evidence_domains", []),
            "bindings": task.get("binding", {}).get("task_bindings", []),
            "allowed_tables": allowed_tables,
            "strict_binding": chapter_type in {"RESULTS", "SAFETY"},
            "global_facts": context_bundle.get("global_facts", {}),
            "benchmark_profile": context_bundle.get("benchmark_profile", ""),
        }
        retrieved = self.retriever.search(query=query, query_context=query_context)
        citations = self._prioritize_citations(retrieved.get("all_citations", []), chapter_type, allowed_tables)
        if not citations:
            citations = self._fallback_citation()
            retrieved.setdefault("coverage", {})
            retrieved["coverage"]["fallback"] = 1
        retrieved["all_citations"] = citations
        return retrieved

    def generate(self, chapter_schema: Dict, context_bundle: Dict) -> Dict:
        task = self._plan_chapter_task(chapter_schema, context_bundle)
        query = self._build_query(chapter_schema, context_bundle, task)
        retrieved = self._retrieve_evidence(query, chapter_schema, context_bundle, task)
        citations = retrieved.get("all_citations", []) or self._fallback_citation()

        payload = self.writer.generate_chapter(chapter_schema, context_bundle, citations)
        payload["chapter_id"] = chapter_schema["chapter_id"]
        payload["title"] = chapter_schema["title"]
        payload["task"] = task
        payload["retrieval"] = retrieved

        valid_reference_set = set(context_bundle.get("valid_reference_set", []))
        payload["quality_flags"] = self.validator.validate(payload, chapter_schema, valid_reference_set=valid_reference_set)
        return payload
