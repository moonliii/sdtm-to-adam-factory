"""Chapter writer for CSR generation."""

from __future__ import annotations

import re
from typing import Dict, List

import config
from src.logic.csr.facts import (
    clean_text,
    expand_reference_token,
    extract_numeric_facts,
    extract_table_references,
    normalize_numeric_token,
)
from src.utils.robust_json_parser import safe_json_loads


ROLE_INSTRUCTIONS = {
    "METHODS": "你负责方法学章节写作，优先保证术语一致、流程清晰、可审评。",
    "RESULTS": "你负责结果章节写作，只能基于证据进行客观转述，不可编造。",
    "SAFETY": "你负责安全性章节写作，重点描述AE/SAE及关键安全指标，语气保持中立。",
    "DISCUSSION": "你负责讨论章节写作，基于证据归纳结论并明确证据边界。",
}

ROLE_INSTRUCTIONS_EN = {
    "METHODS": "You write methods chapters with consistent terminology and regulatory clarity.",
    "RESULTS": "You write results chapters with objective evidence-grounded statements only.",
    "SAFETY": "You write safety chapters focused on AE/SAE and key safety outcomes, neutral tone.",
    "DISCUSSION": "You write discussion chapters by synthesizing evidence and stating limitations clearly.",
}

INLINE_CITATION_PATTERN = re.compile(r"\[(?:[A-Z]+_[0-9]+|citation:\s*[^\]]+)\]", re.IGNORECASE)


STYLE_GUIDE_BY_TYPE = {
    "METHODS": (
        "方法学小节写法应接近成熟CSR：优先说明研究设计、分析集(FAS/PPS/SS)、统计方法"
        "（t检验/Wilcoxon/卡方/Fisher/ANCOVA等）与缺失值处理规则。"
    ),
    "RESULTS": (
        "结果小节写法应采用“指标定义 -> 分析集与样本量 -> 组间数值 -> 统计检验/显著性 ->"
        " 临床解释”的顺序，尽量写出均值/标准差/百分比/P值/95%CI等可核验要素。"
    ),
    "SAFETY": (
        "安全性小节写法应覆盖AE/SAE/器械缺陷/二次手术等核心维度，明确发生率与分组差异；"
        "若证据不足，需指出缺失项而非泛化结论。"
    ),
    "DISCUSSION": (
        "讨论小节应先归纳疗效证据，再归纳安全性证据，随后给出获益-风险评估、局限性与总体结论，"
        "避免直接粘贴原始证据长段。"
    ),
}

STYLE_GUIDE_BY_TYPE_EN = {
    "METHODS": (
        "Write methods in mature CSR style: study design, analysis sets (FAS/PPS/SS), "
        "statistical methods and missing data handling."
    ),
    "RESULTS": (
        "Follow the order: endpoint definition -> analysis set/sample size -> between-group values -> "
        "statistical significance -> clinical interpretation."
    ),
    "SAFETY": (
        "Cover AE/SAE/device deficiencies/secondary surgeries with group-wise incidence and neutral interpretation."
    ),
    "DISCUSSION": (
        "Summarize efficacy evidence, safety evidence, benefit-risk balance, limitations, and conclusion."
    ),
}

SUBSECTION_TRANSLATIONS = {
    # ---- Chapter 1: Title Page ----
    "研究标题": "Study Title",
    "试验产品": "Investigational Product",
    "适应症": "Indication",
    "研究设计摘要": "Study Design Summary",
    "方案编号": "Protocol Number",
    "报告日期与版本": "Report Date and Version",
    # ---- Chapter 2: Synopsis ----
    "研究目的": "Study Objectives",
    "研究设计与方法摘要": "Study Design and Methods Summary",
    "样本量": "Sample Size",
    "终点": "Endpoints",
    "关键结果": "Key Results",
    "结论": "Conclusions",
    # ---- Chapter 3: Table of Contents ----
    "主目录": "Main Table of Contents",
    "表目录": "List of Tables",
    "图目录": "List of Figures",
    # ---- Chapter 4: Abbreviations and Definitions ----
    "缩略语": "Abbreviations",
    "术语定义": "Definitions of Terms",
    "分析集定义": "Analysis Set Definitions",
    # ---- Chapter 5: Ethics ----
    "伦理审批": "Ethics Approval",
    "知情同意": "Informed Consent",
    "伦理合规声明": "Ethics Compliance Statement",
    # ---- Chapter 6: Investigators ----
    "申办方组织与职责": "Sponsor Organization and Responsibilities",
    "研究中心与研究者": "Study Sites and Investigators",
    "监督委员会与职责": "Oversight Committees and Responsibilities",
    # ---- Chapter 7: Introduction ----
    "背景与立题依据": "Background and Rationale",
    "已知获益与风险": "Known Benefits and Risks",
    "临床未满足需求": "Unmet Clinical Need",
    # ---- Chapter 8: Study Objectives ----
    "主要目标": "Primary Objective",
    "次要目标": "Secondary Objectives",
    "探索性目标": "Exploratory Objectives",
    "对应终点": "Corresponding Endpoints",
    # ---- Chapter 9: Investigational Plan ----
    "总体设计": "Overall Study Design",
    "随机化与盲法": "Randomization and Blinding",
    "治疗方案": "Treatment Regimen",
    "访视与评估计划": "Visit Schedule",
    "统计方法计划": "Statistical Methods",
    "数据处理原则": "Data Handling",
    # ---- Chapter 10: Study Patients ----
    "受试者流向": "Subject Disposition",
    "入组与完成情况": "Enrollment and Completion",
    "方案偏离": "Protocol Deviations",
    "人口学及基线特征": "Demographic and Baseline Characteristics",
    "既往病史与合并用药": "Medical History and Concomitant Medications",
    # ---- Chapter 11: Efficacy Evaluation ----
    "疗效分析集": "Efficacy Analysis Set",
    "主要终点分析": "Primary Endpoint Analysis",
    "次要终点分析": "Secondary Endpoint Analysis",
    "离焦曲线及视觉质量": "Defocus Curve and Visual Quality",
    "疗效结论": "Efficacy Conclusions",
    # ---- Chapter 12: Safety Evaluation ----
    "安全性分析集": "Safety Analysis Set",
    "不良事件概述": "Adverse Event Overview",
    "严重不良事件": "Serious Adverse Events",
    "术后检查与器械缺陷": "Postoperative Examinations and Device Deficiencies",
    "安全性结论": "Safety Conclusions",
    # ---- Chapter 13: Discussion and Conclusions ----
    "疗效结果解读": "Interpretation of Efficacy Results",
    "安全性结果解读": "Interpretation of Safety Results",
    "获益-风险评估": "Benefit-Risk Assessment",
    "研究局限性": "Study Limitations",
    "总体结论": "Overall Conclusions",
    # ---- Chapter 14: Tables, Figures and Graphs ----
    "关键人口学图表": "Key Demographic Tables and Figures",
    "关键疗效图表": "Key Efficacy Tables and Figures",
    "关键安全性图表": "Key Safety Tables and Figures",
    "重要清单索引": "Important Listings Index",
    # ---- Chapter 15: References ----
    "法规与指南": "Regulations and Guidelines",
    "统计分析与方法来源": "Statistical Analysis and Methods Sources",
    "其他文献来源": "Other Literature Sources",
    # ---- Chapter 16: Appendices ----
    "附录清单": "Appendix Listings",
    "受试者列表索引": "Subject Listing Index",
    "关键原始输出索引": "Key Raw Output Index",
    "版本与追溯信息": "Version and Traceability Information",
}


def _strip_inline_citation_marks(text: str) -> str:
    cleaned = INLINE_CITATION_PATTERN.sub("", str(text or ""))
    cleaned = re.sub(r"\s+([，。；：！？,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _split_markdown_paragraphs(markdown_text: str) -> List[str]:
    out: List[str] = []
    for block in re.split(r"\n\s*\n", (markdown_text or "").strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        body = [line for line in lines if not line.startswith("#")]
        text = "\n".join(body).strip()
        if text:
            out.append(text)
    return out


def _extract_table_references(text: str) -> List[str]:
    return extract_table_references(text, max_refs=300)


def _normalize_fact_key(label: str) -> str:
    key = re.sub(r"\s+", "", (label or "").lower())
    key = re.sub(r"[^a-z0-9\u4e00-\u9fff_]", "", key)
    return key[:64]


def _extract_facts_from_markdown(markdown_text: str, paragraphs: List[Dict]) -> List[Dict]:
    facts: List[Dict] = []
    seen = set()
    for row in paragraphs:
        paragraph_id = str(row.get("paragraph_id", ""))
        text = str(row.get("text", ""))
        cite_ids = list(row.get("citation_ids", []))
        for fact in extract_numeric_facts(text, max_facts=10):
            name = _normalize_fact_key(fact.get("name", ""))
            value = str(fact.get("value", "")).strip()
            unit = str(fact.get("unit", "")).strip()
            if not name or not value:
                continue
            fact_value = normalize_numeric_token(f"{value}{unit}".strip()) or f"{value}{unit}".strip()
            key = (name, fact_value, paragraph_id)
            if key in seen:
                continue
            seen.add(key)
            facts.append(
                {
                    "fact_key": name,
                    "fact_value": fact_value,
                    "paragraph_id": paragraph_id,
                    "source_citation_ids": cite_ids,
                }
            )

    if facts:
        return facts

    refs = _extract_table_references(markdown_text)
    return [
        {
            "fact_key": f"reference_{idx+1}",
            "fact_value": ref,
            "paragraph_id": "",
            "source_citation_ids": [],
        }
        for idx, ref in enumerate(refs[:10])
    ]


class CSRWriter:
    def __init__(self):
        self.model_name = getattr(config, "CSR_MODEL_NAME", getattr(config, "CHAT_MODEL_NAME", "qwen-plus"))
        self.temperature = float(getattr(config, "CSR_TEMPERATURE", 0.2))

    @staticmethod
    def _resolve_chapter_type(chapter: Dict) -> str:
        return str(chapter.get("chapter_type", "METHODS")).upper()

    @staticmethod
    def _resolve_language_mode(context_bundle: Dict, citations: List[Dict]) -> str:
        profile = context_bundle.get("benchmark_profile", {})
        if isinstance(profile, dict):
            language = str(profile.get("language", "")).strip().lower()
            if language in {"zh", "en"}:
                return language

        sample = " ".join([str(context_bundle.get("tfl_focus", ""))] + [str(c.get("source_file", "")) for c in citations[:8]])
        if re.search(r"\b(Table|Figure|Listing|List)\b", sample, flags=re.IGNORECASE):
            return "en"
        return "zh"

    @staticmethod
    def _render_subtitle(subtitle: str, language_mode: str) -> str:
        title = str(subtitle or "").strip()
        if language_mode == "en":
            return SUBSECTION_TRANSLATIONS.get(title, title)
        return title

    @staticmethod
    def _compact_context_for_prompt(context_bundle: Dict) -> Dict:
        compact = dict(context_bundle or {})
        valid_refs = compact.pop("valid_reference_set", [])
        if isinstance(valid_refs, list):
            compact["valid_reference_count"] = len(valid_refs)
            compact["valid_reference_examples"] = valid_refs[:20]

        approved = compact.get("approved_chapters", [])
        if isinstance(approved, list) and len(approved) > 4:
            compact["approved_chapters"] = approved[-4:]

        global_facts = compact.get("global_facts", {})
        if isinstance(global_facts, dict) and len(global_facts) > 16:
            compact["global_facts"] = {k: global_facts[k] for k in sorted(global_facts.keys())[:16]}
        return compact

    @staticmethod
    def _facts_from_citation(citation: Dict, max_facts: int = 6) -> List[Dict]:
        excerpt = str(citation.get("excerpt", "") or "")
        if not excerpt:
            return []
        return extract_numeric_facts(excerpt, max_facts=max_facts)

    def _citation_cards(self, citations: List[Dict]) -> List[Dict]:
        cards: List[Dict] = []
        for cite in citations[:24]:
            cards.append(
                {
                    "citation_id": cite.get("citation_id", ""),
                    "source_file": cite.get("source_file", ""),
                    "table_ref": cite.get("table_ref", ""),
                    "page": cite.get("page", 0),
                    "quality_tag": cite.get("quality_tag", ""),
                    "fact_count": int(cite.get("fact_count", 0)),
                    "score": float(cite.get("score", 0.0)),
                    "facts": self._facts_from_citation(cite, max_facts=5),
                    "excerpt": str(cite.get("excerpt", ""))[:360],
                }
            )
        return cards

    @staticmethod
    def _expand_reference(ref: str) -> List[str]:
        return expand_reference_token(ref, max_span=80)

    @staticmethod
    def _extract_title_from_citation(citation: Dict) -> str:
        source_file = str(citation.get("source_file", ""))
        if source_file.startswith("tfl::"):
            raw = source_file.split("tfl::", 1)[1]
        else:
            raw = str(citation.get("excerpt", ""))[:80]
        raw = clean_text(raw)
        raw = re.sub(
            r"^(表|图|清单|Table|Figure|Listing|List)\s*\d+(?:[.-]\d+)*(?:\s*[-~至]\s*\d+(?:[.-]\d+)*)?\s*\.?\s*",
            "",
            raw,
            flags=re.IGNORECASE,
        )
        if raw:
            return raw[:60]
        return "Referenced item"

    @staticmethod
    def _chapter14_bucket(citation: Dict, ref: str, language_mode: str) -> str:
        text = " ".join(
            [
                str(citation.get("domain", "")),
                str(citation.get("quality_tag", "")),
                str(citation.get("excerpt", "")),
                str(citation.get("source_file", "")),
            ]
        ).lower()
        if ref.lower().startswith("listing") or ref.startswith("清单") or ref.lower().startswith("list"):
            return "Important Listings Index" if language_mode == "en" else "重要清单索引"
        if any(k in text for k in ("safety", "ae", "sae", "不良", "器械缺陷", "眼压", "裂隙灯")):
            return "Key Safety Tables and Figures" if language_mode == "en" else "关键安全性图表"
        if any(k in text for k in ("patients", "人口学", "基线", "入组", "方案偏离", "病史", "用药")):
            return "Key Demographic Tables and Figures" if language_mode == "en" else "关键人口学图表"
        return "Key Efficacy Tables and Figures" if language_mode == "en" else "关键疗效图表"

    def _chapter14_structured_payload(
        self,
        chapter: Dict,
        citations: List[Dict],
        chapter_type: str,
        language_mode: str,
    ) -> Dict:
        if language_mode == "en":
            section_order = [
                "Key Demographic Tables and Figures",
                "Key Efficacy Tables and Figures",
                "Key Safety Tables and Figures",
                "Important Listings Index",
            ]
        else:
            section_order = ["关键人口学图表", "关键疗效图表", "关键安全性图表", "重要清单索引"]
        section_rows = {name: [] for name in section_order}
        table_refs: List[str] = []
        seen_items = set()

        for citation in citations:
            citation_id = str(citation.get("citation_id", "")).strip()
            if not citation_id:
                continue
            raw_ref = str(citation.get("table_ref", "")).strip()
            expanded_refs = self._expand_reference(raw_ref)
            if not expanded_refs:
                continue
            title = self._extract_title_from_citation(citation)
            page = int(citation.get("page", 0) or 0)
            page_text = f"（证据页{page}）" if page > 0 else ""
            for ref in expanded_refs:
                bucket = self._chapter14_bucket(citation, ref, language_mode)
                item_key = (bucket, ref, title)
                if item_key in seen_items:
                    continue
                seen_items.add(item_key)
                section_rows[bucket].append(
                    {
                        "line": f"- {ref}：{title}{page_text}",
                        "citation_id": citation_id,
                        "ref": ref,
                    }
                )
                if ref not in table_refs:
                    table_refs.append(ref)

        lines = [f"### {chapter.get('chapter_id')}. {chapter.get('title')}", ""]
        paragraphs: List[Dict] = []
        evidence_map: List[Dict] = []
        paragraph_idx = 1

        for section in section_order:
            lines.append(f"#### {section}")
            items = section_rows.get(section, [])
            if not items:
                if language_mode == "en":
                    placeholder = "- No enumerable entries (current evidence is insufficient for a complete index)."
                else:
                    placeholder = "- 暂无可枚举条目（当前证据不足以形成完整索引）。"
                lines.append(placeholder)
                para_text = placeholder
                cite_ids: List[str] = []
            else:
                for item in items:
                    lines.append(item["line"])
                para_text = "\n".join(item["line"] for item in items)
                cite_ids = sorted({item["citation_id"] for item in items if item.get("citation_id")})
            lines.append("")

            paragraph_id = f"p{paragraph_idx}"
            paragraph_idx += 1
            paragraphs.append({"paragraph_id": paragraph_id, "text": para_text, "citation_ids": cite_ids})
            evidence_map.append(
                {
                    "paragraph_id": paragraph_id,
                    "citation_ids": cite_ids,
                    "support_type": chapter_type.lower(),
                }
            )

        draft_markdown = "\n".join(lines).strip()
        extracted_facts = [
            {
                "fact_key": f"reference_{idx+1}",
                "fact_value": ref,
                "paragraph_id": "",
                "source_citation_ids": [],
            }
            for idx, ref in enumerate(table_refs[:200])
        ]
        return {
            "draft_markdown": draft_markdown,
            "paragraphs": paragraphs,
            "evidence_map": evidence_map,
            "table_references": table_refs,
            "extracted_facts": extracted_facts,
        }

    def _build_prompt(self, chapter: Dict, context_bundle: Dict, citations: List[Dict], language_mode: str) -> str:
        chapter_type = self._resolve_chapter_type(chapter)
        role = (
            ROLE_INSTRUCTIONS_EN.get(chapter_type, ROLE_INSTRUCTIONS_EN["METHODS"])
            if language_mode == "en"
            else ROLE_INSTRUCTIONS.get(chapter_type, ROLE_INSTRUCTIONS["METHODS"])
        )
        style_guide = (
            STYLE_GUIDE_BY_TYPE_EN.get(chapter_type, STYLE_GUIDE_BY_TYPE_EN["METHODS"])
            if language_mode == "en"
            else STYLE_GUIDE_BY_TYPE.get(chapter_type, STYLE_GUIDE_BY_TYPE["METHODS"])
        )
        required_subsections = list(chapter.get("required_subsections", []))
        rendered_subsections = [self._render_subtitle(x, language_mode) for x in required_subsections]
        reference_slots = list(chapter.get("reference_slots", []))
        evidence_cards = self._citation_cards(citations)
        compact_context = self._compact_context_for_prompt(context_bundle)

        if language_mode == "en":
            boundary_rule = (
                "If evidence is insufficient, write 'Evidence is insufficient for a quantitative conclusion'. "
                "Do not use TODO/TBD/placeholders."
                if chapter_type in {"RESULTS", "SAFETY"}
                else "When evidence is insufficient, explicitly state evidence boundary and never fabricate."
            )
            # ICH E3 structural guidance for English prompts
            ich_e3_guidance = (
                "Follow ICH E3 guidelines for CSR structure. "
                "Generate a separate Markdown heading (####) and one or more paragraphs for EACH required subsection. "
                "Maintain a logical flow consistent with regulatory expectations."
            )
            # Additional statistical value instructions for RESULTS/SAFETY chapters
            stats_instruction = ""
            if chapter_type in {"RESULTS", "SAFETY"}:
                stats_instruction = (
                    "For each endpoint or safety outcome, report specific statistical values including "
                    "mean, SD (standard deviation), p-value, 95% CI (confidence interval), "
                    "sample sizes (N/n), and percentages where available in the evidence. "
                    "Present numerical results in a structured manner."
                )
            return f"""
You are a medical writer for Clinical Study Reports (CSR).
Generate Chapter {chapter.get('chapter_id')}: {chapter.get('title')}.

Chapter type: {chapter_type}
Role: {role}
Writing style: {style_guide}

ICH E3 structure guidance:
{ich_e3_guidance}

Hard requirements:
1. Must cover subsections: {rendered_subsections}
2. Each subsection MUST have its own Markdown heading (####) followed by dedicated paragraphs.
3. Each paragraph must bind at least one citation_id from the provided set only.
4. {boundary_rule}
5. Any table/figure/listing reference in text must map to evidence table_ref.
6. Write in English.
7. Do not output inline citation marks like [PROJ_1]/[SPEC_1]/[citation:xxx] in prose.
8. Reference slots: {reference_slots if reference_slots else ['None']}
{('9. ' + stats_instruction) if stats_instruction else ''}

Project context:
{compact_context}

Evidence cards:
{evidence_cards}

Return strict JSON:
{{
  "draft_markdown": "chapter markdown",
  "paragraphs": [
    {{"paragraph_id": "p1", "text": "paragraph text", "citation_ids": ["PROJ_1"]}}
  ],
  "evidence_map": [
    {{"paragraph_id": "p1", "citation_ids": ["PROJ_1"], "support_type": "{chapter_type.lower()}"}}
  ],
  "table_references": ["Table11-1"],
  "extracted_facts": [
    {{"fact_key": "fas_n", "fact_value": "120", "paragraph_id": "p1", "source_citation_ids": ["PROJ_1"]}}
  ]
}}
""".strip()

        boundary_rule = (
            "如证据不足，写“证据不足以给出定量结论”，禁止使用“待确认/暂无/未提供/TODO/TBD”。"
            if chapter_type in {"RESULTS", "SAFETY"}
            else "证据不足时需明确说明证据边界，禁止编造数据。"
        )

        return f"""
你是临床研究报告（CSR）医学写作专家。
请生成第{chapter.get('chapter_id')}章《{chapter.get('title')}》。

章节类型: {chapter_type}
角色要求: {role}
写作范式: {style_guide}

硬性要求:
1. 必须覆盖小节: {required_subsections}
2. 每个段落必须绑定至少1个 citation_id，且只能使用给定 citation_id。
3. {boundary_rule}
4. 引用图表编号时，必须与证据中的 table_ref 对应。
5. 输出中文正文，术语可保留英文缩写。
6. 正文中禁止出现 [PROJ_1]/[SPEC_1]/[citation:xxx] 这类标记，引用信息只放在 citation_ids/evidence_map。
7. 引用槽位: {reference_slots if reference_slots else ['无']}

项目上下文:
{compact_context}

证据卡片:
{evidence_cards}

严格输出 JSON 对象:
{{
  "draft_markdown": "章节Markdown",
  "paragraphs": [
    {{"paragraph_id": "p1", "text": "段落文本", "citation_ids": ["PROJ_1"]}}
  ],
  "evidence_map": [
    {{"paragraph_id": "p1", "citation_ids": ["PROJ_1"], "support_type": "{chapter_type.lower()}"}}
  ],
  "table_references": ["表3"],
  "extracted_facts": [
    {{"fact_key": "fas_n", "fact_value": "120", "paragraph_id": "p1", "source_citation_ids": ["PROJ_1"]}}
  ]
}}
""".strip()

    def _deterministic_paragraph(self, subtitle: str, citation: Dict, chapter_type: str, language_mode: str) -> str:
        ref = str(citation.get("table_ref", "")).strip() or str(citation.get("source_file", "")).strip() or (
            "provided evidence" if language_mode == "en" else "已给定证据"
        )
        page = int(citation.get("page", 0) or 0)
        page_text = (f"(evidence page {page})" if language_mode == "en" else f"（证据页{page}）") if page > 0 else ""
        facts = self._facts_from_citation(citation, max_facts=5)
        if facts:
            sep = ", " if language_mode == "en" else "，"
            fact_text = sep.join(
                f"{item.get('name', '')}={item.get('value', '')}{item.get('unit', '')}"
                for item in facts
                if str(item.get("value", "")).strip()
            )
            if language_mode == "en":
                if chapter_type in {"RESULTS", "SAFETY"}:
                    return (
                        f"For \"{subtitle}\", based on {ref} {page_text}, verifiable statistics are: {fact_text}. "
                        "This paragraph is restricted to evidence-grounded restatement."
                    )
                return f"For \"{subtitle}\", key information from {ref} {page_text} includes: {fact_text}."
            if chapter_type in {"RESULTS", "SAFETY"}:
                return f"针对“{subtitle}”，依据 {ref}{page_text} 可核验统计值为：{fact_text}。本段仅作证据内客观转述。"
            return f"针对“{subtitle}”，依据 {ref}{page_text} 的关键信息包括：{fact_text}。"

        excerpt = clean_text(str(citation.get("excerpt", "")))
        if len(excerpt) > 180:
            excerpt = excerpt[:180]
        if not excerpt:
            excerpt = "Available evidence provides related background information." if language_mode == "en" else "当前证据提供了相关背景信息。"
        if language_mode == "en":
            if chapter_type in {"RESULTS", "SAFETY"}:
                return (
                    f"For \"{subtitle}\", based on {ref} {page_text}, {excerpt}. "
                    "Current evidence is insufficient for a complete quantitative conclusion."
                )
            return f"For \"{subtitle}\", based on {ref} {page_text}, {excerpt}."
        if chapter_type in {"RESULTS", "SAFETY"}:
            return f"针对“{subtitle}”，依据 {ref}{page_text}，{excerpt}。当前证据不足以给出完整定量结论。"
        return f"针对“{subtitle}”，依据 {ref}{page_text}，{excerpt}。"

    def _deterministic_payload(self, chapter: Dict, citations: List[Dict], chapter_type: str, language_mode: str) -> Dict:
        default_section = "Core Content" if language_mode == "en" else "核心内容"
        required_subsections = list(chapter.get("required_subsections", [])) or [default_section]
        rendered_subsections = [self._render_subtitle(x, language_mode) for x in required_subsections]
        lines = [f"### {chapter.get('chapter_id')}. {chapter.get('title')}", ""]
        paragraphs: List[Dict] = []
        evidence_map: List[Dict] = []
        table_refs: List[str] = []

        usable_citations = citations or [
            {
                "citation_id": "SYS_1",
                "source_file": "system::fallback",
                "table_ref": "",
                "page": 0,
                "excerpt": (
                    "No structured evidence was retrieved; this text keeps conservative evidence boundaries."
                    if language_mode == "en"
                    else "系统未检索到结构化证据，当前文本仅保留监管友好的证据边界描述。"
                ),
                "fact_count": 0,
                "quality_tag": "fallback",
                "score": 0.0,
            }
        ]

        for idx, subtitle in enumerate(rendered_subsections, start=1):
            citation = usable_citations[(idx - 1) % len(usable_citations)]
            paragraph_id = f"p{idx}"
            citation_id = str(citation.get("citation_id", "")).strip()
            paragraph_text = self._deterministic_paragraph(subtitle, citation, chapter_type, language_mode)

            lines.append(f"#### {subtitle}")
            lines.append(paragraph_text)
            lines.append("")

            cite_ids = [citation_id] if citation_id else []
            paragraphs.append({"paragraph_id": paragraph_id, "text": paragraph_text, "citation_ids": cite_ids})
            evidence_map.append(
                {
                    "paragraph_id": paragraph_id,
                    "citation_ids": cite_ids,
                    "support_type": chapter_type.lower(),
                }
            )

            ref = str(citation.get("table_ref", "")).strip()
            if ref and ref not in table_refs:
                table_refs.append(ref)

        draft_markdown = "\n".join(lines).strip()
        return {
            "draft_markdown": draft_markdown,
            "paragraphs": paragraphs,
            "evidence_map": evidence_map,
            "table_references": table_refs or _extract_table_references(draft_markdown),
            "extracted_facts": _extract_facts_from_markdown(draft_markdown, paragraphs),
        }

    def _normalize_payload(self, payload: Dict, citations: List[Dict], chapter_type: str, language_mode: str) -> Dict:
        normalized = dict(payload or {})
        normalized.setdefault("draft_markdown", "")
        normalized.setdefault("paragraphs", [])
        normalized.setdefault("evidence_map", [])
        normalized.setdefault("table_references", [])
        normalized.setdefault("extracted_facts", [])
        normalized["draft_markdown"] = _strip_inline_citation_marks(normalized.get("draft_markdown", ""))

        known_ids = {str(item.get("citation_id", "")).strip() for item in citations if item.get("citation_id")}
        default_id = str(citations[0].get("citation_id", "")).strip() if citations else ""

        if not normalized["paragraphs"]:
            blocks = _split_markdown_paragraphs(normalized.get("draft_markdown", ""))
            normalized["paragraphs"] = [
                {
                    "paragraph_id": f"p{idx+1}",
                    "text": block,
                    "citation_ids": [default_id] if default_id else [],
                }
                for idx, block in enumerate(blocks)
            ]

        for paragraph in normalized["paragraphs"]:
            paragraph["paragraph_id"] = str(paragraph.get("paragraph_id", "")).strip() or "p1"
            paragraph["text"] = _strip_inline_citation_marks(str(paragraph.get("text", "")))
            raw_ids = paragraph.get("citation_ids", [])
            if not isinstance(raw_ids, list):
                raw_ids = []
            cite_ids = [str(cid).strip() for cid in raw_ids if str(cid).strip() in known_ids]
            if not cite_ids and default_id:
                cite_ids = [default_id]
            paragraph["citation_ids"] = cite_ids

        # Normalize markdown again after paragraph cleanup to avoid residual inline citation marks.
        normalized["draft_markdown"] = _strip_inline_citation_marks(normalized.get("draft_markdown", ""))

        evidence_map = normalized.get("evidence_map", [])
        mapped: List[Dict] = []
        if isinstance(evidence_map, list):
            for item in evidence_map:
                if not isinstance(item, dict):
                    continue
                paragraph_id = str(item.get("paragraph_id", "")).strip()
                raw_ids = item.get("citation_ids", [])
                if not isinstance(raw_ids, list):
                    raw_ids = []
                cite_ids = [str(cid).strip() for cid in raw_ids if str(cid).strip() in known_ids]
                if not cite_ids and default_id:
                    cite_ids = [default_id]
                mapped.append(
                    {
                        "paragraph_id": paragraph_id,
                        "citation_ids": cite_ids,
                        "support_type": str(item.get("support_type", chapter_type.lower())).lower(),
                    }
                )
        if not mapped:
            mapped = [
                {
                    "paragraph_id": row.get("paragraph_id", ""),
                    "citation_ids": list(row.get("citation_ids", [])),
                    "support_type": chapter_type.lower(),
                }
                for row in normalized["paragraphs"]
            ]
        normalized["evidence_map"] = mapped

        table_refs: List[str] = []
        for ref in normalized.get("table_references", []) if isinstance(normalized.get("table_references", []), list) else []:
            ref_text = str(ref).strip()
            if ref_text and ref_text not in table_refs:
                table_refs.append(ref_text)
        if not table_refs:
            table_refs.extend(_extract_table_references(normalized.get("draft_markdown", "")))
        if not table_refs:
            for cite in citations:
                ref = str(cite.get("table_ref", "")).strip()
                if ref and ref not in table_refs:
                    table_refs.append(ref)
        normalized["table_references"] = table_refs

        facts = normalized.get("extracted_facts", [])
        clean_facts: List[Dict] = []
        if isinstance(facts, list):
            for item in facts:
                if not isinstance(item, dict):
                    continue
                fact_key = _normalize_fact_key(str(item.get("fact_key", "")))
                fact_value = str(item.get("fact_value", "")).strip()
                if not fact_key or not fact_value:
                    continue
                fact_value = normalize_numeric_token(fact_value) or fact_value
                source_ids = item.get("source_citation_ids", [])
                if not isinstance(source_ids, list):
                    source_ids = []
                source_ids = [str(cid).strip() for cid in source_ids if str(cid).strip() in known_ids]
                clean_facts.append(
                    {
                        "fact_key": fact_key,
                        "fact_value": fact_value,
                        "paragraph_id": str(item.get("paragraph_id", "")).strip(),
                        "source_citation_ids": source_ids,
                    }
                )
        if not clean_facts:
            clean_facts = _extract_facts_from_markdown(normalized.get("draft_markdown", ""), normalized["paragraphs"])
        if not clean_facts and normalized["table_references"]:
            clean_facts = [
                {
                    "fact_key": f"reference_{idx+1}",
                    "fact_value": ref,
                    "paragraph_id": "",
                    "source_citation_ids": [],
                }
                for idx, ref in enumerate(normalized["table_references"][:8])
            ]
        normalized["extracted_facts"] = clean_facts
        normalized["chapter_type"] = chapter_type
        normalized["language_mode"] = language_mode
        normalized["citations"] = citations
        return normalized

    def generate_chapter(self, chapter: Dict, context_bundle: Dict, citations: List[Dict]) -> Dict:
        chapter_type = self._resolve_chapter_type(chapter)
        language_mode = self._resolve_language_mode(context_bundle, citations)
        prompt = self._build_prompt(chapter, context_bundle, citations, language_mode)

        payload = None
        try:
            from src.utils.llm_handler import call_llm

            response = call_llm(
                prompt=prompt,
                is_json_output=True,
                model_name=self.model_name,
                temperature=self.temperature,
            )
            parsed, success, _ = safe_json_loads(response)
            if success and isinstance(parsed, dict) and parsed.get("draft_markdown"):
                payload = parsed
        except Exception:
            payload = None

        if not isinstance(payload, dict):
            payload = self._deterministic_payload(chapter, citations, chapter_type, language_mode)
        if int(chapter.get("chapter_id", 0) or 0) == 14:
            payload = self._chapter14_structured_payload(chapter, citations, chapter_type, language_mode)

        return self._normalize_payload(payload, citations, chapter_type, language_mode)
