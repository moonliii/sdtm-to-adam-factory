"""CSR chapter registry and generation profile."""

from typing import Dict, List


CHAPTER_TYPE_BY_ID = {
    1: "METHODS",
    2: "METHODS",
    3: "METHODS",
    4: "METHODS",
    5: "METHODS",
    6: "METHODS",
    7: "METHODS",
    8: "METHODS",
    9: "METHODS",
    10: "RESULTS",
    11: "RESULTS",
    12: "SAFETY",
    13: "DISCUSSION",
    14: "RESULTS",
    15: "METHODS",
    16: "METHODS",
}

CHAPTER_STAGE_PRIORITY = {
    "METHODS": 1,
    "RESULTS": 2,
    "SAFETY": 3,
    "DISCUSSION": 4,
}

CHAPTER_REFERENCE_SLOTS_BY_ID = {
    2: ["关键结果引用", "主要终点引用"],
    9: ["方案来源引用", "统计方法引用"],
    10: ["受试者流向引用", "基线人口学引用", "方案偏离引用"],
    11: ["主要终点引用", "次要终点引用", "离焦曲线引用"],
    12: ["不良事件引用", "严重不良事件引用", "安全性实验室引用"],
    13: ["疗效证据引用", "安全性证据引用"],
    14: ["正文未纳入图表索引引用"],
    16: ["附录图表与清单引用"],
}


def _chapter(
    chapter_id: int,
    title: str,
    required_inputs: List[str],
    required_subsections: List[str],
    topic_keywords: List[str],
    evidence_domains: List[str],
    citation_density: int = 1,
    min_evidence: int = 4,
    min_numeric_facts: int = 0,
) -> Dict:
    chapter_type = CHAPTER_TYPE_BY_ID.get(chapter_id, "METHODS")
    return {
        "chapter_id": chapter_id,
        "title": title,
        "chapter_type": chapter_type,
        "required_inputs": required_inputs,
        "required_subsections": required_subsections,
        "citation_density": citation_density,
        "stage_priority": CHAPTER_STAGE_PRIORITY.get(chapter_type, 2),
        "reference_slots": CHAPTER_REFERENCE_SLOTS_BY_ID.get(chapter_id, []),
        "topic_keywords": topic_keywords,
        "evidence_domains": evidence_domains,
        "min_evidence": min_evidence,
        "min_numeric_facts": min_numeric_facts,
    }


CHAPTER_REGISTRY: List[Dict] = [
    _chapter(
        1,
        "Title Page",
        ["metadata", "regulatory"],
        ["研究标题", "试验产品", "适应症", "研究设计摘要", "方案编号", "报告日期与版本"],
        ["标题", "方案编号", "申办方", "产品", "适应症", "研究设计"],
        ["sap", "spec"],
        min_evidence=2,
    ),
    _chapter(
        2,
        "Synopsis",
        ["metadata", "tfl", "regulatory"],
        ["研究目的", "研究设计与方法摘要", "样本量", "终点", "关键结果", "结论"],
        ["研究目的", "样本量", "终点", "关键结果", "结论", "FAS", "PPS"],
        ["tfl", "sap", "spec"],
        min_evidence=5,
        min_numeric_facts=4,
    ),
    _chapter(
        3,
        "Table of Contents",
        ["previous_chapters"],
        ["主目录", "表目录", "图目录"],
        ["目录", "表", "图", "清单"],
        ["project"],
        min_evidence=1,
    ),
    _chapter(
        4,
        "Abbreviations and Definitions",
        ["metadata", "previous_chapters", "regulatory"],
        ["缩略语", "术语定义", "分析集定义"],
        ["缩略语", "术语", "FAS", "PPS", "SS", "定义"],
        ["sap", "spec", "tfl"],
        min_evidence=2,
    ),
    _chapter(
        5,
        "Ethics",
        ["metadata", "regulatory"],
        ["伦理审批", "知情同意", "伦理合规声明"],
        ["伦理", "IRB", "知情同意", "赫尔辛基", "GCP"],
        ["sap", "spec"],
        min_evidence=3,
    ),
    _chapter(
        6,
        "Investigators and Study Administrative Structure",
        ["metadata", "regulatory"],
        ["申办方组织与职责", "研究中心与研究者", "监督委员会与职责"],
        ["申办方", "研究中心", "研究者", "监查", "统计单位"],
        ["sap", "tfl", "spec"],
        min_evidence=3,
    ),
    _chapter(
        7,
        "Introduction",
        ["metadata", "regulatory"],
        ["背景与立题依据", "已知获益与风险", "临床未满足需求"],
        ["背景", "白内障", "人工晶状体", "获益", "风险", "临床需求"],
        ["sap", "spec", "tfl"],
        min_evidence=4,
    ),
    _chapter(
        8,
        "Study Objectives",
        ["metadata", "regulatory", "previous_chapters"],
        ["主要目标", "次要目标", "探索性目标", "对应终点"],
        ["主要目标", "次要目标", "探索性目标", "终点", "指标"],
        ["sap", "tfl", "spec"],
        min_evidence=4,
    ),
    _chapter(
        9,
        "Investigational Plan",
        ["metadata", "regulatory", "tfl"],
        ["总体设计", "随机化与盲法", "治疗方案", "访视与评估计划", "统计方法计划", "数据处理原则"],
        ["研究设计", "随机化", "盲法", "访视", "统计方法", "缺失值", "非劣效"],
        ["sap", "tfl", "spec"],
        min_evidence=5,
        min_numeric_facts=2,
    ),
    _chapter(
        10,
        "Study Patients",
        ["tfl", "previous_chapters"],
        ["受试者流向", "入组与完成情况", "方案偏离", "人口学及基线特征", "既往病史与合并用药"],
        ["入组", "完成", "脱落", "方案偏离", "人口学", "基线", "病史", "合并用药", "中心"],
        ["tfl", "tfl_pdf", "sap"],
        min_evidence=6,
        min_numeric_facts=6,
    ),
    _chapter(
        11,
        "Efficacy Evaluation",
        ["tfl", "previous_chapters", "regulatory"],
        ["疗效分析集", "主要终点分析", "次要终点分析", "离焦曲线及视觉质量", "疗效结论"],
        ["疗效", "主要终点", "次要终点", "离焦曲线", "BCDVA", "DCIVA", "P值", "95%CI"],
        ["tfl", "tfl_pdf", "sap"],
        min_evidence=8,
        min_numeric_facts=10,
    ),
    _chapter(
        12,
        "Safety Evaluation",
        ["tfl", "previous_chapters", "regulatory"],
        ["安全性分析集", "不良事件概述", "严重不良事件", "术后检查与器械缺陷", "安全性结论"],
        ["安全性", "不良事件", "严重不良事件", "器械缺陷", "眼压", "裂隙灯", "二次手术"],
        ["tfl", "tfl_pdf", "sap"],
        min_evidence=8,
        min_numeric_facts=10,
    ),
    _chapter(
        13,
        "Discussion and Overall Conclusions",
        ["tfl", "previous_chapters", "regulatory"],
        ["疗效结果解读", "安全性结果解读", "获益-风险评估", "研究局限性", "总体结论"],
        ["讨论", "结论", "获益", "风险", "局限性", "临床意义"],
        ["tfl", "sap", "spec"],
        min_evidence=6,
        min_numeric_facts=4,
    ),
    _chapter(
        14,
        "Tables, Figures and Graphs Referred to but Not Included in the Text",
        ["tfl", "previous_chapters"],
        ["关键人口学图表", "关键疗效图表", "关键安全性图表", "重要清单索引"],
        ["图表", "清单", "索引", "表", "图"],
        ["tfl", "tfl_pdf"],
        min_evidence=6,
    ),
    _chapter(
        15,
        "References",
        ["regulatory", "previous_chapters"],
        ["法规与指南", "统计分析与方法来源", "其他文献来源"],
        ["参考文献", "ICH", "GCP", "统计方法"],
        ["spec", "sap", "project"],
        min_evidence=3,
    ),
    _chapter(
        16,
        "Appendices",
        ["tfl", "metadata", "regulatory"],
        ["附录清单", "受试者列表索引", "关键原始输出索引", "版本与追溯信息"],
        ["附录", "清单", "列表", "索引", "追溯"],
        ["tfl", "project", "sap"],
        min_evidence=4,
    ),
]


CHAPTER_BY_ID = {chapter["chapter_id"]: chapter for chapter in CHAPTER_REGISTRY}


# ---------------------------------------------------------------------------
# Multi-study profile overrides
# ---------------------------------------------------------------------------
# Each profile key maps to a dict of {chapter_id: partial_override_dict}.
# Only the fields present in the override are merged; everything else is
# inherited from the base CHAPTER_REGISTRY entry.
# ---------------------------------------------------------------------------

PROFILE_CHAPTER_OVERRIDES: Dict[str, Dict[int, Dict]] = {
    "default": {},  # IOL study — uses base CHAPTER_REGISTRY as-is
    "pilot_900172": {
        # ---- Chapters 7-9: Methods (Alzheimer's disease trial) ----
        7: {
            "required_subsections": [
                "Background and Rationale",
                "Known Benefits and Risks",
                "Unmet Clinical Need",
            ],
            "topic_keywords": [
                "background",
                "Alzheimer",
                "dementia",
                "cholinesterase",
                "donepezil",
                "benefits",
                "risks",
                "unmet need",
                "cognitive decline",
            ],
        },
        8: {
            "required_subsections": [
                "Primary Objective",
                "Secondary Objectives",
                "Exploratory Objectives",
            ],
            "topic_keywords": [
                "primary objective",
                "secondary objective",
                "exploratory objective",
                "ADAS-Cog",
                "CIBIC+",
                "NPI-X",
                "endpoint",
                "cognitive function",
            ],
        },
        9: {
            "required_subsections": [
                "Overall Study Design",
                "Randomization and Blinding",
                "Treatment Regimen",
                "Visit Schedule",
                "Statistical Methods",
                "Data Handling",
            ],
            "topic_keywords": [
                "study design",
                "randomization",
                "blinding",
                "treatment",
                "visit schedule",
                "statistical methods",
                "ANCOVA",
                "LOCF",
                "MMRM",
                "missing data",
                "sample size",
            ],
        },
        # ---- Chapters 10-13: Results / Safety / Discussion ----
        10: {
            "required_subsections": [
                "Subject Disposition",
                "Enrollment and Completion",
                "Protocol Deviations",
                "Demographic and Baseline Characteristics",
                "Prior and Concomitant Medications",
            ],
            "topic_keywords": [
                "subject disposition",
                "enrollment",
                "completion",
                "discontinuation",
                "protocol deviation",
                "demographics",
                "baseline",
                "MMSE",
                "prior medications",
                "concomitant medications",
            ],
        },
        11: {
            "required_subsections": [
                "Efficacy Analysis Set",
                "Primary Endpoint Analysis (ADAS-Cog 11)",
                "Secondary Endpoint Analysis (CIBIC+)",
                "Secondary Endpoint Analysis (NPI-X)",
                "Efficacy Conclusions",
            ],
            "topic_keywords": [
                "efficacy",
                "ADAS-Cog",
                "CIBIC+",
                "NPI-X",
                "primary endpoint",
                "secondary endpoint",
                "ANCOVA",
                "LOCF",
                "p-value",
                "confidence interval",
                "cognitive function",
            ],
        },
        12: {
            "required_subsections": [
                "Safety Analysis Set",
                "Adverse Events Overview",
                "Serious Adverse Events",
                "Deaths",
                "Laboratory Evaluations",
                "Vital Signs",
                "ECG Findings",
                "Safety Conclusions",
            ],
            "topic_keywords": [
                "safety",
                "adverse events",
                "serious adverse events",
                "deaths",
                "laboratory",
                "vital signs",
                "ECG",
                "safety analysis set",
            ],
        },
        13: {
            "required_subsections": [
                "Interpretation of Efficacy Results",
                "Interpretation of Safety Results",
                "Benefit-Risk Assessment",
                "Study Limitations",
                "Overall Conclusions",
            ],
            "topic_keywords": [
                "efficacy interpretation",
                "safety interpretation",
                "benefit-risk",
                "limitations",
                "conclusions",
                "clinical significance",
            ],
        },
    },
}


def get_chapter_registry(profile_name: str = "default") -> List[Dict]:
    """Return a chapter registry merged with *profile_name* overrides.

    Unknown profile names silently fall back to the default (no overrides).
    The returned list always has the same length and chapter ordering as the
    base ``CHAPTER_REGISTRY``.
    """
    overrides = PROFILE_CHAPTER_OVERRIDES.get(profile_name, {})
    if not overrides:
        return list(CHAPTER_REGISTRY)
    merged: List[Dict] = []
    for chapter in CHAPTER_REGISTRY:
        chapter_id = chapter["chapter_id"]
        if chapter_id in overrides:
            updated = dict(chapter)
            updated.update(overrides[chapter_id])
            merged.append(updated)
        else:
            merged.append(chapter)
    return merged


def get_chapter_by_id(profile_name: str = "default") -> Dict[int, Dict]:
    """Return a {chapter_id: chapter} mapping for the given profile."""
    return {ch["chapter_id"]: ch for ch in get_chapter_registry(profile_name)}
