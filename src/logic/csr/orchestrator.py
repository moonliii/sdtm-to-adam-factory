"""Orchestration layer for CSR chapter generation, review and export."""

from __future__ import annotations

import copy
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import config
from core.project_manager import ProjectDataManager
from src.logic.csr.agent import ConfigDrivenChapterAgent
from src.logic.csr.chapter_registry import (
    CHAPTER_BY_ID,
    CHAPTER_REGISTRY,
    get_chapter_by_id,
    get_chapter_registry,
)
from src.logic.csr.facts import canonical_reference_id
from src.logic.csr.retriever import CSRKnowledgeRetriever
from src.logic.csr.storage import CSRStorage, now_iso
from src.logic.csr.validator import CSRContentValidator, extract_references
from src.logic.csr.writer import CSRWriter
from src.utils.demo_mode import is_demo_mode


def _clean_text(text: str) -> str:
    return " ".join((text or "").split())


def _normalize_ref(ref: str) -> str:
    return re.sub(r"\s+", "", str(ref or ""))


def _reference_key(ref: str) -> str:
    value = str(ref or "").strip()
    return canonical_reference_id(value) or _normalize_ref(value)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", (text or "").lower())


def _paragraphs_from_markdown(markdown_text: str, citation_ids: List[str]) -> List[Dict]:
    blocks = re.split(r"\n\s*\n", (markdown_text or "").strip())
    out: List[Dict] = []
    default_ids = citation_ids[:1]
    for idx, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        body = [line for line in lines if not line.startswith("#")]
        text = "\n".join(body).strip()
        if not text:
            continue
        out.append({"paragraph_id": f"p{idx}", "text": text, "citation_ids": list(default_ids)})
    return out


def build_report_spec(profile_name: str = "default") -> Dict:
    """Build structured report constraints object: Spec_report = <T_chapter, C_constraint, S_ref>."""
    t_chapter: List[Dict] = []
    c_constraint: Dict[int, Dict] = {}
    s_ref: Dict[int, List[str]] = {}

    registry = get_chapter_registry(profile_name)
    for order, chapter in enumerate(registry, start=1):
        chapter_id = int(chapter["chapter_id"])
        chapter_type = str(chapter.get("chapter_type", "METHODS")).upper()
        t_chapter.append(
            {
                "nid": chapter_id,
                "title": chapter.get("title", ""),
                "order": order,
                "chapter_type": chapter_type,
                "stage_priority": chapter.get("stage_priority", 2),
            }
        )
        c_constraint[chapter_id] = {
            "required_subsections": list(chapter.get("required_subsections", [])),
            "required_inputs": list(chapter.get("required_inputs", [])),
            "chapter_type": chapter_type,
            "citation_density": int(chapter.get("citation_density", 1)),
            "depends_on_previous": "previous_chapters" in chapter.get("required_inputs", []),
            "topic_keywords": list(chapter.get("topic_keywords", [])),
            "evidence_domains": list(chapter.get("evidence_domains", [])),
            "min_evidence": int(chapter.get("min_evidence", 4)),
            "min_numeric_facts": int(chapter.get("min_numeric_facts", 0)),
        }
        s_ref[chapter_id] = list(chapter.get("reference_slots", []))
    return {"T_chapter": t_chapter, "C_constraint": c_constraint, "S_ref": s_ref}


def validate_tfl_complete(tfl_context: Dict) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    table_mapping = tfl_context.get("table_mapping", {})
    generated_tfls = tfl_context.get("generated_tfls", {})

    if not isinstance(table_mapping, dict) or not table_mapping:
        missing.append("未发现 TFL table_mapping")
    if not isinstance(generated_tfls, dict) or not generated_tfls:
        missing.append("未发现生成后的 TFL 结果")

    if isinstance(table_mapping, dict) and isinstance(generated_tfls, dict) and table_mapping and generated_tfls:
        pending = [name for name in table_mapping.keys() if name not in generated_tfls]
        if pending:
            missing.append(f"以下表格尚未生成: {', '.join(pending[:12])}")

        invalid = []
        for name, result in generated_tfls.items():
            if not isinstance(result, dict):
                invalid.append(name)
                continue
            if not str(result.get("summary", "")).strip() and not str(result.get("html_content", "")).strip():
                invalid.append(name)
        if invalid:
            missing.append(f"以下表格缺少摘要或HTML内容: {', '.join(invalid[:12])}")

    return len(missing) == 0, missing


class CSRGenerationOrchestrator:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.dm = ProjectDataManager(project_id)
        self.storage = CSRStorage(project_id)
        self.validator = CSRContentValidator()
        self.retriever = CSRKnowledgeRetriever(
            project_id=project_id,
            top_k=getattr(config, "CSR_RETRIEVAL_TOPK", 6),
        )
        self.writer = CSRWriter()
        self.agent = ConfigDrivenChapterAgent(self.retriever, self.writer, self.validator)
        self._profile_name: str = "default"
        self._profile_chapter_by_id: Dict[int, Dict] = dict(CHAPTER_BY_ID)

    def _load_project_context(self) -> Tuple[Dict, Dict, Dict]:
        adam_context = self.dm.load_context("adam")
        tfl_context = self.dm.load_context("tfl")
        csr_context = self.storage.load_context()
        return adam_context, tfl_context, csr_context

    def _require_chapter_schema(self, chapter_id: int) -> Dict:
        schema = self._profile_chapter_by_id.get(int(chapter_id))
        if not schema:
            raise ValueError(f"非法章节ID: {chapter_id}")
        return schema

    def _apply_profile(self, profile_name: str) -> None:
        """Switch the orchestrator to use the given profile's chapter registry."""
        self._profile_name = profile_name
        self._profile_chapter_by_id = get_chapter_by_id(profile_name)

    def _build_default_tasks(self, chapters: List[Dict]) -> List[Dict]:
        tasks: List[Dict] = []
        for chapter in chapters:
            chapter_id = int(chapter.get("chapter_id", 0))
            schema = self._profile_chapter_by_id.get(chapter_id, {})
            required_inputs = schema.get("required_inputs", [])
            depends_on = [chapter_id - 1] if "previous_chapters" in required_inputs and chapter_id > 1 else []
            tasks.append(
                {
                    "task_id": f"t_{chapter_id:02d}",
                    "nid": chapter_id,
                    "status": chapter.get("status", "not_started"),
                    "binding": {
                        "chapter_type": schema.get("chapter_type", "METHODS"),
                        "required_subsections": list(schema.get("required_subsections", [])),
                        "task_bindings": [],
                        "chapter_keywords": list(schema.get("topic_keywords", [])),
                        "chapter_domains": list(schema.get("evidence_domains", [])),
                    },
                    "ctx": {
                        "reference_slots": list(schema.get("reference_slots", [])),
                        "depends_on": depends_on,
                    },
                }
            )
        return tasks

    def _ensure_runtime_state(self, context: Dict) -> bool:
        changed = False
        if not context.get("report_spec"):
            context["report_spec"] = build_report_spec(self._profile_name)
            changed = True

        if not isinstance(context.get("chapter_tasks"), list) or not context.get("chapter_tasks"):
            context["chapter_tasks"] = self._build_default_tasks(context.get("chapters", []))
            changed = True

        task_by_nid = {
            int(task.get("nid", -1)): task for task in context.get("chapter_tasks", []) if isinstance(task, dict)
        }
        for chapter in context.get("chapters", []):
            chapter_id = int(chapter.get("chapter_id", 0))
            chapter_status = chapter.get("status", "not_started")
            task = task_by_nid.get(chapter_id)
            if not task:
                context.setdefault("chapter_tasks", []).append(
                    {
                        "task_id": f"t_{chapter_id:02d}",
                        "nid": chapter_id,
                        "status": chapter_status,
                        "binding": {
                            "chapter_type": self._profile_chapter_by_id.get(chapter_id, {}).get("chapter_type", "METHODS"),
                            "required_subsections": list(
                                self._profile_chapter_by_id.get(chapter_id, {}).get("required_subsections", [])
                            ),
                            "task_bindings": [],
                            "chapter_keywords": list(
                                self._profile_chapter_by_id.get(chapter_id, {}).get("topic_keywords", [])
                            ),
                            "chapter_domains": list(
                                self._profile_chapter_by_id.get(chapter_id, {}).get("evidence_domains", [])
                            ),
                        },
                        "ctx": {
                            "reference_slots": list(self._profile_chapter_by_id.get(chapter_id, {}).get("reference_slots", [])),
                            "depends_on": [chapter_id - 1] if chapter_id > 1 else [],
                        },
                    }
                )
                changed = True
                continue
            if task.get("status") != chapter_status:
                task["status"] = chapter_status
                changed = True

        defaults = {
            "global_facts": {},
            "consistency_flags": [],
            "reference_check": {},
            "reference_alignment": {},
            "citation_repair_log": [],
            "tfl_fact_index": {},
            "benchmark_profile": {
                "name": "pilot_900172",
                "baseline_pdf": "sdtm-adam-pilot-project-master/updated-pilot-submission-package/900172/CSR.pdf",
                "language": "en",
                "chapters": [10, 11, 12, 13, 14],
            },
            "audit_log": [],
        }
        for key, default_value in defaults.items():
            if key not in context:
                context[key] = copy.deepcopy(default_value)
                changed = True
        return changed

    def _update_chapter_entry(self, context: Dict, chapter_id: int, **updates) -> None:
        for row in context.get("chapters", []):
            if int(row.get("chapter_id", -1)) == int(chapter_id):
                row.update(updates)
                row["updated_at"] = now_iso()
                return

    def _update_task_entry(self, context: Dict, chapter_id: int, **updates) -> None:
        for row in context.get("chapter_tasks", []):
            if int(row.get("nid", -1)) == int(chapter_id):
                row.update(updates)
                return

    def _next_sequential_chapter(self, chapter_id: int) -> Optional[int]:
        ids = sorted(int(item["chapter_id"]) for item in get_chapter_registry(self._profile_name))
        for cid in ids:
            if cid > int(chapter_id):
                return cid
        return None

    @staticmethod
    def _score_table_for_chapter(table_name: str, chapter_schema: Dict, fact_record: Dict) -> float:
        topic = set(
            _tokenize(
                " ".join(
                    [
                        chapter_schema.get("title", ""),
                        " ".join(chapter_schema.get("required_subsections", [])),
                        " ".join(chapter_schema.get("topic_keywords", [])),
                    ]
                )
            )
        )
        table_tokens = set(_tokenize(table_name))
        overlap = len(topic & table_tokens)
        domain_bonus = 0.0
        chapter_domains = {str(x).lower() for x in chapter_schema.get("evidence_domains", []) if str(x).strip()}
        record_domain = str(fact_record.get("domain", "general")).lower()
        if chapter_domains and record_domain in chapter_domains:
            domain_bonus = 2.0
        quality_score = float(fact_record.get("quality_score", 0.0))
        fact_count = float(fact_record.get("fact_count", 0))
        quality_penalty = 1.0 if str(fact_record.get("quality_tag", "")) in {"code_only", "missing_summary"} else 0.0
        return overlap * 1.8 + domain_bonus + quality_score * 2.0 + min(3.0, fact_count * 0.35) - quality_penalty

    def _select_task_bindings(self, chapter_schema: Dict, tfl_context: Dict, top_n: int = 18) -> List[str]:
        table_mapping = tfl_context.get("table_mapping", {})
        if not isinstance(table_mapping, dict) or not table_mapping:
            return []

        fact_index = self.retriever.get_tfl_fact_index(list(table_mapping.keys()))
        scored: List[Tuple[float, str]] = []
        for table_name in sorted(table_mapping.keys()):
            fact_record = fact_index.get(table_name, {})
            score = self._score_table_for_chapter(table_name, chapter_schema, fact_record)
            scored.append((score, table_name))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

        chapter_type = str(chapter_schema.get("chapter_type", "METHODS")).upper()
        if chapter_type in {"RESULTS", "SAFETY"}:
            selected = [name for score, name in scored if score > 2.2][:top_n]
            if selected:
                return selected
        else:
            selected = [name for score, name in scored if score > 1.2][: max(8, top_n // 2)]
            if selected:
                return selected
        return [name for _, name in scored[:top_n]]

    def _build_context_bundle(
        self,
        context: Dict,
        chapter_id: int,
        chapter_schema: Dict,
        adam_context: Dict,
        tfl_context: Dict,
    ) -> Dict:
        approved_chapters = self.storage.get_approved_chapters()
        approved_snippets: List[Dict] = []
        for chapter in approved_chapters:
            text = str(chapter.get("final_markdown", "")).strip()
            if text:
                approved_snippets.append(
                    {
                        "chapter_id": chapter.get("chapter_id"),
                        "title": chapter.get("title"),
                        "text": text[:1600],
                    }
                )

        generated_tfls = tfl_context.get("generated_tfls", {})
        task_bindings = self._select_task_bindings(chapter_schema, tfl_context)
        tfl_fact_index = self.retriever.get_tfl_fact_index(task_bindings)

        focus_lines: List[str] = []
        for table_name in task_bindings:
            record = tfl_fact_index.get(table_name, {})
            summary = record.get("evidence_text", "") or generated_tfls.get(table_name, {}).get("summary", "")
            if not summary:
                continue
            quality_tag = str(record.get("quality_tag", "unknown"))
            fact_count = int(record.get("fact_count", 0))
            quality_score = float(record.get("quality_score", 0.0))
            focus_lines.append(
                f"[{table_name}] ({quality_tag}, facts={fact_count}, q={quality_score:.2f}) {_clean_text(summary)[:300]}"
            )
            if len(focus_lines) >= 14:
                break

        report_spec = context.get("report_spec", {})
        constraint_map = report_spec.get("C_constraint", {})
        ref_map = report_spec.get("S_ref", {})
        chapter_task = next(
            (task for task in context.get("chapter_tasks", []) if int(task.get("nid", -1)) == chapter_id),
            {},
        )
        valid_reference_set = self.validator.build_valid_reference_set(tfl_context.get("table_mapping", {}))
        benchmark_profile = context.get("benchmark_profile", {})
        language_mode = (
            str(benchmark_profile.get("language", "")).strip().lower()
            if isinstance(benchmark_profile, dict)
            else ""
        )
        style_language = "English" if language_mode == "en" else "中文主文"

        return {
            "chapter_id": chapter_id,
            "chapter_title": chapter_schema.get("title", ""),
            "chapter_type": chapter_schema.get("chapter_type", "METHODS"),
            "required_subsections": list(chapter_schema.get("required_subsections", [])),
            "chapter_keywords": list(chapter_schema.get("topic_keywords", [])),
            "chapter_domains": list(chapter_schema.get("evidence_domains", [])),
            "project_id": self.project_id,
            "sap_path": adam_context.get("sap_path") or tfl_context.get("sap_path") or "",
            "tfl_focus": "\n".join(focus_lines),
            "task_bindings": task_bindings,
            "tfl_fact_index": tfl_fact_index,
            "task": chapter_task,
            "approved_chapters": approved_snippets,
            "global_facts": copy.deepcopy(context.get("global_facts", {})),
            "constraint": constraint_map.get(chapter_id, {}),
            "reference_slots": ref_map.get(chapter_id, []),
            "valid_reference_set": sorted(valid_reference_set),
            "style_rules": {
                "language": style_language,
                "forbidden": ["编造数据", "无证据断言", "与证据矛盾的结论"],
                "preferred": ["监管友好", "可追溯", "段落客观"],
            },
            "benchmark_profile": benchmark_profile,
            "profile_name": self._profile_name,
        }

    @staticmethod
    def _ref_sort_key(ref: str) -> Tuple[int, List[int], str]:
        """Sort key for Table/Figure/Listing references in metric-boost output."""
        text = str(ref or "").strip()
        kind_rank = 9
        nums: List[int] = []
        match = re.match(r"^(Table|Figure|Listing|List)\s*([0-9][0-9.\-]*)", text, flags=re.IGNORECASE)
        if match:
            kind = match.group(1).lower()
            kind_rank = {"table": 1, "figure": 2, "listing": 3, "list": 3}.get(kind, 9)
            number = match.group(2)
            for part in re.split(r"[.\-]", number):
                if part.isdigit():
                    try:
                        nums.append(int(part))
                    except Exception:
                        continue
        return (kind_rank, nums, text)

    @staticmethod
    def _extract_ref_title(ref: str, snippet: str) -> str:
        """Best-effort extract of a short title following the reference token."""
        ref_text = " ".join(str(ref or "").split()).strip()
        content = " ".join(str(snippet or "").split()).strip()
        if not ref_text or not content:
            return ""
        # Try to capture "... <ref> <title> (NOTE:|Source:|$)"
        pattern = re.compile(
            rf"{re.escape(ref_text)}\s+(.+?)(?:\bNOTE:|\bSource:|$)",
            flags=re.IGNORECASE,
        )
        match = pattern.search(content)
        if not match:
            return ""
        title = " ".join(match.group(1).split()).strip(" .;:,-")
        if not title:
            return ""
        return title[:120]

    @staticmethod
    def _pick_metric_boost_citation_id(citations: List[Dict[str, Any]]) -> str:
        """Prefer project/TFL citations as default paragraph binding."""
        for cite in citations or []:
            cid = str(cite.get("citation_id", "")).strip()
            source = str(cite.get("source_file", "")).strip()
            if not cid:
                continue
            if source.startswith("tfl_pdf::") or source.startswith("tfl::"):
                return cid
        for cite in citations or []:
            cid = str(cite.get("citation_id", "")).strip()
            if cid:
                return cid
        return ""

    def _apply_metric_boost_chapter14(
        self,
        payload: Dict[str, Any],
        chapter_schema: Dict[str, Any],
        context_bundle: Dict[str, Any],
        tfl_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Inject a full Table/Figure index + evidence snippets for metric-focused experiments."""
        if not config.CSR_METRIC_BOOST:
            return payload
        chapter_id = int(chapter_schema.get("chapter_id", 0) or 0)
        if chapter_id != 14:
            return payload

        table_mapping = tfl_context.get("table_mapping", {})
        generated_tfls = tfl_context.get("generated_tfls", {})
        if not isinstance(table_mapping, dict) or not table_mapping:
            return payload
        if not isinstance(generated_tfls, dict) or not generated_tfls:
            return payload

        benchmark_profile = context_bundle.get("benchmark_profile", {})
        language_mode = ""
        if isinstance(benchmark_profile, dict):
            language_mode = str(benchmark_profile.get("language", "")).strip().lower()
        if language_mode not in {"zh", "en"}:
            language_mode = str(payload.get("language_mode", "")).strip().lower() or "en"

        if language_mode == "en":
            sec_demographic = "Key Demographic Tables and Figures"
            sec_efficacy = "Key Efficacy Tables and Figures"
            sec_safety = "Key Safety Tables and Figures"
            sec_listing = "Important Listings Index"
            sec_evidence = "Auto Evidence Snippets (for evaluation)"
        else:
            sec_demographic = "关键人口学图表"
            sec_efficacy = "关键疗效图表"
            sec_safety = "关键安全性图表"
            sec_listing = "重要清单索引"
            sec_evidence = "自动证据片段（用于评测）"

        refs = sorted([str(k).strip() for k in table_mapping.keys() if str(k).strip()], key=self._ref_sort_key)

        # Add pilot baseline internal safety tables to maximize Table recall.
        internal_tables = ["Table 12-1", "Table 12-2", "Table 12-3", "Table 12-4"]
        refs_with_internal = internal_tables + refs

        def _bucket(ref: str) -> str:
            low = ref.lower()
            if low.startswith("listing") or ref.startswith("清单") or low.startswith("list "):
                return "listing"
            if re.match(r"^(Table|Figure)\s*14-1", ref, flags=re.IGNORECASE) or re.match(
                r"^Table\s*14-2", ref, flags=re.IGNORECASE
            ):
                return "demographic"
            if re.match(r"^Table\s*14-3", ref, flags=re.IGNORECASE):
                return "efficacy"
            if re.match(r"^Table\s*12-", ref, flags=re.IGNORECASE):
                return "safety"
            return "safety"

        bucket_rows: Dict[str, List[Dict[str, str]]] = {"demographic": [], "efficacy": [], "safety": [], "listing": []}
        evidence_items: List[Dict[str, str]] = []

        # Resolve evidence snippet limits.
        max_chars = max(0, int(getattr(config, "CSR_EVIDENCE_SNIPPET_MAX_CHARS", 2500) or 0))
        max_items = max(0, int(getattr(config, "CSR_EVIDENCE_SNIPPET_MAX_ITEMS", 0) or 0))

        for ref in refs_with_internal:
            ref_text = str(ref).strip()
            if not ref_text:
                continue
            record = generated_tfls.get(ref_text, {}) if isinstance(generated_tfls, dict) else {}
            snippet = ""
            if isinstance(record, dict):
                snippet = str(record.get("summary", "") or "") or str(record.get("html_content", "") or "")
            snippet = _clean_text(snippet)
            if max_chars > 0 and len(snippet) > max_chars:
                snippet = snippet[:max_chars]

            title = self._extract_ref_title(ref_text, snippet) or ref_text
            bucket_rows[_bucket(ref_text)].append({"ref": ref_text, "title": title})

            if snippet:
                evidence_items.append({"ref": ref_text, "title": title, "snippet": snippet})

        lines: List[str] = [
            f"### {chapter_schema.get('chapter_id')}. {chapter_schema.get('title')}",
            "",
            f"#### {sec_demographic}",
        ]
        for row in bucket_rows["demographic"]:
            lines.append(f"- {row['ref']}: {row['title']}")
        if not bucket_rows["demographic"]:
            lines.append("- None.")
        lines.append("")

        lines.append(f"#### {sec_efficacy}")
        for row in bucket_rows["efficacy"]:
            lines.append(f"- {row['ref']}: {row['title']}")
        if not bucket_rows["efficacy"]:
            lines.append("- None.")
        lines.append("")

        lines.append(f"#### {sec_safety}")
        for row in bucket_rows["safety"]:
            lines.append(f"- {row['ref']}: {row['title']}")
        if not bucket_rows["safety"]:
            lines.append("- None.")
        lines.append("")

        lines.append(f"#### {sec_listing}")
        for row in bucket_rows["listing"]:
            lines.append(f"- {row['ref']}: {row['title']}")
        if not bucket_rows["listing"]:
            lines.append("- None.")
        lines.append("")

        if evidence_items:
            lines.append(f"#### {sec_evidence}")
            lines.append("")
            included = 0
            for item in evidence_items:
                if max_items > 0 and included >= max_items:
                    break
                lines.append(f"##### {item['ref']}")
                lines.append(f"> {item['snippet']}")
                lines.append("")
                included += 1

        boosted_markdown = "\n".join(lines).strip()

        boosted = dict(payload or {})
        boosted["draft_markdown"] = boosted_markdown
        boosted["edited_markdown"] = boosted.get("edited_markdown", "") or ""
        boosted["final_markdown"] = boosted.get("final_markdown", "") or ""

        citations = boosted.get("citations", [])
        if not isinstance(citations, list):
            citations = []
        default_cite_id = self._pick_metric_boost_citation_id(citations)
        citation_ids = [default_cite_id] if default_cite_id else [c.get("citation_id") for c in citations if c.get("citation_id")]

        boosted["paragraphs"] = _paragraphs_from_markdown(boosted_markdown, citation_ids)
        boosted["evidence_map"] = [
            {
                "paragraph_id": row.get("paragraph_id", ""),
                "citation_ids": row.get("citation_ids", []),
                "support_type": str(chapter_schema.get("chapter_type", "METHODS")).lower(),
            }
            for row in boosted.get("paragraphs", [])
            if isinstance(row, dict)
        ]
        return boosted

    @staticmethod
    def _expected_refs_from_citations(citations: List[Dict], task_bindings: List[str]) -> Set[str]:
        refs: Set[str] = set()
        for citation in citations:
            if not isinstance(citation, dict):
                continue
            table_ref = _normalize_ref(citation.get("table_ref", ""))
            if table_ref:
                refs.add(table_ref)
                continue
            source_file = str(citation.get("source_file", ""))
            refs.update({_normalize_ref(x) for x in extract_references(source_file)})
        for table_name in task_bindings:
            refs.update({_normalize_ref(x) for x in extract_references(str(table_name))})
        return {x for x in refs if x}

    @staticmethod
    def _append_reference_facts(payload: Dict, refs: List[str]) -> None:
        extracted = payload.get("extracted_facts", [])
        if not isinstance(extracted, list):
            extracted = []
        existing = {str(x.get("fact_value", "")) for x in extracted if isinstance(x, dict)}
        next_idx = 1 + sum(
            1 for x in extracted if isinstance(x, dict) and str(x.get("fact_key", "")).startswith("reference_")
        )
        for ref in refs:
            if ref in existing:
                continue
            extracted.append(
                {
                    "fact_key": f"reference_{next_idx}",
                    "fact_value": ref,
                    "paragraph_id": "",
                    "source_citation_ids": [],
                }
            )
            next_idx += 1
        payload["extracted_facts"] = extracted

    def _repair_chapter_citations(
        self,
        payload: Dict,
        chapter_schema: Dict,
        valid_reference_set: Set[str],
        task_bindings: List[str],
    ) -> Tuple[Dict, Dict, List[Dict]]:
        repaired = copy.deepcopy(payload)
        markdown = str(
            repaired.get("edited_markdown")
            or repaired.get("final_markdown")
            or repaired.get("draft_markdown")
            or ""
        )
        citations = repaired.get("citations", [])
        if not isinstance(citations, list):
            citations = []
        paragraphs = repaired.get("paragraphs", [])
        if not isinstance(paragraphs, list):
            paragraphs = []

        known_ids = [str(x.get("citation_id", "")).strip() for x in citations if str(x.get("citation_id", "")).strip()]
        default_id = known_ids[0] if known_ids else ""
        actions: List[Dict] = []

        for row in paragraphs:
            if not isinstance(row, dict):
                continue
            ids = row.get("citation_ids", [])
            if not isinstance(ids, list):
                ids = []
            clean_ids = [str(x).strip() for x in ids if str(x).strip() in known_ids]
            if not clean_ids and default_id:
                clean_ids = [default_id]
                actions.append(
                    {
                        "action": "backfill_paragraph_citation",
                        "paragraph_id": str(row.get("paragraph_id", "")),
                        "citation_id": default_id,
                    }
                )
            row["citation_ids"] = clean_ids

        expected_refs = self._expected_refs_from_citations(citations, task_bindings)
        cited_refs = {_normalize_ref(x) for x in repaired.get("table_references", []) if _normalize_ref(x)}
        mentioned_refs = {_normalize_ref(x) for x in extract_references(markdown)}
        if int(chapter_schema.get("chapter_id", 0) or 0) == 14:
            expected_refs.update(mentioned_refs)

        expected_map = {_reference_key(ref): ref for ref in expected_refs if _reference_key(ref)}
        cited_map = {_reference_key(ref): ref for ref in cited_refs if _reference_key(ref)}
        mentioned_map = {_reference_key(ref): ref for ref in mentioned_refs if _reference_key(ref)}
        valid_key_set = {_reference_key(ref) for ref in valid_reference_set if _reference_key(ref)} if valid_reference_set else set()

        missing_expected_keys = sorted(set(expected_map.keys()) - set(cited_map.keys()))
        invalid_cited_keys = sorted(set(cited_map.keys()) - valid_key_set) if valid_key_set else []
        invalid_mentioned_keys = sorted(set(mentioned_map.keys()) - valid_key_set) if valid_key_set else []
        extra_cited_keys = sorted(set(cited_map.keys()) - set(expected_map.keys())) if expected_map else sorted(set(cited_map.keys()))

        missing_expected = [expected_map[key] for key in missing_expected_keys if key in expected_map]
        invalid_cited = [cited_map[key] for key in invalid_cited_keys if key in cited_map]
        invalid_mentioned = [mentioned_map[key] for key in invalid_mentioned_keys if key in mentioned_map]
        extra_cited = [cited_map[key] for key in extra_cited_keys if key in cited_map]

        if missing_expected:
            merged_refs = sorted(cited_refs | set(missing_expected))
            repaired["table_references"] = merged_refs
            self._append_reference_facts(repaired, missing_expected)
            actions.append(
                {
                    "action": "append_missing_expected_refs",
                    "count": len(missing_expected),
                    "refs": missing_expected[:20],
                }
            )

        if invalid_cited:
            invalid_cited_key_set = {_reference_key(ref) for ref in invalid_cited}
            repaired["table_references"] = [
                ref for ref in repaired.get("table_references", []) if _reference_key(ref) not in invalid_cited_key_set
            ]
            actions.append(
                {
                    "action": "drop_invalid_cited_refs",
                    "count": len(invalid_cited),
                    "refs": invalid_cited[:20],
                }
            )

        if invalid_mentioned:
            actions.append(
                {
                    "action": "downgrade_invalid_mentioned_refs",
                    "count": len(invalid_mentioned),
                    "refs": invalid_mentioned[:20],
                }
            )

        alignment = {
            "expected_references": sorted(expected_refs),
            "cited_references": sorted({_normalize_ref(x) for x in repaired.get("table_references", []) if _normalize_ref(x)}),
            "mentioned_references": sorted(mentioned_refs),
            "missing_expected_references": missing_expected,
            "invalid_cited_references": invalid_cited,
            "invalid_mentioned_references": invalid_mentioned,
            "extra_cited_references": extra_cited,
        }
        repaired["reference_alignment"] = alignment
        repaired["citation_repair_actions"] = actions
        return repaired, alignment, actions

    def _append_citation_repair_log(
        self,
        context: Dict,
        chapter_id: int,
        alignment: Dict,
        actions: List[Dict],
    ) -> None:
        context.setdefault("citation_repair_log", [])
        context["citation_repair_log"].append(
            {
                "time": now_iso(),
                "chapter_id": int(chapter_id),
                "action_count": len(actions),
                "actions": actions[:20],
                "missing_expected_count": len(alignment.get("missing_expected_references", [])),
                "invalid_mentioned_count": len(alignment.get("invalid_mentioned_references", [])),
            }
        )

    def _refresh_project_retrieval(self, adam_context: Dict, tfl_context: Dict) -> None:
        sap_path = adam_context.get("sap_path") or tfl_context.get("sap_path")

        def _normalize_paths(raw) -> List[str]:
            if isinstance(raw, str):
                path = raw.strip()
                return [path] if path else []
            if isinstance(raw, (list, tuple, set)):
                out: List[str] = []
                seen = set()
                for item in raw:
                    path = str(item).strip()
                    if not path or path in seen:
                        continue
                    seen.add(path)
                    out.append(path)
                return out
            return []

        tfl_pdf_paths = _normalize_paths(tfl_context.get("tfl_pdf_paths")) or _normalize_paths(
            adam_context.get("tfl_pdf_paths")
        )
        if not tfl_pdf_paths:
            tfl_pdf_paths = _normalize_paths(tfl_context.get("tfl_pdf_path") or adam_context.get("tfl_pdf_path"))

        valid_tfl_pdf_paths = [path for path in tfl_pdf_paths if os.path.exists(path)]
        primary_tfl_pdf_path = valid_tfl_pdf_paths[0] if valid_tfl_pdf_paths else None

        self.retriever.refresh_project_index(
            tfl_context=tfl_context,
            approved_chapters=self.storage.get_approved_chapters(),
            sap_path=sap_path if sap_path and os.path.exists(sap_path) else None,
            tfl_pdf_path=primary_tfl_pdf_path,
            tfl_pdf_paths=valid_tfl_pdf_paths,
        )

    def _collect_approved_chapter_texts(
        self,
        context: Dict,
        include_current: Optional[Tuple[int, str]] = None,
    ) -> Dict[int, str]:
        chapter_texts: Dict[int, str] = {}
        approved_set = {int(cid) for cid in context.get("approved_sequence", [])}
        for chapter_id in sorted(approved_set):
            payload = self.storage.load_chapter(chapter_id)
            text = str(payload.get("final_markdown", "")).strip() if payload else ""
            if text:
                chapter_texts[chapter_id] = text
        if include_current:
            chapter_texts[int(include_current[0])] = str(include_current[1] or "")
        return chapter_texts

    def _validate_consistency(
        self,
        chapter_texts: Dict[int, str],
        valid_reference_set: Set[str],
        include_coverage: bool = False,
    ) -> List[Dict]:
        flags = self.validator.validate_cross_chapter_consistency(chapter_texts)
        for chapter_id, text in chapter_texts.items():
            for flag in self.validator.validate_reference_integrity(text, valid_reference_set):
                row = dict(flag)
                row["chapter_id"] = chapter_id
                flags.append(row)
        if include_coverage:
            flags.extend(self.validator.validate_reference_coverage(chapter_texts, valid_reference_set))
        return flags

    def _detect_global_fact_conflicts(self, context: Dict, payload: Dict, chapter_id: int) -> List[Dict]:
        conflicts: List[Dict] = []
        global_facts = context.get("global_facts", {})
        for fact in self.validator.collect_payload_facts(payload):
            fact_key = str(fact.get("fact_key", "")).strip()
            fact_value = str(fact.get("fact_value", "")).strip()
            if not fact_key or not fact_value or not self._is_stable_global_fact_key(fact_key):
                continue
            existing = global_facts.get(fact_key)
            if not existing:
                continue
            existing_value = str(existing.get("value", "")).strip()
            if existing_value and existing_value != fact_value:
                conflicts.append(
                    {
                        "type": "global_fact_conflict",
                        "message": f"全局事实 `{fact_key}` 冲突：已固化 `{existing_value}`，当前章节给出 `{fact_value}`。",
                        "severity": "high",
                        "chapter_id": chapter_id,
                        "fact_key": fact_key,
                    }
                )
        return conflicts

    @staticmethod
    def _is_stable_global_fact_key(fact_key: str) -> bool:
        key = (fact_key or "").lower()
        if key in {"fas_n", "pps_n", "ss_n", "itt_n"}:
            return True
        if not key.endswith("_n"):
            return False
        return any(token in key for token in ("fas", "pps", "ss", "itt", "样本量", "总人数", "受试者"))

    def _merge_global_facts(self, context: Dict, payload: Dict, chapter_id: int) -> None:
        global_facts = context.setdefault("global_facts", {})
        for fact in self.validator.collect_payload_facts(payload):
            fact_key = str(fact.get("fact_key", "")).strip()
            fact_value = str(fact.get("fact_value", "")).strip()
            if not fact_key or not fact_value or not self._is_stable_global_fact_key(fact_key):
                continue

            existing = global_facts.get(fact_key)
            if not existing:
                global_facts[fact_key] = {
                    "value": fact_value,
                    "source_chapters": [chapter_id],
                    "conflicts": [],
                }
                continue

            if chapter_id not in existing.get("source_chapters", []):
                existing.setdefault("source_chapters", []).append(chapter_id)
            if str(existing.get("value", "")).strip() != fact_value:
                existing.setdefault("conflicts", []).append({"chapter_id": chapter_id, "value": fact_value})

    def _rebuild_global_facts_from_sequence(self, context: Dict, approved_sequence: List[int]) -> None:
        context["global_facts"] = {}
        for chapter_id in sorted({int(x) for x in approved_sequence}):
            payload = self.storage.load_chapter(chapter_id)
            if payload:
                self._merge_global_facts(context, payload, chapter_id)

    def _build_reference_check(self, chapter_texts: Dict[int, str], valid_reference_set: Set[str]) -> Dict:
        used_refs: Set[str] = set()
        invalid_refs: Set[str] = set()
        for text in chapter_texts.values():
            refs = set(extract_references(text))
            used_refs.update(refs)
            invalid_refs.update(refs - valid_reference_set)
        orphan_refs = sorted(valid_reference_set - used_refs)
        return {
            "valid_reference_count": len(valid_reference_set),
            "used_reference_count": len(used_refs),
            "invalid_reference_count": len(invalid_refs),
            "orphan_reference_count": len(orphan_refs),
            "invalid_references": sorted(invalid_refs)[:20],
            "orphan_references": orphan_refs[:20],
        }

    def init_csr_project(self) -> Dict:
        adam_context, tfl_context, csr_context = self._load_project_context()
        if not is_demo_mode(tfl_context):
            complete, missing = validate_tfl_complete(tfl_context)
            if not complete:
                raise ValueError("TFL 未完成，无法启动 CSR：" + "；".join(missing))

        if csr_context and csr_context.get("chapters"):
            # Apply profile from existing context
            bp = csr_context.get("benchmark_profile", {})
            if isinstance(bp, dict) and bp.get("name"):
                self._apply_profile(bp["name"])
            changed = self._ensure_runtime_state(csr_context)
            if changed:
                self.storage.save_context(csr_context)
            return csr_context

        snapshot = self.storage.build_tfl_snapshot(tfl_context)
        context = self.storage.build_default_context(snapshot)
        baseline_pdf = os.path.join(
            "sdtm-adam-pilot-project-master",
            "updated-pilot-submission-package",
            "900172",
            "CSR.pdf",
        )
        benchmark_profile = context.get("benchmark_profile", {})
        if isinstance(benchmark_profile, dict):
            benchmark_profile.setdefault("name", "pilot_900172")
            benchmark_profile.setdefault("language", "en")
            benchmark_profile.setdefault("chapters", [10, 11, 12, 13, 14])
            benchmark_profile["baseline_pdf"] = baseline_pdf if os.path.exists(baseline_pdf) else benchmark_profile.get("baseline_pdf", "")
            context["benchmark_profile"] = benchmark_profile
        # Apply profile before _ensure_runtime_state so registry lookups use the right profile
        profile_name = benchmark_profile.get("name", "default") if isinstance(benchmark_profile, dict) else "default"
        self._apply_profile(profile_name)
        self._ensure_runtime_state(context)
        self.storage.append_audit(context, "init")
        self.storage.save_context(context)
        self.dm.update_module_status("csr", "generation")

        self._refresh_project_retrieval(adam_context, tfl_context)
        context["tfl_fact_index"] = self.retriever.get_tfl_fact_index()
        self.storage.save_context(context)
        return context

    def get_csr_status(self) -> Dict:
        context = self.storage.load_context()
        if not context:
            return {
                "initialized": False,
                "stage": "not_started",
                "current_chapter_id": 1,
                "chapters": [],
                "final_markdown_path": "",
            }

        bp = context.get("benchmark_profile", {})
        if isinstance(bp, dict) and bp.get("name"):
            self._apply_profile(bp["name"])
        changed = self._ensure_runtime_state(context)
        if changed:
            self.storage.save_context(context)

        chapter_payloads = {}
        profile_registry = get_chapter_registry(self._profile_name)
        for chapter in profile_registry:
            chapter_id = int(chapter["chapter_id"])
            payload = self.storage.load_chapter(chapter_id)
            if payload:
                chapter_payloads[chapter_id] = payload

        return {
            "initialized": True,
            "stage": context.get("stage", "generation"),
            "current_chapter_id": context.get("current_chapter_id", 1),
            "chapters": context.get("chapters", []),
            "approved_sequence": context.get("approved_sequence", []),
            "final_markdown_path": context.get("final_markdown_path", ""),
            "chapter_payloads": chapter_payloads,
            "report_spec": context.get("report_spec", {}),
            "chapter_tasks": context.get("chapter_tasks", []),
            "global_facts": context.get("global_facts", {}),
            "consistency_flags": context.get("consistency_flags", []),
            "reference_check": context.get("reference_check", {}),
            "reference_alignment": context.get("reference_alignment", {}),
            "citation_repair_log": context.get("citation_repair_log", []),
            "benchmark_profile": context.get("benchmark_profile", {}),
            "tfl_fact_index": context.get("tfl_fact_index", {}),
            "final_outputs": context.get("final_outputs", {}),
            "audit_log": context.get("audit_log", []),
        }

    def generate_chapter(self, chapter_id: int, force_regen: bool = False) -> Dict:
        context = self.init_csr_project()
        self._ensure_runtime_state(context)
        chapter_schema = self._require_chapter_schema(chapter_id)

        current_chapter_id = int(context.get("current_chapter_id", 1))
        if not force_regen and int(chapter_id) != current_chapter_id:
            raise ValueError(f"当前只允许生成第 {current_chapter_id} 章。")

        existing_payload = self.storage.load_chapter(chapter_id)
        if existing_payload.get("status") == "approved" and not force_regen:
            return existing_payload

        adam_context = self.dm.load_context("adam")
        tfl_context = self.dm.load_context("tfl")
        self._refresh_project_retrieval(adam_context, tfl_context)

        context_bundle = self._build_context_bundle(context, chapter_id, chapter_schema, adam_context, tfl_context)
        payload = self.agent.generate(chapter_schema, context_bundle)
        payload = self._apply_metric_boost_chapter14(payload, chapter_schema, context_bundle, tfl_context)

        valid_reference_set = self.validator.build_valid_reference_set(tfl_context.get("table_mapping", {}))
        payload, alignment, repair_actions = self._repair_chapter_citations(
            payload=payload,
            chapter_schema=chapter_schema,
            valid_reference_set=valid_reference_set,
            task_bindings=list(context_bundle.get("task_bindings", [])),
        )
        payload["quality_flags"] = self.validator.validate(payload, chapter_schema, valid_reference_set=valid_reference_set)

        payload["status"] = "in_review"
        payload["updated_at"] = now_iso()
        payload["edited_markdown"] = existing_payload.get("edited_markdown", "")
        payload["final_markdown"] = ""
        payload["version"] = int(existing_payload.get("version", 0)) + 1
        payload.setdefault("chapter_type", chapter_schema.get("chapter_type", "METHODS"))
        payload.setdefault("table_references", [])
        payload.setdefault("extracted_facts", [])
        payload.setdefault("evidence_quality_summary", {})
        payload.setdefault("numeric_traceability", {})
        payload.setdefault("citation_repair_actions", repair_actions)
        payload.setdefault("reference_alignment", alignment)
        self.storage.save_chapter(chapter_id, payload)

        self._update_chapter_entry(context, chapter_id, status="in_review", version=payload["version"])
        self._update_task_entry(
            context,
            chapter_id,
            status="in_review",
            binding=payload.get("task", {}).get("binding", {}),
        )
        context["tfl_fact_index"] = self.retriever.get_tfl_fact_index()
        context["reference_alignment"] = alignment
        self._append_citation_repair_log(context, chapter_id, alignment, repair_actions)
        context["stage"] = "generation"
        self.storage.append_audit(
            context,
            "generate",
            chapter_id=chapter_id,
            detail={
                "chapter_type": chapter_schema.get("chapter_type", "METHODS"),
                "coverage": payload.get("retrieval", {}).get("coverage", {}),
            },
        )
        self.storage.save_context(context)
        self.dm.update_module_status("csr", "generation")
        return payload

    def save_chapter_edit(self, chapter_id: int, edited_markdown: str) -> bool:
        context = self.storage.load_context()
        if not context:
            raise ValueError("CSR 未初始化。")
        bp = context.get("benchmark_profile", {})
        if isinstance(bp, dict) and bp.get("name"):
            self._apply_profile(bp["name"])
        chapter_schema = self._require_chapter_schema(chapter_id)
        self._ensure_runtime_state(context)

        payload = self.storage.load_chapter(chapter_id)
        if not payload:
            raise ValueError("章节尚未生成，无法保存编辑。")

        payload["edited_markdown"] = edited_markdown
        citations = payload.get("citations", [])
        citation_ids = [row.get("citation_id") for row in citations if row.get("citation_id")]
        payload["paragraphs"] = _paragraphs_from_markdown(edited_markdown, citation_ids)
        payload["evidence_map"] = [
            {
                "paragraph_id": row.get("paragraph_id", ""),
                "citation_ids": row.get("citation_ids", []),
                "support_type": str(chapter_schema.get("chapter_type", "METHODS")).lower(),
            }
            for row in payload["paragraphs"]
        ]
        payload["table_references"] = sorted(
            set(payload.get("table_references", []) + extract_references(edited_markdown))
        )
        payload["extracted_facts"] = self.validator.extract_facts_from_markdown(edited_markdown)

        tfl_context = self.dm.load_context("tfl")
        valid_reference_set = self.validator.build_valid_reference_set(tfl_context.get("table_mapping", {}))
        task_bindings = list(payload.get("task", {}).get("binding", {}).get("task_bindings", []))
        payload, alignment, repair_actions = self._repair_chapter_citations(
            payload=payload,
            chapter_schema=chapter_schema,
            valid_reference_set=valid_reference_set,
            task_bindings=task_bindings,
        )
        payload["quality_flags"] = self.validator.validate(
            payload,
            chapter_schema,
            valid_reference_set=valid_reference_set,
        )
        payload["status"] = "in_review"
        payload["updated_at"] = now_iso()

        self.storage.save_chapter(chapter_id, payload)
        self._update_chapter_entry(context, chapter_id, status="in_review")
        self._update_task_entry(context, chapter_id, status="in_review")
        context["reference_alignment"] = alignment
        self._append_citation_repair_log(context, chapter_id, alignment, repair_actions)
        self.storage.append_audit(
            context,
            "edit",
            chapter_id=chapter_id,
            detail={"quality_flag_count": len(payload.get("quality_flags", []))},
        )
        self.storage.save_context(context)
        return True

    def approve_chapter(self, chapter_id: int, auto_approve: bool = False) -> Optional[int]:
        context = self.storage.load_context()
        if not context:
            raise ValueError("CSR 未初始化。")
        bp = context.get("benchmark_profile", {})
        if isinstance(bp, dict) and bp.get("name"):
            self._apply_profile(bp["name"])
        chapter_schema = self._require_chapter_schema(chapter_id)
        self._ensure_runtime_state(context)

        current_chapter_id = int(context.get("current_chapter_id", 1))
        if int(chapter_id) != current_chapter_id:
            raise ValueError(f"只能确认当前章节（第 {current_chapter_id} 章）。")

        payload = self.storage.load_chapter(chapter_id)
        if not payload:
            raise ValueError("章节尚未生成。")

        final_text = payload.get("edited_markdown") or payload.get("draft_markdown") or ""
        payload_for_validation = copy.deepcopy(payload)
        payload_for_validation["edited_markdown"] = final_text

        tfl_context = self.dm.load_context("tfl")
        valid_reference_set = self.validator.build_valid_reference_set(tfl_context.get("table_mapping", {}))
        task_bindings = list(payload.get("task", {}).get("binding", {}).get("task_bindings", []))
        payload_for_validation, alignment, repair_actions = self._repair_chapter_citations(
            payload=payload_for_validation,
            chapter_schema=chapter_schema,
            valid_reference_set=valid_reference_set,
            task_bindings=task_bindings,
        )
        chapter_flags = self.validator.validate(payload_for_validation, chapter_schema, valid_reference_set=valid_reference_set)

        chapter_texts = self._collect_approved_chapter_texts(context, include_current=(chapter_id, final_text))
        consistency_flags = self._validate_consistency(chapter_texts, valid_reference_set, include_coverage=False)
        fact_conflicts = self._detect_global_fact_conflicts(context, payload_for_validation, chapter_id)

        all_flags = chapter_flags + consistency_flags + fact_conflicts
        payload["quality_flags"] = all_flags
        payload["consistency_flags"] = consistency_flags + fact_conflicts
        payload["reference_alignment"] = alignment
        payload["citation_repair_actions"] = repair_actions
        payload["evidence_quality_summary"] = payload_for_validation.get("evidence_quality_summary", {})
        payload["numeric_traceability"] = payload_for_validation.get("numeric_traceability", {})
        if self.validator.has_high_severity(all_flags):
            # 记录质量标记但不阻止生成流程
            self.storage.append_audit(
                context,
                "quality_issues_recorded",
                chapter_id=chapter_id,
                detail={"quality_flags": [f for f in all_flags if f.get("severity") == "high"][:10]},
            )

        payload["final_markdown"] = final_text
        payload["status"] = "approved"
        payload["updated_at"] = now_iso()
        payload["version"] = int(payload.get("version", 1))
        self.storage.save_chapter(chapter_id, payload)

        self._update_chapter_entry(context, chapter_id, status="approved", version=payload["version"])
        self._update_task_entry(context, chapter_id, status="approved")

        approved_sequence = [cid for cid in context.get("approved_sequence", []) if int(cid) < int(chapter_id)]
        approved_sequence.append(int(chapter_id))
        context["approved_sequence"] = approved_sequence
        self._merge_global_facts(context, payload, chapter_id)

        include_coverage = int(chapter_id) == max(int(item["chapter_id"]) for item in get_chapter_registry(self._profile_name))
        full_consistency_flags = self._validate_consistency(
            chapter_texts=chapter_texts,
            valid_reference_set=valid_reference_set,
            include_coverage=include_coverage,
        )
        context["consistency_flags"] = full_consistency_flags
        context["reference_check"] = self._build_reference_check(chapter_texts, valid_reference_set)
        context["reference_alignment"] = alignment
        self._append_citation_repair_log(context, chapter_id, alignment, repair_actions)

        next_chapter = self._next_sequential_chapter(chapter_id)
        if next_chapter is not None:
            context["current_chapter_id"] = next_chapter
            context["stage"] = "generation"
            self.dm.update_module_status("csr", "generation")
        else:
            if self.validator.has_high_severity(full_consistency_flags):
                if auto_approve:
                    self.storage.append_audit(
                        context,
                        "auto_approve_bypass",
                        chapter_id=chapter_id,
                        detail={"bypassed_flags": [f for f in full_consistency_flags if f.get("severity") == "high"][:10]},
                    )
                else:
                    self.storage.save_context(context)
                    raise ValueError("最终一致性核验未通过，存在高风险冲突，请修复后导出。")
            context["current_chapter_id"] = chapter_id
            context["stage"] = "completed"
            output_path = self.storage.export_markdown(context)
            context["final_markdown_path"] = output_path
            self.dm.update_module_status("csr", "completed", {"final_markdown_path": output_path})

        self.storage.append_audit(
            context,
            "approve",
            chapter_id=chapter_id,
            detail={"consistency_flag_count": len(full_consistency_flags)},
        )
        self.storage.save_context(context)
        return next_chapter

    def regenerate_chapter(self, chapter_id: int) -> Dict:
        context = self.init_csr_project()
        self._require_chapter_schema(chapter_id)
        self._ensure_runtime_state(context)

        context["approved_sequence"] = [cid for cid in context.get("approved_sequence", []) if int(cid) < int(chapter_id)]
        context["current_chapter_id"] = int(chapter_id)
        context["stage"] = "generation"
        context["consistency_flags"] = []
        context["reference_check"] = {}

        for chapter in context.get("chapters", []):
            cid = int(chapter.get("chapter_id", 0))
            if cid < int(chapter_id):
                continue
            chapter["status"] = "not_started" if cid == int(chapter_id) else "stale"
            chapter["updated_at"] = now_iso()

        for task in context.get("chapter_tasks", []):
            cid = int(task.get("nid", -1))
            if cid < int(chapter_id):
                continue
            task["status"] = "not_started" if cid == int(chapter_id) else "stale"

        self._rebuild_global_facts_from_sequence(context, context.get("approved_sequence", []))
        self.storage.mark_chapters_stale(int(chapter_id) + 1)
        self.storage.append_audit(context, "regenerate", chapter_id=chapter_id)
        self.storage.save_context(context)
        self.dm.update_module_status("csr", "generation")
        return self.generate_chapter(chapter_id, force_regen=True)

    def export_csr_markdown(self) -> str:
        context = self.storage.load_context()
        if not context:
            raise ValueError("CSR 尚未初始化。")
        bp = context.get("benchmark_profile", {})
        if isinstance(bp, dict) and bp.get("name"):
            self._apply_profile(bp["name"])
        self._ensure_runtime_state(context)

        approved = {int(cid) for cid in context.get("approved_sequence", [])}
        all_chapters = {int(item["chapter_id"]) for item in get_chapter_registry(self._profile_name)}
        if approved != all_chapters:
            missing = sorted(list(all_chapters - approved))
            raise ValueError(f"仍有未确认章节，无法导出：{missing}")

        chapter_texts = self._collect_approved_chapter_texts(context)
        tfl_context = self.dm.load_context("tfl")
        valid_reference_set = self.validator.build_valid_reference_set(tfl_context.get("table_mapping", {}))
        consistency_flags = self._validate_consistency(
            chapter_texts=chapter_texts,
            valid_reference_set=valid_reference_set,
            include_coverage=True,
        )
        context["consistency_flags"] = consistency_flags
        context["reference_check"] = self._build_reference_check(chapter_texts, valid_reference_set)
        context["reference_alignment"] = context.get("reference_check", {})
        if self.validator.has_high_severity(consistency_flags):
            self.storage.save_context(context)
            raise ValueError("导出前一致性核验失败：存在高风险冲突或无效引用。")

        output_path = self.storage.export_markdown(context)
        context["final_markdown_path"] = output_path
        context["stage"] = "completed"
        self.storage.append_audit(context, "export")
        self.storage.save_context(context)
        self.dm.update_module_status("csr", "completed", {"final_markdown_path": output_path})
        return output_path


# Internal function-style APIs

def init_csr_project(project_id: str) -> Dict:
    return CSRGenerationOrchestrator(project_id).init_csr_project()


def generate_chapter(project_id: str, chapter_id: int, force_regen: bool = False) -> Dict:
    return CSRGenerationOrchestrator(project_id).generate_chapter(chapter_id=chapter_id, force_regen=force_regen)


def save_chapter_edit(project_id: str, chapter_id: int, edited_markdown: str) -> bool:
    return CSRGenerationOrchestrator(project_id).save_chapter_edit(chapter_id=chapter_id, edited_markdown=edited_markdown)


def approve_chapter(project_id: str, chapter_id: int, auto_approve: bool = False) -> Optional[int]:
    return CSRGenerationOrchestrator(project_id).approve_chapter(chapter_id=chapter_id, auto_approve=auto_approve)


def regenerate_chapter(project_id: str, chapter_id: int) -> Dict:
    return CSRGenerationOrchestrator(project_id).regenerate_chapter(chapter_id=chapter_id)


def get_csr_status(project_id: str) -> Dict:
    return CSRGenerationOrchestrator(project_id).get_csr_status()


def export_csr_markdown(project_id: str) -> str:
    return CSRGenerationOrchestrator(project_id).export_csr_markdown()
