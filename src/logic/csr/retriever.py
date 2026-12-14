"""Knowledge retrieval for CSR generation from project and guideline corpora."""

from __future__ import annotations

import json
import os
import re
import zipfile
from typing import Dict, List, Optional, Set, Tuple

try:
    import fitz  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    fitz = None
import numpy as np
try:
    from lxml import etree
except Exception:  # pragma: no cover - fallback when lxml is unavailable
    import xml.etree.ElementTree as etree

try:
    import faiss
except Exception:  # pragma: no cover - optional runtime dependency
    faiss = None

from config import EMBEDDING_MODEL_NAME
from src.logic.csr.facts import (
    build_tfl_fact_index,
    build_tfl_fact_record,
    clean_text,
    extract_numeric_facts,
    extract_table_reference,
)
from src.utils.demo_mode import is_demo_mode


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", (text or "").lower())


def _safe_excerpt(text: str, max_len: int = 320) -> str:
    return clean_text(text)[:max_len]


def build_tfl_evidence_text(table_name: str, summary: str, html_content: str, max_len: int = 520) -> str:
    """Compatibility wrapper for tests and legacy callers."""
    record = build_tfl_fact_record(
        table_name=table_name,
        result={"summary": summary, "html_content": html_content},
        max_evidence_len=max_len,
    )
    return record.get("evidence_text", "")


def _extract_tfl_table_name(source_file: str) -> str:
    source_text = str(source_file or "")
    if source_text.startswith("tfl::"):
        return source_text.split("tfl::", 1)[1]
    return ""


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


def _normalize_domain(raw: str) -> str:
    value = str(raw or "").strip().lower()
    if value in {"efficacy", "safety", "patients", "methods", "general"}:
        return value
    return "general"


CHAPTER_QUERY_HINTS: Dict[int, str] = {
    10: "10 STUDY SUBJECTS subject disposition baseline demographic protocol deviation prior medication",
    11: "11 EFFICACY EVALUATION primary endpoint secondary endpoint defocus curve visual acuity p value ci",
    12: "12 SAFETY EVALUATION adverse event SAE device deficiency slit lamp IOP secondary surgery",
    13: "13 DISCUSSION OF STUDY RESULTS AND CONCLUSIONS benefit risk interpretation limitation conclusion",
    14: "14 SUMMARY TABLES AND FIGURES tables figures listings referred to but not included index",
}

# Profile-driven query hints: {profile_name: {chapter_id: hint_text}}
PROFILE_QUERY_HINTS: Dict[str, Dict[int, str]] = {
    "default": CHAPTER_QUERY_HINTS,
    "pilot_900172": {
        10: "10 STUDY PATIENTS subject disposition enrollment completion demographics baseline characteristics MMSE prior concomitant medications protocol deviations",
        11: "11 EFFICACY EVALUATION ADAS-Cog 11 primary endpoint CIBIC+ secondary endpoint NPI-X cognitive function ANCOVA LOCF p-value confidence interval efficacy analysis set",
        12: "12 SAFETY EVALUATION adverse events serious adverse events deaths laboratory evaluations vital signs ECG safety analysis set",
        13: "13 DISCUSSION AND CONCLUSIONS efficacy interpretation safety interpretation benefit-risk assessment study limitations overall conclusions",
        14: "14 SUMMARY TABLES AND FIGURES tables figures listings referred to but not included index",
    },
}


def _chapter_query_hint(chapter_id: int, profile_name: str = "default") -> str:
    hints = PROFILE_QUERY_HINTS.get(profile_name)
    if hints is None:
        hints = PROFILE_QUERY_HINTS.get("default", {})
    return hints.get(int(chapter_id or 0), "")


class CSRKnowledgeRetriever:
    def __init__(self, project_id: str, top_k: int = 6):
        self.project_id = project_id
        self.top_k = max(2, int(top_k))

        self.spec_dir = os.path.join("data", "knowledge_base", "csr_specs")
        self.global_index_dir = os.path.join(self.spec_dir, ".csr_index")
        os.makedirs(self.global_index_dir, exist_ok=True)

        self.project_index_dir = os.path.join("data", "projects", project_id, "csr", "index")
        os.makedirs(self.project_index_dir, exist_ok=True)

        self.spec_index_path = os.path.join(self.global_index_dir, "spec.faiss")
        self.spec_meta_path = os.path.join(self.global_index_dir, "spec_chunks.json")
        self.project_index_path = os.path.join(self.project_index_dir, "project.faiss")
        self.project_meta_path = os.path.join(self.project_index_dir, "project_chunks.json")
        self.project_facts_path = os.path.join(self.project_index_dir, "tfl_facts.json")

        self.embedding_model_name = EMBEDDING_MODEL_NAME
        self.client = None
        self._init_client()

        self.spec_chunks: List[Dict] = []
        self.project_chunks: List[Dict] = []
        self.tfl_fact_index: Dict[str, Dict] = {}
        self.spec_index = None
        self.project_index = None

        self._load_or_build_spec_index()
        self._load_project_index()

    def _init_client(self) -> None:
        if is_demo_mode():
            self.client = None
            return
        try:
            from src.utils.llm_handler import get_qwen_client

            self.client = get_qwen_client()
        except Exception:
            self.client = None

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts or self.client is None:
            return []
        vectors: List[List[float]] = []
        batch_size = 10
        for i in range(0, len(texts), batch_size):
            batch = [clean_text(t).replace("\n", " ") for t in texts[i : i + batch_size]]
            try:
                response = self.client.embeddings.create(input=batch, model=self.embedding_model_name)
                vectors.extend([row.embedding for row in response.data])
            except Exception:
                return []
        return vectors

    def _save_chunks(self, path: str, chunks: List[Dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

    def _load_chunks(self, path: str) -> List[Dict]:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        return loaded if isinstance(loaded, list) else []

    def _build_faiss(self, chunks: List[Dict], index_path: str):
        if faiss is None or not chunks:
            return None
        vectors = self._embed_texts([row.get("text", "") for row in chunks])
        if not vectors:
            return None
        matrix = np.array(vectors, dtype="float32")
        index = faiss.IndexFlatL2(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, index_path)
        return index

    def _parse_pdf_chunks(self, file_path: str, source_group: str, source_file: str) -> List[Dict]:
        chunks: List[Dict] = []
        if fitz is None:
            return chunks
        try:
            doc = fitz.open(file_path)
        except Exception:
            return chunks

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_text = clean_text(page.get_text("text") or "")
            page_ref = extract_table_reference(page_text)
            blocks = page.get_text("blocks") or []
            block_id = 0
            for block in blocks:
                raw_text = block[4] if len(block) >= 5 else ""
                text = clean_text(raw_text)
                if len(text) < 70:
                    continue
                facts = extract_numeric_facts(text, max_facts=8)
                fact_count = len(facts)
                quality_tag = ""
                domain = "general"
                quality_score = 0.5
                if source_file.startswith("tfl_pdf::"):
                    quality_tag = "pdf_result" if fact_count > 0 else "pdf_context"
                    domain = "general"
                    quality_score = 0.76 if fact_count > 0 else 0.48
                chunks.append(
                    {
                        "chunk_id": f"{source_group}:{os.path.basename(source_file)}:p{page_idx+1}:b{block_id}",
                        "source_group": source_group,
                        "source_file": source_file,
                        "table_ref": extract_table_reference(text) or page_ref or extract_table_reference(source_file),
                        "page": page_idx + 1,
                        "fact_count": fact_count,
                        "quality_tag": quality_tag,
                        "quality_score": quality_score,
                        "domain": domain,
                        "text": text,
                    }
                )
                block_id += 1
        return chunks

    def _parse_docx_chunks(self, file_path: str, source_group: str, source_file: str) -> List[Dict]:
        chunks: List[Dict] = []
        if not os.path.exists(file_path):
            return chunks
        try:
            with zipfile.ZipFile(file_path) as zf:
                xml_bytes = zf.read("word/document.xml")
        except Exception:
            return chunks
        try:
            root = etree.fromstring(xml_bytes)
        except Exception:
            return chunks

        paragraphs: List[str] = []
        namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        p_tag = f"{{{namespace}}}p"
        t_tag = f"{{{namespace}}}t"
        for p_node in root.iter():
            if p_node.tag != p_tag:
                continue
            text_parts: List[str] = []
            for t_node in p_node.iter():
                if t_node.tag != t_tag:
                    continue
                text_parts.append(t_node.text or "")
            text = clean_text("".join(text_parts))
            if len(text) >= 8:
                paragraphs.append(text)

        if not paragraphs:
            return chunks

        group_size = 6
        for idx in range(0, len(paragraphs), group_size):
            block = clean_text(" ".join(paragraphs[idx : idx + group_size]))
            if len(block) < 80:
                continue
            facts = extract_numeric_facts(block, max_facts=6)
            chunks.append(
                {
                    "chunk_id": f"{source_group}:{os.path.basename(source_file)}:b{idx // group_size + 1}",
                    "source_group": source_group,
                    "source_file": source_file,
                    "table_ref": extract_table_reference(block) or extract_table_reference(source_file),
                    "page": 0,
                    "fact_count": len(facts),
                    "quality_tag": "docx_context",
                    "quality_score": 0.62 if facts else 0.5,
                    "domain": "methods",
                    "text": block,
                }
            )
        return chunks

    def _load_or_build_spec_index(self) -> None:
        self.spec_chunks = self._load_chunks(self.spec_meta_path)
        if self.spec_chunks:
            if faiss is not None and os.path.exists(self.spec_index_path):
                try:
                    self.spec_index = faiss.read_index(self.spec_index_path)
                except Exception:
                    self.spec_index = None
            return

        chunks: List[Dict] = []
        if os.path.isdir(self.spec_dir):
            for name in sorted(os.listdir(self.spec_dir)):
                full_path = os.path.join(self.spec_dir, name)
                lower_name = name.lower()
                if lower_name.endswith(".pdf"):
                    chunks.extend(self._parse_pdf_chunks(full_path, "spec", name))
                elif lower_name.endswith(".docx"):
                    chunks.extend(self._parse_docx_chunks(full_path, "spec", name))

        self.spec_chunks = chunks
        self._save_chunks(self.spec_meta_path, chunks)
        self.spec_index = self._build_faiss(chunks, self.spec_index_path)

    def _load_project_index(self) -> None:
        self.project_chunks = self._load_chunks(self.project_meta_path)
        if os.path.exists(self.project_facts_path):
            try:
                with open(self.project_facts_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.tfl_fact_index = loaded
            except Exception:
                self.tfl_fact_index = {}
        if self.project_chunks and faiss is not None and os.path.exists(self.project_index_path):
            try:
                self.project_index = faiss.read_index(self.project_index_path)
            except Exception:
                self.project_index = None

    def get_tfl_fact_index(self, selected_tables: Optional[List[str]] = None) -> Dict[str, Dict]:
        if not selected_tables:
            return dict(self.tfl_fact_index)
        return {name: self.tfl_fact_index[name] for name in selected_tables if name in self.tfl_fact_index}

    def refresh_project_index(
        self,
        tfl_context: Dict,
        approved_chapters: List[Dict],
        sap_path: Optional[str],
        tfl_pdf_path: Optional[str] = None,
        tfl_pdf_paths: Optional[List[str]] = None,
    ) -> None:
        chunks: List[Dict] = []
        table_mapping = tfl_context.get("table_mapping", {})
        self.tfl_fact_index = build_tfl_fact_index(tfl_context)

        for table_name in sorted(table_mapping.keys()):
            record = self.tfl_fact_index.get(table_name, {})
            evidence_text = clean_text(record.get("evidence_text", ""))
            if not evidence_text:
                continue
            fact_items = record.get("facts", [])
            fact_lines = [
                f"{row.get('name', '')}={row.get('value', '')}{row.get('unit', '')}"
                for row in fact_items[:8]
                if str(row.get("value", "")).strip()
            ]
            domain = _normalize_domain(record.get("domain", "general"))
            quality_score = float(record.get("quality_score", 0.5))
            suffix = f" 关键事实: {'; '.join(fact_lines)}" if fact_lines else ""
            chunks.append(
                {
                    "chunk_id": f"project:tfl:{table_name}",
                    "source_group": "project",
                    "source_file": f"tfl::{table_name}",
                    "table_ref": extract_table_reference(table_name),
                    "page": 0,
                    "fact_count": int(record.get("fact_count", 0)),
                    "quality_tag": record.get("quality_tag", "unknown"),
                    "quality_score": quality_score,
                    "domain": domain,
                    "text": f"{evidence_text}{suffix}".strip(),
                }
            )

        for chapter in approved_chapters:
            final_text = clean_text(chapter.get("final_markdown", ""))
            if not final_text:
                continue
            chunks.append(
                {
                    "chunk_id": f"project:csr:{chapter.get('chapter_id')}",
                    "source_group": "project",
                    "source_file": f"approved_chapter::{chapter.get('chapter_id')}",
                    "table_ref": "",
                    "page": 0,
                    "fact_count": len(extract_numeric_facts(final_text, max_facts=12)),
                    "quality_tag": "approved_context",
                    "quality_score": 0.7,
                    "domain": "general",
                    "text": final_text,
                }
            )

        if sap_path and os.path.exists(sap_path):
            sap_source_file = f"sap::{os.path.basename(sap_path)}"
            lower = str(sap_path).lower()
            if lower.endswith(".pdf"):
                chunks.extend(self._parse_pdf_chunks(sap_path, "project", sap_source_file))
            elif lower.endswith(".docx"):
                chunks.extend(self._parse_docx_chunks(sap_path, "project", sap_source_file))

        candidate_tfl_pdfs: List[str] = []
        for path in _normalize_paths(tfl_pdf_paths):
            if path not in candidate_tfl_pdfs:
                candidate_tfl_pdfs.append(path)
        for path in _normalize_paths(tfl_pdf_path):
            if path not in candidate_tfl_pdfs:
                candidate_tfl_pdfs.append(path)
        if not candidate_tfl_pdfs:
            for path in _normalize_paths(tfl_context.get("tfl_pdf_paths")):
                if path not in candidate_tfl_pdfs:
                    candidate_tfl_pdfs.append(path)
        if not candidate_tfl_pdfs:
            for path in _normalize_paths(tfl_context.get("tfl_pdf_path")):
                if path not in candidate_tfl_pdfs:
                    candidate_tfl_pdfs.append(path)

        for pdf_path in candidate_tfl_pdfs:
            if not os.path.exists(pdf_path) or not str(pdf_path).lower().endswith(".pdf"):
                continue
            chunks.extend(
                self._parse_pdf_chunks(
                    pdf_path,
                    "project_tfl_pdf",
                    f"tfl_pdf::{os.path.basename(pdf_path)}",
                )
            )

        self.project_chunks = chunks
        self._save_chunks(self.project_meta_path, chunks)
        with open(self.project_facts_path, "w", encoding="utf-8") as f:
            json.dump(self.tfl_fact_index, f, ensure_ascii=False, indent=2)
        self.project_index = self._build_faiss(chunks, self.project_index_path)

    def _vector_search(self, query: str, index, chunks: List[Dict], k: int) -> List[Dict]:
        if index is None or not chunks:
            return []
        query_vecs = self._embed_texts([query])
        if not query_vecs:
            return []
        q = np.array(query_vecs, dtype="float32")
        distances, indices = index.search(q, min(k, len(chunks)))
        rows: List[Dict] = []
        for rank, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(chunks):
                continue
            row = dict(chunks[idx])
            dist = float(distances[0][rank])
            row["score"] = round(1.0 / (1.0 + dist), 6)
            rows.append(row)
        return rows

    def _lexical_search(self, query: str, chunks: List[Dict], k: int) -> List[Dict]:
        query_terms = set(_tokenize(query))
        if not query_terms:
            return []
        scored: List[Tuple[float, Dict]] = []
        for row in chunks:
            terms = set(_tokenize(row.get("text", "")))
            overlap = len(query_terms & terms)
            if overlap <= 0:
                continue
            base = overlap / max(1, len(query_terms))
            fact_bonus = min(0.3, float(row.get("fact_count", 0)) * 0.03)
            quality_bonus = min(0.2, float(row.get("quality_score", 0.0)) * 0.2)
            score = base + fact_bonus + quality_bonus
            copy_row = dict(row)
            copy_row["score"] = round(score, 6)
            scored.append((score, copy_row))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [row for _, row in scored[:k]]

    def _compose_query(self, query: str, query_context: Optional[Dict]) -> str:
        if not query_context:
            return clean_text(query)
        pieces = [query]
        chapter_id = int(query_context.get("chapter_id", 0) or 0)
        # Resolve profile_name from benchmark_profile (may be dict or str)
        bp = query_context.get("benchmark_profile", "")
        if isinstance(bp, dict):
            profile_name = str(bp.get("name", "default")).strip() or "default"
        else:
            profile_name = "default"
        if chapter_id > 0:
            pieces.append(f"chapter_id:{chapter_id}")
            hint = _chapter_query_hint(chapter_id, profile_name=profile_name)
            if hint:
                pieces.append(hint)
        chapter_type = str(query_context.get("chapter_type", "")).strip()
        if chapter_type:
            pieces.append(f"chapter_type:{chapter_type}")
        benchmark_profile = str(query_context.get("benchmark_profile", "")).strip()
        if benchmark_profile:
            pieces.append(f"benchmark:{benchmark_profile}")
        for key in ("bindings", "required_subsections", "chapter_keywords"):
            values = query_context.get(key, [])
            if isinstance(values, list) and values:
                pieces.append(" ".join(str(v) for v in values[:12]))
        global_facts = query_context.get("global_facts", {})
        if isinstance(global_facts, dict) and global_facts:
            fact_lines = []
            for fact_key in sorted(global_facts.keys())[:8]:
                row = global_facts[fact_key]
                if isinstance(row, dict):
                    row = row.get("value", "")
                fact_lines.append(f"{fact_key}:{row}")
            if fact_lines:
                pieces.append(" ".join(fact_lines))
        return clean_text(" ".join([x for x in pieces if x]))

    def _rerank_project_rows(self, rows: List[Dict], chapter_type: str, chapter_domains: Optional[Set[str]] = None) -> List[Dict]:
        chapter_type = str(chapter_type or "").upper()
        domains = {_normalize_domain(item) for item in (chapter_domains or set()) if item}

        def _priority(row: Dict) -> Tuple[int, int, float, float, float]:
            source_file = str(row.get("source_file", ""))
            source_rank = 2
            if chapter_type in {"RESULTS", "SAFETY"}:
                if source_file.startswith("tfl_pdf::"):
                    page = int(row.get("page", 0) or 0)
                    fact_count = int(row.get("fact_count", 0) or 0)
                    source_rank = 0 if page > 0 and fact_count > 0 else 1
                elif source_file.startswith("tfl::"):
                    fact_count = int(row.get("fact_count", 0) or 0)
                    source_rank = 2 if fact_count > 0 else 3
            elif source_file.startswith("tfl::"):
                source_rank = 0
            elif source_file.startswith("tfl_pdf::"):
                source_rank = 1
            elif source_file.startswith("sap::"):
                source_rank = 0 if chapter_type == "METHODS" else 2

            quality_tag = str(row.get("quality_tag", ""))
            quality_penalty = 0
            if chapter_type in {"RESULTS", "SAFETY"} and quality_tag in {"code_only", "missing_summary"}:
                quality_penalty = 1

            domain = _normalize_domain(row.get("domain", "general"))
            domain_penalty = 0 if not domains or domain in domains or domain == "general" else 1
            quality_score = float(row.get("quality_score", 0.0))
            fact_count = float(row.get("fact_count", 0.0))
            score = float(row.get("score", 0.0))
            return (source_rank, domain_penalty + quality_penalty, -quality_score, -fact_count, -score)

        return sorted(rows, key=_priority)

    @staticmethod
    def _allowed_table_refs(allowed_tables: Set[str]) -> Set[str]:
        refs: Set[str] = set()
        for table_name in allowed_tables:
            ref = extract_table_reference(table_name)
            if ref:
                refs.add(ref)
        return refs

    def _bound_tfl_rows_from_project_chunks(self, query: str, allowed_tables: Set[str], k: int) -> List[Dict]:
        if not allowed_tables:
            return []
        allowed_refs = self._allowed_table_refs(allowed_tables)
        query_terms = set(_tokenize(query))
        rows: List[Dict] = []
        for chunk in self.project_chunks:
            source_file = str(chunk.get("source_file", ""))
            table_name = _extract_tfl_table_name(source_file)
            table_ref = str(chunk.get("table_ref", "")).strip()
            is_tfl = source_file.startswith("tfl::")
            is_tfl_pdf = source_file.startswith("tfl_pdf::")
            if is_tfl:
                if not table_name or table_name not in allowed_tables:
                    continue
            elif is_tfl_pdf:
                if allowed_refs and table_ref not in allowed_refs:
                    continue
            else:
                continue
            text_terms = set(_tokenize(chunk.get("text", "")))
            overlap = len(query_terms & text_terms)
            row = dict(chunk)
            overlap_score = round(overlap / max(1, len(query_terms)), 6)
            source_file = str(row.get("source_file", ""))
            score_bonus = 0.0
            if source_file.startswith("tfl_pdf::"):
                if int(row.get("page", 0) or 0) > 0 and int(row.get("fact_count", 0) or 0) > 0:
                    score_bonus = 0.35
                elif int(row.get("page", 0) or 0) > 0:
                    score_bonus = 0.12
            row["score"] = max(float(row.get("score", 0.0)), overlap_score + score_bonus)
            rows.append(row)
        rows.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return rows[:k]

    def _apply_binding_filter(
        self,
        project_rows: List[Dict],
        query: str,
        chapter_type: str,
        allowed_tables: Set[str],
        project_k: int,
        strict_binding: bool = False,
    ) -> List[Dict]:
        if chapter_type not in {"RESULTS", "SAFETY"} or not allowed_tables:
            return project_rows

        allowed_refs = self._allowed_table_refs(allowed_tables)
        filtered: List[Dict] = []
        for row in project_rows:
            source_file = str(row.get("source_file", ""))
            table_name = _extract_tfl_table_name(source_file)
            table_ref = str(row.get("table_ref", "")).strip()
            is_tfl = source_file.startswith("tfl::")
            is_tfl_pdf = source_file.startswith("tfl_pdf::")
            if is_tfl and table_name and table_name not in allowed_tables:
                continue
            if strict_binding and is_tfl_pdf and allowed_refs and table_ref not in allowed_refs:
                continue
            filtered.append(row)

        bound_rows = self._bound_tfl_rows_from_project_chunks(query, allowed_tables, max(project_k, 8))
        merged: List[Dict] = []
        seen = set()
        for row in filtered + bound_rows:
            key = row.get("chunk_id") or (row.get("source_file"), row.get("page"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)

        if strict_binding:
            bound_only: List[Dict] = []
            auxiliary: List[Dict] = []
            for row in merged:
                source_file = str(row.get("source_file", ""))
                if source_file.startswith("tfl::"):
                    if _extract_tfl_table_name(source_file) in allowed_tables:
                        bound_only.append(row)
                    continue
                if source_file.startswith("tfl_pdf::"):
                    table_ref = str(row.get("table_ref", "")).strip()
                    if not allowed_refs or table_ref in allowed_refs:
                        bound_only.append(row)
                    continue
                auxiliary.append(row)
            if bound_only:
                return (bound_only[: max(project_k, 6)] + auxiliary[:2])[: max(project_k + 2, project_k)]

        return merged[: max(project_k * 2, project_k)]

    def _to_citations(self, rows: List[Dict], prefix: str) -> List[Dict]:
        citations: List[Dict] = []
        for idx, row in enumerate(rows):
            source_file = row.get("source_file", "unknown")
            citations.append(
                {
                    "citation_id": f"{prefix}_{idx + 1}",
                    "source_file": source_file,
                    "page": row.get("page", 0),
                    "chunk_id": row.get("chunk_id", ""),
                    "source_group": row.get("source_group", ""),
                    "table_ref": row.get("table_ref") or extract_table_reference(source_file),
                    "domain": _normalize_domain(row.get("domain", "")),
                    "fact_count": int(row.get("fact_count", 0)),
                    "quality_tag": row.get("quality_tag", ""),
                    "quality_score": float(row.get("quality_score", 0.0)),
                    "excerpt": _safe_excerpt(row.get("text", "")),
                    "score": float(row.get("score", 0.0)),
                }
            )
        return citations

    def search(
        self,
        query: str,
        spec_top_k: Optional[int] = None,
        project_top_k: Optional[int] = None,
        query_context: Optional[Dict] = None,
    ) -> Dict:
        final_query = self._compose_query(query, query_context)
        spec_k = max(2, int(spec_top_k or self.top_k))
        project_k = max(3, int(project_top_k or self.top_k))

        spec_rows = self._vector_search(final_query, self.spec_index, self.spec_chunks, spec_k)
        if not spec_rows:
            spec_rows = self._lexical_search(final_query, self.spec_chunks, spec_k)

        project_rows = self._vector_search(final_query, self.project_index, self.project_chunks, project_k)
        if not project_rows:
            project_rows = self._lexical_search(final_query, self.project_chunks, project_k * 3)

        chapter_type = str((query_context or {}).get("chapter_type", "")).upper()
        strict_binding = bool((query_context or {}).get("strict_binding", False))
        allowed_tables = {
            str(name).strip()
            for name in (query_context or {}).get("allowed_tables", [])
            if str(name).strip()
        }
        allowed_refs = self._allowed_table_refs(allowed_tables)
        chapter_domains = {
            _normalize_domain(item)
            for item in (query_context or {}).get("chapter_domains", [])
            if str(item).strip()
        }

        project_rows = self._apply_binding_filter(
            project_rows=project_rows,
            query=final_query,
            chapter_type=chapter_type,
            allowed_tables=allowed_tables,
            project_k=project_k,
            strict_binding=strict_binding,
        )
        project_rows = self._rerank_project_rows(project_rows, chapter_type, chapter_domains=chapter_domains)

        spec_citations = self._to_citations(spec_rows[:spec_k], "SPEC")
        project_citations = self._to_citations(project_rows[: max(project_k + 4, project_k)], "PROJ")

        dedup = set()
        all_citations: List[Dict] = []
        ordered = project_citations + spec_citations if chapter_type in {"RESULTS", "SAFETY"} else spec_citations + project_citations
        for cite in ordered:
            key = (cite.get("source_file"), cite.get("page"), cite.get("chunk_id"))
            if key in dedup:
                continue
            dedup.add(key)
            all_citations.append(cite)

        coverage = {
            "spec": len(spec_citations),
            "project": len(project_citations),
            "tfl": sum(
                1
                for cite in all_citations
                if str(cite.get("source_file", "")).startswith("tfl::")
                or str(cite.get("source_file", "")).startswith("tfl_pdf::")
            ),
            "tfl_pdf": sum(1 for cite in all_citations if str(cite.get("source_file", "")).startswith("tfl_pdf::")),
            "binding_tfl": sum(
                1
                for cite in all_citations
                if (
                    str(cite.get("source_file", "")).startswith("tfl::")
                    and _extract_tfl_table_name(str(cite.get("source_file", ""))) in allowed_tables
                )
                or (
                    str(cite.get("source_file", "")).startswith("tfl_pdf::")
                    and str(cite.get("table_ref", "")) in allowed_refs
                )
            ),
            "sap": sum(1 for cite in all_citations if str(cite.get("source_file", "")).startswith("sap::")),
            "approved_chapter": sum(
                1 for cite in all_citations if str(cite.get("source_file", "")).startswith("approved_chapter::")
            ),
        }

        return {
            "query": final_query,
            "spec_citations": spec_citations,
            "project_citations": project_citations,
            "all_citations": all_citations,
            "coverage": coverage,
        }
