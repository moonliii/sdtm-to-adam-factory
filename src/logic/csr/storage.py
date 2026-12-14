"""Storage utilities for CSR generation workflow."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from hashlib import sha256
from typing import Dict, List, Optional

from core.project_manager import ProjectDataManager
from src.logic.csr.chapter_registry import CHAPTER_REGISTRY


def now_iso() -> str:
    return datetime.now().isoformat()


INLINE_CITATION_PATTERN = re.compile(r"\[(?:[A-Z]+_[0-9]+|citation:\s*[^\]]+)\]", re.IGNORECASE)


def _sanitize_export_text(text: str) -> str:
    cleaned = INLINE_CITATION_PATTERN.sub("", str(text or ""))
    cleaned = re.sub(r"\s+([，。；：！？,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class CSRStorage:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.dm = ProjectDataManager(project_id)
        self.project_base = os.path.join("data", "projects", project_id)
        self.csr_dir = os.path.join(self.project_base, "csr")
        self.chapters_dir = os.path.join(self.csr_dir, "chapters")
        self.final_dir = os.path.join(self.csr_dir, "final")
        self.index_dir = os.path.join(self.csr_dir, "index")
        for path in (self.csr_dir, self.chapters_dir, self.final_dir, self.index_dir):
            os.makedirs(path, exist_ok=True)

    @staticmethod
    def build_tfl_snapshot(tfl_context: Dict) -> Dict:
        table_mapping = tfl_context.get("table_mapping", {})
        generated_tfls = tfl_context.get("generated_tfls", {})

        summary_fields = {
            "table_mapping_keys": sorted(table_mapping.keys()),
            "generated_keys": sorted(generated_tfls.keys()),
            "summaries": {
                key: generated_tfls[key].get("summary", "")[:500]
                for key in sorted(generated_tfls.keys())
            },
        }
        digest = sha256(
            json.dumps(summary_fields, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        summary_fields["hash"] = digest
        return summary_fields

    def build_default_context(self, tfl_snapshot: Dict) -> Dict:
        chapters = []
        for chapter in CHAPTER_REGISTRY:
            chapters.append(
                {
                    "chapter_id": chapter["chapter_id"],
                    "title": chapter["title"],
                    "status": "not_started",
                    "version": 0,
                    "updated_at": now_iso(),
                }
            )
        return {
            "stage": "generation",
            "current_chapter_id": 1,
            "chapters": chapters,
            "approved_sequence": [],
            "tfl_snapshot": tfl_snapshot,
            "benchmark_profile": {
                "name": "pilot_900172",
                "baseline_pdf": "",
                "language": "en",
                "chapters": [10, 11, 12, 13, 14],
            },
            "report_spec": {},
            "chapter_tasks": [],
            "global_facts": {},
            "consistency_flags": [],
            "reference_check": {},
            "reference_alignment": {},
            "citation_repair_log": [],
            "tfl_fact_index": {},
            "final_markdown_path": "",
            "final_outputs": {},
            "audit_log": [],
        }

    def load_context(self) -> Dict:
        return self.dm.load_context("csr")

    def save_context(self, context: Dict) -> None:
        self.dm.save_context("csr", context)

    def append_audit(self, context: Dict, action: str, chapter_id: Optional[int] = None, detail: Optional[Dict] = None) -> Dict:
        context.setdefault("audit_log", [])
        context["audit_log"].append(
            {
                "time": now_iso(),
                "action": action,
                "chapter_id": chapter_id,
                "detail": detail or {},
            }
        )
        return context

    def chapter_file_path(self, chapter_id: int) -> str:
        return os.path.join(self.chapters_dir, f"{chapter_id:02d}.json")

    def load_chapter(self, chapter_id: int) -> Dict:
        path = self.chapter_file_path(chapter_id)
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_chapter(self, chapter_id: int, payload: Dict) -> None:
        path = self.chapter_file_path(chapter_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def list_chapter_payloads(self) -> List[Dict]:
        payloads = []
        for chapter in CHAPTER_REGISTRY:
            payload = self.load_chapter(chapter["chapter_id"])
            if payload:
                payloads.append(payload)
        return payloads

    def get_approved_chapters(self) -> List[Dict]:
        approved = []
        for payload in self.list_chapter_payloads():
            if payload.get("status") == "approved":
                approved.append(payload)
        return sorted(approved, key=lambda x: x.get("chapter_id", 999))

    def mark_chapters_stale(self, start_chapter_id: int) -> None:
        for chapter in CHAPTER_REGISTRY:
            chapter_id = chapter["chapter_id"]
            if chapter_id < start_chapter_id:
                continue
            payload = self.load_chapter(chapter_id)
            if not payload:
                continue
            payload["status"] = "stale"
            payload["updated_at"] = now_iso()
            self.save_chapter(chapter_id, payload)

    def export_markdown(self, context: Dict) -> str:
        toc_lines = []
        body_lines = ["# Clinical Study Report (CSR)", ""]
        for chapter in CHAPTER_REGISTRY:
            chapter_id = chapter["chapter_id"]
            title = chapter["title"]
            payload = self.load_chapter(chapter_id)
            final_text = payload.get("final_markdown", "") if payload else ""
            final_text = _sanitize_export_text(final_text)
            toc_lines.append(f"- {chapter_id}. {title}")
            body_lines.append(f"## {chapter_id}. {title}")
            body_lines.append("")
            body_lines.append(final_text or "待确认")
            body_lines.append("")

        qc_lines = ["## Quality Control Summary", ""]
        consistency_flags = context.get("consistency_flags", [])
        if consistency_flags:
            for flag in consistency_flags:
                severity = flag.get("severity", "info")
                flag_type = flag.get("type", "quality")
                message = flag.get("message", "")
                qc_lines.append(f"- [{severity}] {flag_type}: {message}")
        else:
            qc_lines.append("- 无高风险一致性问题。")

        machine_markdown = "\n".join(["## Table of Contents", "", *toc_lines, "", *body_lines, *qc_lines, ""])
        thesis_markdown = "\n".join(["## Table of Contents", "", *toc_lines, "", *body_lines, ""])

        machine_path = os.path.join(self.final_dir, "csr_report_machine.md")
        thesis_path = os.path.join(self.final_dir, "csr_report_thesis.md")
        legacy_path = os.path.join(self.final_dir, "csr_report.md")
        with open(machine_path, "w", encoding="utf-8") as f:
            f.write(machine_markdown)
        with open(thesis_path, "w", encoding="utf-8") as f:
            f.write(thesis_markdown)
        with open(legacy_path, "w", encoding="utf-8") as f:
            f.write(machine_markdown)

        context["final_markdown_path"] = machine_path
        context["final_outputs"] = {
            "machine_eval": machine_path,
            "thesis": thesis_path,
            "legacy": legacy_path,
        }
        return machine_path
