import os

import streamlit as st

from core.base_module import BaseModule
from modules.tfl_module import is_tfl_complete
from src.logic.csr.orchestrator import CSRGenerationOrchestrator
from src.utils.demo_mode import is_demo_mode


class CsrModule(BaseModule):
    def __init__(self, project_id: str):
        super().__init__(project_id, 'csr')

    def check_prerequisites(self):
        tfl_context = self.dm.load_context('tfl')
        if is_demo_mode(tfl_context):
            return True, []
        complete, missing = is_tfl_complete(tfl_context)
        if not complete:
            return False, missing
        return True, []

    def get_stage_info(self):
        orchestrator = CSRGenerationOrchestrator(self.project_id)
        return orchestrator.get_csr_status()



def show_csr_module():
    st.title("CSR报告生成")

    action_msg = st.session_state.pop("csr_action_msg", "")
    action_msg_type = st.session_state.pop("csr_action_msg_type", "success")
    if action_msg:
        if action_msg_type == "error":
            st.error(action_msg)
        elif action_msg_type == "warning":
            st.warning(action_msg)
        else:
            st.success(action_msg)

    if not st.session_state.get('current_project'):
        st.warning("请先选择或创建项目")
        return

    project_id = st.session_state.current_project
    csr_module = CsrModule(project_id)
    orchestrator = CSRGenerationOrchestrator(project_id)
    # if is_demo_mode():
    #     st.info("演示模式已开启：章节生成将使用本地模拟逻辑，不调用大模型。")

    can_proceed, missing = csr_module.check_prerequisites()
    if not can_proceed:
        st.error("CSR模块要求 TFL 全量完成后方可开始。")
        for item in missing:
            st.write(f"- {item}")
        if st.button("前往TFL模块"):
            st.session_state.current_page = 'tfl'
            st.rerun()
        return

    status = orchestrator.get_csr_status()
    if not status.get("initialized"):
        st.info("尚未初始化 CSR 章节树。")
        if st.button("初始化CSR项目", type="primary"):
            try:
                orchestrator.init_csr_project()
                st.success("初始化完成")
                st.rerun()
            except Exception as e:
                st.error(f"初始化失败: {e}")
        return

    _show_status_panel(status)
    _show_chapter_workspace(orchestrator, status)



def _show_status_panel(status: dict):
    stage = status.get("stage", "generation")
    current = status.get("current_chapter_id", 1)
    chapters = status.get("chapters", [])
    approved_count = sum(1 for row in chapters if row.get("status") == "approved")
    consistency_flags = status.get("consistency_flags", [])
    high_consistency = sum(1 for row in consistency_flags if row.get("severity") == "high")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("当前阶段", stage)
    with col2:
        st.metric("当前章节", current)
    with col3:
        st.metric("已确认章节", f"{approved_count}/16")

    if consistency_flags:
        if high_consistency:
            st.error(f"全局一致性高风险问题: {high_consistency} 条")
        else:
            st.info(f"全局一致性提示: {len(consistency_flags)} 条")

    with st.expander("章节状态总览", expanded=False):
        for row in chapters:
            st.write(
                f"第{row.get('chapter_id')}章 | {row.get('title')} | 状态: {row.get('status')} | 版本: {row.get('version')}"
            )
    with st.expander("一致性核验结果", expanded=False):
        if not consistency_flags:
            st.write("无")
        else:
            for flag in consistency_flags:
                st.write(f"- [{flag.get('severity')}] {flag.get('type')}: {flag.get('message')}")



def _show_chapter_workspace(orchestrator: CSRGenerationOrchestrator, status: dict):
    chapters = status.get("chapters", [])
    chapter_ids = [row.get("chapter_id") for row in chapters]
    chapter_titles = {row.get("chapter_id"): row.get("title") for row in chapters}

    if not chapter_ids:
        st.warning("章节信息为空")
        return

    default_chapter = status.get("current_chapter_id", 1)
    if "csr_selected_chapter" not in st.session_state or st.session_state["csr_selected_chapter"] not in chapter_ids:
        st.session_state["csr_selected_chapter"] = default_chapter

    selected_chapter = st.selectbox(
        "选择章节",
        options=chapter_ids,
        format_func=lambda cid: f"第{cid}章 - {chapter_titles.get(cid, '')}",
        key="csr_selected_chapter",
    )

    payload = status.get("chapter_payloads", {}).get(selected_chapter, {})
    chapter_entry = next((row for row in chapters if row.get("chapter_id") == selected_chapter), {})
    chapter_status = chapter_entry.get("status", "not_started")
    current_chapter_id = status.get("current_chapter_id", 1)
    approved_count = sum(1 for row in chapters if row.get("status") == "approved")

    st.subheader(f"第{selected_chapter}章 - {chapter_titles.get(selected_chapter, '')}")
    st.caption(f"章节状态: {chapter_status}")

    col1, col2, col3 = st.columns(3)

    with col1:
        generate_disabled = selected_chapter != current_chapter_id and chapter_status != "stale"
        if st.button("生成章节", type="primary", disabled=generate_disabled):
            try:
                orchestrator.generate_chapter(selected_chapter)
                st.session_state["csr_action_msg"] = f"第 {selected_chapter} 章生成完成。"
                st.session_state["csr_action_msg_type"] = "success"
                st.rerun()
            except Exception as e:
                st.session_state["csr_action_msg"] = str(e)
                st.session_state["csr_action_msg_type"] = "error"
                st.rerun()

    with col2:
        if st.button("重生成本章"):
            try:
                orchestrator.regenerate_chapter(selected_chapter)
                st.session_state["csr_selected_chapter"] = selected_chapter
                st.session_state["csr_action_msg"] = f"第 {selected_chapter} 章已重生成，后续章节已标记 stale。"
                st.session_state["csr_action_msg_type"] = "warning"
                st.rerun()
            except Exception as e:
                st.session_state["csr_action_msg"] = str(e)
                st.session_state["csr_action_msg_type"] = "error"
                st.rerun()

    with col3:
        if st.button("刷新状态"):
            st.rerun()

    if not payload:
        st.info("本章尚无内容，请先点击“生成章节”。")
        return

    _show_payload_editor(orchestrator, selected_chapter, payload)

    st.divider()
    st.markdown("### 最终导出")
    can_export = approved_count == len(chapter_ids)
    if st.button("导出最终Markdown", disabled=not can_export, key="csr_export_final"):
        try:
            export_path = orchestrator.export_csr_markdown()
            st.session_state["csr_export_path"] = export_path
            st.session_state["csr_action_msg"] = "已生成最终文件，可立即下载。"
            st.session_state["csr_action_msg_type"] = "success"
            st.rerun()
        except Exception as e:
            st.session_state["csr_action_msg"] = str(e)
            st.session_state["csr_action_msg_type"] = "error"
            st.rerun()

    final_path = st.session_state.get("csr_export_path") or status.get("final_markdown_path", "")
    if status.get("stage") == "completed":
        st.success("CSR已完成")
    if final_path and os.path.exists(final_path):
        with open(final_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.download_button("下载CSR Markdown", content, "csr_report.md", "text/markdown")



def _show_payload_editor(orchestrator: CSRGenerationOrchestrator, chapter_id: int, payload: dict):
    draft = payload.get("draft_markdown", "")
    edited = payload.get("edited_markdown") or draft

    st.markdown("### 草稿预览")
    st.markdown(draft if draft else "_无草稿内容_")

    st.markdown("### 编辑区")
    edited_text = st.text_area(
        "编辑章节内容（确认后用于后续章节引用）",
        value=edited,
        height=420,
        key=f"csr_editor_{chapter_id}_{payload.get('version', 0)}",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("保存编辑", key=f"save_edit_{chapter_id}"):
            try:
                orchestrator.save_chapter_edit(chapter_id, edited_text)
                st.session_state["csr_action_msg"] = f"第 {chapter_id} 章编辑已保存。"
                st.session_state["csr_action_msg_type"] = "success"
                st.rerun()
            except Exception as e:
                st.session_state["csr_action_msg"] = str(e)
                st.session_state["csr_action_msg_type"] = "error"
                st.rerun()

    with col2:
        if st.button("确认本章", key=f"approve_{chapter_id}", type="primary"):
            try:
                # 先保存当前编辑内容，再执行确认，避免“确认时用的是旧草稿”。
                orchestrator.save_chapter_edit(chapter_id, edited_text)
                next_chapter = orchestrator.approve_chapter(chapter_id)
                if next_chapter:
                    st.session_state["csr_selected_chapter"] = next_chapter
                    st.session_state["csr_action_msg"] = f"第 {chapter_id} 章已确认，已切换到第 {next_chapter} 章。"
                    st.session_state["csr_action_msg_type"] = "success"
                    st.rerun()
                else:
                    st.session_state["csr_selected_chapter"] = chapter_id
                    st.session_state["csr_action_msg"] = "所有章节已确认，CSR已完成。"
                    st.session_state["csr_action_msg_type"] = "success"
                    try:
                        export_path = orchestrator.export_csr_markdown()
                        st.session_state["csr_export_path"] = export_path
                    except Exception as export_error:
                        st.session_state["csr_action_msg"] = (
                            f"章节已确认，但自动导出失败，请手动点击“导出最终Markdown”：{export_error}"
                        )
                        st.session_state["csr_action_msg_type"] = "warning"
                    st.rerun()
            except Exception as e:
                st.session_state["csr_action_msg"] = str(e)
                st.session_state["csr_action_msg_type"] = "error"
                st.rerun()

    st.markdown("### 质量标记")
    flags = payload.get("quality_flags", [])
    if not flags:
        st.write("无")
    else:
        for flag in flags:
            st.write(f"- [{flag.get('severity')}] {flag.get('type')}: {flag.get('message')}")

    st.markdown("### 段落级证据链")
    citations = payload.get("citations", [])
    if citations:
        for cite in citations:
            st.write(
                f"- {cite.get('citation_id')} | {cite.get('source_file')} | page={cite.get('page')} | score={cite.get('score')}"
            )

    st.markdown("### EvidenceMap")
    evidence_map = payload.get("evidence_map", [])
    if evidence_map:
        for item in evidence_map:
            st.write(
                f"- {item.get('paragraph_id')} | {item.get('support_type')} | citations={item.get('citation_ids')}"
            )
    else:
        st.write("无")

    st.markdown("### 提取事实 (F_global)")
    extracted_facts = payload.get("extracted_facts", [])
    if extracted_facts:
        for row in extracted_facts:
            st.write(
                f"- {row.get('fact_key')} = {row.get('fact_value')} | paragraph={row.get('paragraph_id')}"
            )
    else:
        st.write("无")
