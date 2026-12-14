import streamlit as st
import pandas as pd
import os
import fitz
from core.project_manager import ProjectDataManager
from core.base_module import BaseModule
from src.utils.tfl_parser_v2 import TFLShellParserV2
from src.logic.tfl_generator_v2 import TFLGeneratorV2
from src.utils.rag_system import RAGSystem
from src.utils.demo_mode import is_demo_mode

def get_project_rag_system(project_id: str) -> RAGSystem:
    """按项目隔离RAG索引，避免跨项目污染。"""
    rag_dir = f"data/projects/{project_id}/rag_index"
    os.makedirs(rag_dir, exist_ok=True)
    index_path = os.path.join(rag_dir, "sap.faiss")
    return RAGSystem(index_path=index_path)

class TflModule(BaseModule):
    def __init__(self, project_id: str):
        super().__init__(project_id, 'tfl')
    
    def check_prerequisites(self):
        # 如果用户选择了adam_upload模式，允许进入上传界面
        context = self.load_progress()
        if is_demo_mode(context):
            return True, []
        if context.get('stage') == 'adam_upload':
            return True, []
        
        has_adam = self.dm.has_adam_datasets()
        if not has_adam:
            return False, ["需要先完成ADaM数据集生成或上传ADaM数据"]
        return True, []
    
    def get_data_source_type(self):
        """获取数据源类型"""
        context = self.load_progress()
        return context.get('data_source_type', 'sdtm_conversion')
    
    def get_stage_info(self):
        context = self.load_progress()
        return {
            'stage': context.get('stage', 'upload'),
            'table_mapping': context.get('table_mapping', {}),
            'tfl_pdf_path': context.get('tfl_pdf_path', ''),
            'generated_tfls': context.get('generated_tfls', {})
        }


def is_tfl_complete(context: dict):
    """校验 TFL 是否已完整生成，可供 CSR 使用。"""
    missing = []
    table_mapping = context.get('table_mapping', {})
    generated_tfls = context.get('generated_tfls', {})

    if not table_mapping:
        missing.append("缺少 table_mapping")
    if not generated_tfls:
        missing.append("缺少 generated_tfls")

    if table_mapping and generated_tfls:
        pending_tables = [name for name in table_mapping.keys() if name not in generated_tfls]
        if pending_tables:
            missing.append(f"未生成表格: {', '.join(pending_tables[:10])}")

        invalid_tables = [
            name for name, result in generated_tfls.items()
            if not result.get('summary') or not result.get('html_content')
        ]
        if invalid_tables:
            missing.append(f"结果不完整: {', '.join(invalid_tables[:10])}")

    return len(missing) == 0, missing


def _build_auto_page_mapping(pdf_path: str, max_candidates: int = 30) -> dict:
    """当目录解析失败时，按PDF页自动生成候选表映射（每页一个候选）。"""
    if not pdf_path or not os.path.exists(pdf_path):
        return {}
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        doc.close()
    except Exception:
        return {}

    max_pages = min(total_pages, max(1, int(max_candidates)))
    mapping = {}
    for page_no in range(1, max_pages + 1):
        mapping[f"自动候选-第{page_no}页"] = [page_no]
    return mapping


def _build_mapping_from_generated_tfls(context: dict, pdf_path: str) -> dict:
    """优先使用历史已生成表名恢复可选清单。"""
    generated_tfls = context.get('generated_tfls', {})
    if not isinstance(generated_tfls, dict) or not generated_tfls:
        return {}

    table_names = [str(x).strip() for x in generated_tfls.keys() if str(x).strip()]
    if not table_names:
        return {}

    total_pages = 0
    if pdf_path and os.path.exists(pdf_path):
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            doc.close()
        except Exception:
            total_pages = 0

    mapping = {}
    for idx, name in enumerate(table_names, start=1):
        if total_pages > 0:
            page_no = min(idx, total_pages)
        else:
            page_no = idx
        mapping[name] = [page_no]
    return mapping


def _recover_table_mapping_without_manual(tfl_module: TflModule, context: dict) -> dict:
    """无手动模式下恢复表映射：历史结果 -> 目录解析 -> 自动页候选。"""
    existing = context.get('table_mapping', {})
    if isinstance(existing, dict) and existing:
        return existing

    parser = TFLShellParserV2(tfl_module.project_id)
    pdf_path = str(context.get('tfl_pdf_path', '')).strip()

    # 1) 历史已生成结果恢复
    mapping = _build_mapping_from_generated_tfls(context, pdf_path)

    # 2) 目录解析恢复
    if not mapping and pdf_path and os.path.exists(pdf_path):
        try:
            mapping = parser._parse_toc(pdf_path)
        except Exception:
            mapping = {}

    # 3) 按页自动候选恢复
    if not mapping and pdf_path and os.path.exists(pdf_path):
        mapping = _build_auto_page_mapping(pdf_path)

    if mapping:
        try:
            parser._save_metadata(mapping)
        except Exception:
            pass
    return mapping


def _use_local_only_tfl(context: dict) -> bool:
    """统一判定是否走本地免模型路径。"""
    if not isinstance(context, dict):
        return is_demo_mode()
    return bool(
        context.get("local_only_tfl")
        or context.get("show_all_steps")
        or is_demo_mode(context)
    )


def _build_local_table_structure(selected_table: str, context: dict) -> dict:
    """无LLM模式下构建可执行的表结构。"""
    existing = context.get('table_structure')
    if isinstance(existing, dict) and existing.get('rows') and existing.get('columns'):
        return existing

    # 优先当前表历史结果
    generated_tfls = context.get('generated_tfls', {})
    current = generated_tfls.get(selected_table, {}) if isinstance(generated_tfls, dict) else {}
    if isinstance(current, dict):
        stc = current.get('table_structure')
        if isinstance(stc, dict) and stc.get('rows') and stc.get('columns'):
            return stc
        derived = _derive_structure_from_html(current.get('html_content', ''))
        if derived:
            return derived

    # 兜底使用任意已生成表推导结构
    if isinstance(generated_tfls, dict):
        for result in generated_tfls.values():
            if not isinstance(result, dict):
                continue
            stc = result.get('table_structure')
            if isinstance(stc, dict) and stc.get('rows') and stc.get('columns'):
                return stc
            derived = _derive_structure_from_html(result.get('html_content', ''))
            if derived:
                return derived

    # 最后兜底：最小可执行结构（不触发LLM）
    return {
        "table_type": "local_runtime",
        "rows": ["样本量 n(%)"],
        "columns": ["Treatment", "Control", "Total"],
        "cells": [
            {"row": "样本量 n(%)", "col": "Treatment", "stat_type": "count_pct"},
            {"row": "样本量 n(%)", "col": "Control", "stat_type": "count_pct"},
            {"row": "样本量 n(%)", "col": "Total", "stat_type": "count"},
        ],
    }


def _local_calc_code() -> str:
    return """
def calculate_table_stats(adam_datasets):
    result = {"_warnings": []}
    adsl = adam_datasets.get("ADSL")
    if adsl is None or len(adsl) == 0:
        result["_warnings"].append("缺少ADSL数据，无法计算样本量。")
        return result

    trt_col = get_treatment_col(adsl)
    if not trt_col:
        result["_warnings"].append("未找到治疗分组列（TRT01A/TRT01P/ARM）。")
        return result

    counts = adsl[trt_col].fillna("MISSING").astype(str).value_counts(dropna=False)
    total = int(len(adsl))
    row = {}
    for group_name, n in counts.items():
        row[str(group_name)] = safe_count_pct(n, total)
    row["Total"] = str(total)
    result["样本量 n(%)"] = row
    return result
""".strip()


def _build_local_html_from_stats(selected_table: str, stats: dict) -> str:
    rows = []
    for row_key, row_val in (stats or {}).items():
        if str(row_key).startswith("_"):
            continue
        if isinstance(row_val, dict):
            one = {"指标": str(row_key)}
            for k, v in row_val.items():
                one[str(k)] = str(v)
            rows.append(one)
        else:
            rows.append({"指标": str(row_key), "值": str(row_val)})

    if not rows:
        rows = [{"指标": "样本量 n(%)", "值": "数据不足"}]
    df = pd.DataFrame(rows)
    return (
        f"<h4>{selected_table}</h4>"
        + df.to_html(index=False, border=1, justify="left")
    )


def _build_local_summary_from_stats(selected_table: str, stats: dict) -> str:
    warning_count = len((stats or {}).get("_warnings", [])) if isinstance(stats, dict) else 0
    return f"{selected_table} 本地模式生成完成。统计告警 {warning_count} 条。"


def _infer_stat_type_from_value(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return "value"
    if "%" in text:
        return "count_pct"
    if "±" in text:
        return "mean_sd"
    return "value"


def _derive_structure_from_html(html_content: str) -> dict:
    text = str(html_content or "").strip()
    if not text:
        return {}
    try:
        tables = pd.read_html(text)
    except Exception:
        return {}
    if not tables:
        return {}

    df = tables[0].fillna("")
    columns = [str(c) for c in df.columns.tolist()]
    if not columns:
        return {}

    rows = [str(v) for v in df.iloc[:, 0].astype(str).tolist()] if df.shape[1] >= 1 else []
    cells = []
    for ridx in range(df.shape[0]):
        row_name = rows[ridx] if ridx < len(rows) else f"row_{ridx+1}"
        for cidx in range(1, df.shape[1]):
            col_name = columns[cidx]
            val = str(df.iloc[ridx, cidx]).strip()
            if not val:
                continue
            cells.append(
                {
                    "row": row_name,
                    "col": col_name,
                    "stat_type": _infer_stat_type_from_value(val),
                    "observed_value": val,
                }
            )

    return {
        "table_type": "derived_from_generated_html",
        "rows": rows,
        "columns": columns[1:] if len(columns) > 1 else columns,
        "cells": cells,
    }


def _recover_table_images_if_possible(tfl_module: TflModule, context: dict, selected_table: str) -> list:
    parser = TFLShellParserV2(tfl_module.project_id)
    image_paths = parser.get_table_images(selected_table)
    if image_paths:
        return image_paths

    table_mapping = context.get("table_mapping", {})
    if not isinstance(table_mapping, dict) or selected_table not in table_mapping:
        return []

    page_numbers = []
    for page_no in table_mapping.get(selected_table, []) or []:
        try:
            page_no_int = int(page_no)
        except Exception:
            continue
        if page_no_int >= 1:
            page_numbers.append(page_no_int)
    if not page_numbers:
        return []

    tfl_pdf_paths = []
    main_pdf = str(context.get("tfl_pdf_path", "")).strip()
    if main_pdf:
        tfl_pdf_paths.append(main_pdf)
    extra_pdfs = context.get("tfl_pdf_paths", [])
    if isinstance(extra_pdfs, list):
        for p in extra_pdfs:
            p_str = str(p or "").strip()
            if p_str and p_str not in tfl_pdf_paths:
                tfl_pdf_paths.append(p_str)

    try:
        # 历史项目可能缺失 metadata，先恢复映射。
        parser._save_metadata(table_mapping)
    except Exception:
        pass

    # 定向补图：跨候选PDF只渲染选中表需要的页，避免全量转图。
    for pdf_path in tfl_pdf_paths:
        if not pdf_path or not os.path.exists(pdf_path) or not str(pdf_path).lower().endswith(".pdf"):
            continue
        try:
            doc = fitz.open(pdf_path)
        except Exception:
            continue
        try:
            total_pages = len(doc)
            for page_no in page_numbers:
                if page_no < 1 or page_no > total_pages:
                    continue
                out_path = os.path.join(parser.images_dir, f"page_{page_no}.png")
                if os.path.exists(out_path):
                    continue
                page = doc[page_no - 1]
                mat = fitz.Matrix(2.0, 2.0)
                pix = page.get_pixmap(matrix=mat)
                pix.save(out_path)
        finally:
            doc.close()

    return parser.get_table_images(selected_table)

def show_tfl_module():
    """显示TFL生成模块"""
    st.title("TFL生成")
    
    if not st.session_state.get('current_project'):
        st.warning("请先选择或创建项目")
        return
    
    project_id = st.session_state.current_project
    tfl_module = TflModule(project_id)
    
    # 检查前置条件
    can_proceed, missing = tfl_module.check_prerequisites()
    
    if not can_proceed:
        show_data_source_selection(tfl_module)
        return
    
    # 获取当前阶段
    stage_info = tfl_module.get_stage_info()
    current_stage = stage_info['stage']
    context = tfl_module.load_progress()
    # if is_demo_mode(context):
    #     st.info("演示模式已开启：流程将使用本地模拟数据，不调用大模型。")
    complete, _ = is_tfl_complete(context)
    if complete and current_stage != 'completed' and not is_demo_mode(context) and not context.get('show_all_steps'):
        context['stage'] = 'completed'
        tfl_module.save_progress('completed', context)
        current_stage = 'completed'
    
    # 根据阶段显示不同界面
    if current_stage == 'upload':
        show_tfl_upload_interface(tfl_module)
    elif current_stage == 'adam_upload':
        show_adam_upload_interface(tfl_module)
    elif current_stage == 'manual_add':
        # 不再依赖手动添加，自动恢复后进入表格选择。
        recovered = _recover_table_mapping_without_manual(tfl_module, context)
        context['table_mapping'] = recovered
        context['stage'] = 'table_selection'
        tfl_module.save_progress('table_selection', context)
        st.rerun()
    elif current_stage == 'table_selection':
        show_table_selection_interface(tfl_module)
    elif current_stage == 'generation':
        show_tfl_generation_interface(tfl_module)
    elif current_stage == 'completed':
        show_tfl_results_interface(tfl_module)

def show_tfl_upload_interface(tfl_module: TflModule):
    """显示TFL Shell上传界面（SDTM转换模式）"""

    st.header("1. 上传TFL Shell文件")
    st.info("当前使用从 SDTM 转换的 ADaM 数据集")
    
    # 显示已生成的ADaM数据集
    adam_datasets = tfl_module.dm.load_datasets()
    st.success(f"已加载 {len(adam_datasets)} 个ADaM数据集")
    
    # TFL Shell文件上传
    tfl_file = st.file_uploader(
        "选择TFL Shell PDF文件",
        type="pdf",
        help="上传包含表格模板的TFL Shell PDF文件"
    )
    
    if tfl_file:
        st.info(f"已选择文件: {tfl_file.name} ({tfl_file.size / 1024:.1f} KB)")
        
        if st.button("解析TFL并转换图片", type="primary"):
            with st.spinner("正在解析PDF并转换图片..."):
                try:
                    # 保存文件
                    upload_dir = f"data/projects/{tfl_module.project_id}/uploads"
                    os.makedirs(upload_dir, exist_ok=True)
                    
                    tfl_path = os.path.join(upload_dir, tfl_file.name)
                    with open(tfl_path, "wb") as f:
                        f.write(tfl_file.getbuffer())
                    
                    # 使用新的解析器解析PDF并转换图片
                    parser = TFLShellParserV2(tfl_module.project_id)
                    table_mapping = parser.parse_and_convert(tfl_path)
                    
                    if table_mapping:
                        # 保存解析结果
                        context = {
                            'stage': 'table_selection',
                            'data_source_type': 'sdtm_conversion',
                            'tfl_pdf_path': tfl_path,
                            'table_mapping': table_mapping,
                            'adam_datasets': {k: v.to_dict() for k, v in adam_datasets.items()}
                        }
                        tfl_module.save_progress('table_selection', context)
                        
                        st.success(f"成功解析 {len(table_mapping)} 个表格并转换为图片")
                        st.rerun()
                    else:
                        st.warning("未解析到目录，正在自动恢复表清单...")
                        context = {
                            'stage': 'table_selection',
                            'data_source_type': 'sdtm_conversion',
                            'tfl_pdf_path': tfl_path,
                            'table_mapping': {},
                            'adam_datasets': {k: v.to_dict() for k, v in adam_datasets.items()}
                        }
                        context['table_mapping'] = _recover_table_mapping_without_manual(tfl_module, context)
                        tfl_module.save_progress('table_selection', context)
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"文件处理失败: {e}")

def show_table_selection_interface(tfl_module: TflModule):
    """显示表名选择界面"""
    st.header("2. 选择要生成的表格")
    
    context = tfl_module.load_progress()
    table_mapping = context.get('table_mapping', {})
    show_all_steps = bool(context.get('show_all_steps', False))
    
    if not table_mapping:
        recovered = _recover_table_mapping_without_manual(tfl_module, context)
        if recovered:
            context['table_mapping'] = recovered
            tfl_module.save_progress('table_selection', context)
            st.rerun()
            return

        st.error("当前没有可用表格映射，且自动恢复失败。")
        if st.button("重新自动恢复表清单", key="retry_auto_recover_table_mapping_btn"):
            context['table_mapping'] = _recover_table_mapping_without_manual(tfl_module, context)
            tfl_module.save_progress('table_selection', context)
            st.rerun()
        return
    
    st.success(f"已解析 {len(table_mapping)} 个表格")
    if show_all_steps:
        st.info("真实步骤展示模式：可对已完成表格重新走完整步骤。")
    
    # 自动恢复按钮
    if st.button("🔄 自动刷新表格清单"):
        context['table_mapping'] = _recover_table_mapping_without_manual(tfl_module, context)
        tfl_module.save_progress('table_selection', context)
        st.rerun()
    
    st.divider()
    
    # 显示表名列表
    for table_name, pages in table_mapping.items():
        with st.expander(f"{table_name}", expanded=False):
            generated_tfls = context.get('generated_tfls', {})
            button_label = "重新走步骤" if show_all_steps and table_name in generated_tfls else "生成表格"
            if st.button(button_label, key=f"gen_{table_name}", type="primary"):
                if show_all_steps and table_name in generated_tfls:
                    del generated_tfls[table_name]
                    context['generated_tfls'] = generated_tfls
                    for key in ['generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
                        context.pop(key, None)
                context['selected_table'] = table_name
                context['stage'] = 'generation'
                tfl_module.save_progress('generation', context)
                st.rerun()

    if show_all_steps:
        st.divider()
        if st.button("结束步骤展示，返回结果页", key="tfl_stop_show_all_steps_from_selection"):
            context['stage'] = 'completed'
            context['show_all_steps'] = False
            tfl_module.save_progress('completed', context)
            st.rerun()



def show_tfl_generation_interface(tfl_module: TflModule):
    """显示TFL生成界面 - 使用VL模型"""
    st.header("3. TFL生成")
    
    context = tfl_module.load_progress()
    show_all_steps = bool(context.get('show_all_steps', False))
    selected_table = context.get('selected_table')
    
    if not selected_table:
        if show_all_steps:
            table_mapping = context.get('table_mapping', {})
            table_names = list(table_mapping.keys())
            if not table_names:
                st.error("缺少表格映射信息")
                return
            selected_table = st.selectbox("选择要展示步骤的表格", table_names, key="tfl_show_all_steps_selected_table")
            context['selected_table'] = selected_table
            tfl_module.save_progress('generation', context)
        else:
            st.error("缺少必要信息")
            return
    
    st.info(f"📋 正在生成: {selected_table}")
    if _use_local_only_tfl(context):
        st.info("当前为本地生成模式：步骤2/3/4不调用大模型。")
    
    # 检查是否已有生成结果
    generated_tfls = context.get('generated_tfls', {})
    if selected_table in generated_tfls:
        if show_all_steps:
            st.warning("该表格已完成。点击下方按钮可清除当前结果并重新走真实步骤。")
            if st.button("清除结果并重新走步骤", type="primary", key=f"restart_real_steps_{selected_table}"):
                del context['generated_tfls'][selected_table]
                for key in ['generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
                    context.pop(key, None)
                context['generation_stage'] = 'start'
                tfl_module.save_progress('generation', context)
                st.rerun()
            st.divider()
        show_generated_tfl_result(tfl_module, selected_table, generated_tfls[selected_table], context)
        if not show_all_steps:
            return
    
    # 检查生成阶段
    generation_stage = context.get('generation_stage', 'start')
    
    # 显示当前进度
    stage_map = {
        'start': 1,
        'structure_analysis': 2,
        'code_generation': 3,
        'code_execution': 4,
        'summary_review': 4
    }
    current_step = stage_map.get(generation_stage, 1)
    st.progress(current_step / 4, text=f"当前进度: 步骤 {current_step}/4")
    
    # 根据阶段显示不同界面
    if generation_stage == 'start':
        show_step1_template_preview(tfl_module, selected_table, context)
    elif generation_stage == 'structure_analysis':
        show_step2_structure_analysis(tfl_module, selected_table, context)
    elif generation_stage == 'code_generation':
        show_step3_code_review(tfl_module, selected_table, context)
    elif generation_stage in ['code_execution', 'summary_review']:
        show_step4_summary_review(tfl_module, selected_table, context)
    else:
        st.error(f"未知的生成阶段: {generation_stage}")
        if st.button("重置到开始"):
            context['generation_stage'] = 'start'
            tfl_module.save_progress('generation', context)
            st.rerun()
    
    # 返回按钮
    st.divider()
    if st.button("⬅️ 返回表格选择"):
        # 清理当前表格的生成状态
        for key in ['selected_table', 'generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
            context.pop(key, None)
        context['stage'] = 'table_selection'
        tfl_module.save_progress('table_selection', context)
        st.rerun()

    if show_all_steps:
        if st.button("结束步骤展示，返回结果页", key="tfl_stop_show_all_steps_from_generation"):
            context['stage'] = 'completed'
            context['show_all_steps'] = False
            for key in ['selected_table', 'generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
                context.pop(key, None)
            tfl_module.save_progress('completed', context)
            st.rerun()

def generate_single_tfl(tfl_module: TflModule, tfl_spec: dict, context: dict):
    """生成单个TFL"""
    with st.spinner(f"正在生成 {tfl_spec['title']}..."):
        try:
            # 重建ADaM数据集
            adam_datasets = {}
            for name, data_dict in context['adam_datasets'].items():
                adam_datasets[name] = pd.DataFrame(data_dict)
            
            # 获取项目级RAG系统
            rag_system = get_project_rag_system(tfl_module.project_id)
            
            # 使用TFL生成器
            generator = TFLGeneratorV2(rag_system, adam_datasets)
            table_name = tfl_spec.get('title') or tfl_spec.get('id') or "unknown_table"
            image_paths = tfl_spec.get('image_paths', [])
            result = generator.generate_tfl_from_images(table_name, image_paths)
            
            # 构建执行结果
            execution_result = {
                'success': bool(result) and not result.get('error') and bool(result.get('html_content')),
                'table_name': table_name,
                'title': table_name,
                'html_content': result.get('html_content', ''),
                'summary': result.get('summary', ''),
                'error': result.get('error') if isinstance(result, dict) else "生成失败"
            }
            
            if execution_result['success']:
                # 保存结果
                context.setdefault('generated_tfls', {})
                context['generated_tfls'][table_name] = execution_result
                tfl_module.save_progress('generation', context)
                
                st.success(f"{table_name} 生成成功")
                show_tfl_result(execution_result)
                st.rerun()
            else:
                st.error(f"生成失败: {execution_result.get('error', 'Unknown error')}")
                
        except Exception as e:
            st.error(f"生成失败: {e}")

def show_tfl_result(result: dict):
    """显示TFL结果"""
    if 'html_content' in result:
        st.components.v1.html(result['html_content'], height=400, scrolling=True)
        
        # 显示摘要
        if result.get('summary'):
            st.write("**表格摘要**:")
            st.write(result['summary'])
        
        # 下载选项
        st.download_button(
            "下载HTML",
            result['html_content'],
            f"{result.get('table_name', 'table')}.html",
            "text/html"
        )

def show_tfl_results_interface(tfl_module: TflModule):
    """显示TFL结果界面"""
    st.header("TFL生成完成")
    
    context = tfl_module.load_progress()
    generated_tfls = context.get('generated_tfls', {})
    
    if not generated_tfls:
        st.warning("未找到生成的TFL")
        return
    
    st.success(f"已成功生成 {len(generated_tfls)} 个TFL")
    show_true_generation_actions(tfl_module, context)
    
    # 显示所有TFL结果
    for table_name, result in generated_tfls.items():
        with st.expander(f"{table_name}"):
            show_tfl_result(result)
    
    if st.button("进入CSR报告生成模块", type="primary"):
        st.session_state.current_page = 'csr'
        st.rerun()


def show_true_generation_actions(tfl_module: TflModule, context: dict):
    """完成页进入真实生成流程（非回看）"""
    st.divider()
    st.subheader("真实步骤展示")
    st.caption("可回到表格选择或直接进入4步生成流程，演示真实点击路径。")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("从表格选择开始展示", type="primary", key="tfl_restart_from_selection_btn"):
            context['stage'] = 'table_selection'
            context['show_all_steps'] = True
            for key in ['selected_table', 'generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
                context.pop(key, None)
            tfl_module.save_progress('table_selection', context)
            st.rerun()
    with col2:
        if st.button("直接进入4步流程展示", key="tfl_restart_from_generation_btn"):
            table_mapping = context.get('table_mapping', {})
            table_names = list(table_mapping.keys())
            if not table_names:
                st.error("当前缺少 table_mapping，无法进入步骤流程。")
                return
            context['stage'] = 'generation'
            context['show_all_steps'] = True
            context['selected_table'] = context.get('selected_table') or table_names[0]
            for key in ['generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
                context.pop(key, None)
            context['generation_stage'] = 'start'
            tfl_module.save_progress('generation', context)
            st.rerun()

def show_generated_tfl_result(tfl_module: TflModule, selected_table: str, result: dict, context: dict):
    """显示已生成的TFL结果（包含模板）"""
    st.success("该表格已生成")
    
    # 创建标签页
    tab1, tab2, tab3 = st.tabs(["生成结果", "原始模板", "详细信息"])
    
    with tab1:
        st.subheader("生成的表格")
        st.components.v1.html(result['html_content'], height=600, scrolling=True)
        
        if result.get('summary'):
            st.subheader("表格摘要")
            st.write(result['summary'])
    
    with tab2:
        st.subheader("原始表格模板")
        image_paths = result.get('image_paths', [])
        if image_paths:
            for i, image_path in enumerate(image_paths):
                if os.path.exists(image_path):
                    st.image(image_path, caption=f"模板页面 {i+1}", use_container_width=True)
        else:
            st.info("原始模板图片不可用")
    
    with tab3:
        st.subheader("表格结构信息")
        if result.get('table_structure'):
            st.json(result['table_structure'])
        else:
            st.info("结构信息不可用")
    
    # 操作按钮
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "下载HTML",
            result['html_content'],
            f"{selected_table}.html",
            "text/html"
        )
    
    with col2:
        if st.button("重新生成", type="secondary"):
            del context['generated_tfls'][selected_table]
            tfl_module.save_progress('generation', context)
            st.rerun()
    
    with col3:
        if st.button("返回表格选择"):
            context['stage'] = 'table_selection'
            context.pop('selected_table', None)
            tfl_module.save_progress('table_selection', context)
            st.rerun()
def show_step1_template_preview(tfl_module: TflModule, selected_table: str, context: dict):
    """步骤1：展示原始表格模板"""
    st.subheader("步骤 1/4: 表格模板预览")
    
    parser = TFLShellParserV2(tfl_module.project_id)
    image_paths = _recover_table_images_if_possible(tfl_module, context, selected_table)
    
    if not image_paths:
        st.warning("未找到表格图片，已尝试自动恢复失败。")
        st.caption("你可以直接继续实时解析（无模板图），或复用该表历史真实结果。")

        generated_result = context.get('generated_tfls', {}).get(selected_table, {})
        recovered_structure = context.get('table_structure') or {}
        if not recovered_structure:
            final_result = context.get('final_result', {})
            if isinstance(final_result, dict):
                recovered_structure = final_result.get('table_structure') or {}
        if isinstance(generated_result, dict):
            if not recovered_structure:
                recovered_structure = generated_result.get('table_structure') or {}
            if not recovered_structure:
                recovered_structure = _derive_structure_from_html(generated_result.get('html_content', ''))

        col1, col2, col3 = st.columns(3)
        with col1:
            if recovered_structure:
                if st.button("使用历史真实结果继续", type="primary", key=f"use_real_structure_{selected_table}"):
                    context['table_structure'] = recovered_structure
                    context['local_only_tfl'] = True
                    context['generation_stage'] = 'structure_analysis'
                    context['image_paths'] = []
                    tfl_module.save_progress('generation', context)
                    st.rerun()
            else:
                st.button("使用历史真实结果继续", disabled=True, key=f"use_real_structure_disabled_{selected_table}")

        with col2:
            if st.button("继续实时解析（无模板图）", key=f"continue_no_template_{selected_table}"):
                context.pop('table_structure', None)
                context['local_only_tfl'] = True
                context['generation_stage'] = 'structure_analysis'
                context['image_paths'] = []
                tfl_module.save_progress('generation', context)
                st.rerun()

        with col3:
            if st.button("返回表格选择", key=f"back_to_selection_from_no_image_{selected_table}"):
                context['stage'] = 'table_selection'
                context.pop('selected_table', None)
                tfl_module.save_progress('table_selection', context)
                st.rerun()

        if not recovered_structure:
            st.info("当前无可复用历史结构，可直接点击“继续实时解析（无模板图）”。")
        return
    
    st.info("请确认以下表格模板是否正确：")
    
    for i, image_path in enumerate(image_paths):
        st.image(image_path, caption=f"页面 {i+1}", use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("确认模板，开始分析", type="primary"):
            if _use_local_only_tfl(context):
                context['local_only_tfl'] = True
            context['generation_stage'] = 'structure_analysis'
            context['image_paths'] = image_paths
            tfl_module.save_progress('generation', context)
            st.rerun()
    
    with col2:
        if st.button("返回重新选择"):
            context['stage'] = 'table_selection'
            context.pop('selected_table', None)
            tfl_module.save_progress('table_selection', context)
            st.rerun()

def show_step2_structure_analysis(tfl_module: TflModule, selected_table: str, context: dict):
    """步骤2：表格结构分析"""
    st.subheader("步骤 2/4: 表格结构分析")
    
    if 'table_structure' in context:
        st.success("表格结构分析完成")
        st.json(context['table_structure'])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("确认结构，生成代码", type="primary"):
                context['generation_stage'] = 'code_generation'
                tfl_module.save_progress('generation', context)
                st.rerun()
        
        with col2:
            if st.button("重新分析结构"):
                context.pop('table_structure', None)
                tfl_module.save_progress('generation', context)
                st.rerun()
        
        with col3:
            if st.button("返回上一步"):
                context['generation_stage'] = 'start'
                tfl_module.save_progress('generation', context)
                st.rerun()
    else:
        if _use_local_only_tfl(context):
            context['local_only_tfl'] = True
            context['table_structure'] = _build_local_table_structure(selected_table, context)
            context['sap_context'] = context.get('sap_context', '')
            tfl_module.save_progress('generation', context)
            st.success("本地模式：已生成可执行表结构。")
            st.rerun()
            return

        st.info("正在分析表格结构...")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            adam_datasets = {name: pd.DataFrame(data_dict) for name, data_dict in context['adam_datasets'].items()}
            
            rag_system = get_project_rag_system(tfl_module.project_id)
            if not os.path.exists(rag_system.index_path) and context.get('sap_path'):
                rag_system.build_index(context['sap_path'])
            progress_bar.progress(25)
            status_text.text("正在初始化生成器...")
            
            generator = TFLGeneratorV2(rag_system, adam_datasets)
            progress_bar.progress(50)
            status_text.text("正在分析表格结构...")
            
            from src.utils.vl_handler import VLModelHandler
            sap_context = generator._get_sap_context(selected_table)
            vl_handler = VLModelHandler(adam_datasets, sap_context)
            
            image_paths = context.get('image_paths', [])
            table_structure = vl_handler.analyze_table_structure(image_paths)
            
            progress_bar.progress(100)
            status_text.text("分析完成！")
            
            if "error" in table_structure:
                st.error(f"结构分析失败: {table_structure['error']}")
                return
            
            context['table_structure'] = table_structure
            context['sap_context'] = sap_context
            tfl_module.save_progress('generation', context)
            st.rerun()
            
        except Exception as e:
            st.error(f"分析失败: {e}")

def show_step3_code_review(tfl_module: TflModule, selected_table: str, context: dict):
    """步骤3：代码审核"""
    st.subheader("步骤 3/4: 统计代码生成与审核")
    
    if 'generated_code' in context:
        st.success("统计代码已生成")
        st.code(context['generated_code'], language='python')
        
        edited_code = st.text_area(
            "您可以修改统计代码：",
            value=context['generated_code'],
            height=300,
            help="请确保函数名为 calculate_table_stats(adam_datasets)"
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("执行代码", type="primary"):
                context['generated_code'] = edited_code
                context['generation_stage'] = 'code_execution'
                tfl_module.save_progress('generation', context)
                st.rerun()
        
        with col2:
            if st.button("重新生成代码"):
                context.pop('generated_code', None)
                tfl_module.save_progress('generation', context)
                st.rerun()
        
        with col3:
            if st.button("返回上一步"):
                context['generation_stage'] = 'structure_analysis'
                tfl_module.save_progress('generation', context)
                st.rerun()
    else:
        if _use_local_only_tfl(context):
            context['local_only_tfl'] = True
            context['generated_code'] = _local_calc_code()
            tfl_module.save_progress('generation', context)
            st.success("本地模式：已生成统计代码。")
            st.rerun()
            return

        st.info("正在生成统计代码...")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            adam_datasets = {name: pd.DataFrame(data_dict) for name, data_dict in context['adam_datasets'].items()}
            
            progress_bar.progress(25)
            status_text.text("正在分析数据需求...")
            
            from src.utils.smart_stats_calculator import SmartStatsCalculator
            sap_context = context.get('sap_context', '')
            stats_calc = SmartStatsCalculator(adam_datasets, sap_context)
            
            progress_bar.progress(50)
            status_text.text("正在生成统计代码...")
            
            table_structure = context.get('table_structure', {})
            calc_code = stats_calc.generate_calculation_code(table_structure)
            
            progress_bar.progress(100)
            status_text.text("代码生成完成！")
            
            context['generated_code'] = calc_code
            tfl_module.save_progress('generation', context)
            st.rerun()
            
        except Exception as e:
            st.error(f"代码生成失败: {e}")

def show_step4_summary_review(tfl_module: TflModule, selected_table: str, context: dict):
    """步骤4：摘要审核"""
    st.subheader("步骤 4/4: 表格生成与摘要审核")
    
    # 检查是否已有最终结果
    if 'final_result' in context and context.get('generation_stage') == 'summary_review':
        result = context['final_result']
        
        st.success("✅ 表格生成完成")
        
        st.subheader("生成的表格")
        st.components.v1.html(result['html_content'], height=600, scrolling=True)
        
        st.subheader("表格摘要")
        current_summary = result.get('summary', '')
        
        edited_summary = st.text_area(
            "您可以修改表格摘要：",
            value=current_summary,
            height=150,
            help="摘要将用于CSR报告生成"
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("确认完成", type="primary"):
                result['summary'] = edited_summary
                context['generated_tfls'] = context.get('generated_tfls', {})
                context['generated_tfls'][selected_table] = result
                
                for key in ['generation_stage', 'table_structure', 'generated_code', 'final_result', 'sap_context', 'image_paths']:
                    context.pop(key, None)

                table_mapping = context.get('table_mapping', {})
                generated_tfls = context.get('generated_tfls', {})
                all_done = bool(table_mapping) and all(name in generated_tfls for name in table_mapping.keys())

                if all_done:
                    context['stage'] = 'completed'
                    tfl_module.save_progress('completed', context)
                    st.success("全部TFL已生成完成。")
                else:
                    context['stage'] = 'table_selection'
                    tfl_module.save_progress('table_selection', context)
                    st.success("表格生成完成！请继续生成下一张表。")
                st.rerun()
        
        with col2:
            if st.button("重新生成表格"):
                context['generation_stage'] = 'code_execution'
                context.pop('final_result', None)
                tfl_module.save_progress('generation', context)
                st.rerun()
        
        with col3:
            if st.button("返回上一步"):
                context['generation_stage'] = 'code_generation'
                context.pop('final_result', None)
                tfl_module.save_progress('generation', context)
                st.rerun()
    
    # 执行代码生成表格
    elif context.get('generation_stage') == 'code_execution':
        if _use_local_only_tfl(context):
            context['local_only_tfl'] = True
            try:
                adam_datasets = {name: pd.DataFrame(data_dict) for name, data_dict in context['adam_datasets'].items()}
                from src.utils.smart_stats_calculator import SmartStatsCalculator
                stats_calc = SmartStatsCalculator(adam_datasets, context.get('sap_context', ''))
                calc_code = context.get('generated_code') or _local_calc_code()
                calculated_stats = stats_calc.execute_calculation(calc_code)
                final_result = {
                    'table_name': selected_table,
                    'html_content': _build_local_html_from_stats(selected_table, calculated_stats),
                    'summary': _build_local_summary_from_stats(selected_table, calculated_stats),
                    'image_paths': context.get('image_paths', []),
                    'table_structure': context.get('table_structure', {}),
                    'raw_response': 'LOCAL_ONLY_MODE',
                    'calculation_stats': calculated_stats,
                    'stats_warnings': calculated_stats.get('_warnings', []) if isinstance(calculated_stats, dict) else [],
                }
                context['final_result'] = final_result
                context['generation_stage'] = 'summary_review'
                tfl_module.save_progress('generation', context)
                st.success("本地模式：表格已生成。")
                st.rerun()
            except Exception as e:
                st.error(f"本地模式执行失败: {e}")
            return

        st.info("⏳ 正在执行统计代码并生成表格...")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        error_container = st.empty()
        
        try:
            # 重建ADaM数据集
            status_text.text("正在加载数据...")
            adam_datasets = {name: pd.DataFrame(data_dict) for name, data_dict in context['adam_datasets'].items()}
            progress_bar.progress(20)
            
            # 执行统计计算
            status_text.text("正在执行统计计算...")
            from src.utils.smart_stats_calculator import SmartStatsCalculator
            sap_context = context.get('sap_context', '')
            stats_calc = SmartStatsCalculator(adam_datasets, sap_context)
            
            calc_code = context.get('generated_code', '')
            calculated_stats = stats_calc.execute_calculation(calc_code)
            progress_bar.progress(40)
            calc_warnings = []
            if isinstance(calculated_stats, dict):
                warnings = calculated_stats.get('_warnings', [])
                if isinstance(warnings, list):
                    calc_warnings = [str(x) for x in warnings if str(x).strip()]
            
            # 准备VL处理器
            status_text.text("正在准备表格填充...")
            from src.utils.vl_handler import VLModelHandler
            vl_handler = VLModelHandler(adam_datasets, sap_context)
            progress_bar.progress(60)
            
            # 生成填充后的表格
            status_text.text("正在生成最终表格（这可能需要1-2分钟）...")
            image_paths = context.get('image_paths', [])
            table_structure = context.get('table_structure', {})
            
            result = vl_handler.generate_filled_table(
                image_paths=image_paths,
                table_structure=table_structure,
                precomputed_stats=calculated_stats,
            )
            progress_bar.progress(90)
            
            # 验证结果
            if not result or not result.get('html_content'):
                raise Exception("VL模型未返回有效的表格内容")
            
            status_text.text("正在保存结果...")
            
            # 构建最终结果
            final_result = {
                'table_name': selected_table,
                'html_content': result.get('html_content', '<p>表格生成失败</p>'),
                'summary': result.get('summary', '未生成摘要'),
                'image_paths': image_paths,
                'table_structure': table_structure,
                'raw_response': result.get('raw_response', ''),
                'calculation_stats': calculated_stats,
                'stats_warnings': result.get('stats_warnings', calc_warnings),
            }
            
            # 保存结果并更新状态
            context['final_result'] = final_result
            context['generation_stage'] = 'summary_review'
            tfl_module.save_progress('generation', context)

            # 执行后将统计告警可视化，便于人工审阅。
            final_warnings = final_result.get('stats_warnings', [])
            if final_warnings:
                st.warning("统计计算存在告警，建议在摘要确认前检查：\n\n- " + "\n- ".join(final_warnings[:10]))
            
            progress_bar.progress(100)
            status_text.text("✅ 表格生成完成！")
            
            # 强制刷新界面
            import time
            time.sleep(0.5)
            st.rerun()
            
        except Exception as e:
            import traceback
            error_msg = f"执行失败: {str(e)}\n\n详细错误:\n{traceback.format_exc()}"
            error_container.error(error_msg)
            print(f"\n=== TFL生成错误 ===")
            print(error_msg)
            print("=== 错误结束 ===")
            
            # 回退到代码生成阶段
            if st.button("返回修改代码"):
                context['generation_stage'] = 'code_generation'
                context.pop('final_result', None)
                tfl_module.save_progress('generation', context)
                st.rerun()
def show_data_source_selection(tfl_module: TflModule):
    """显示数据源选择界面"""
    st.header("选择数据源")
    st.info("TFL生成需要ADaM数据集，请选择数据来源：")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("从SDTM转换")
        st.write("使用SDTM数据通过规则转换生成ADaM数据集")
        if st.button("前往SDTM到ADaM转换模块", type="primary"):
            st.session_state.current_page = 'adam'
            st.rerun()
    
    with col2:
        st.subheader("上传ADaM数据")
        st.write("直接上传已准备好的ADaM数据集")
        if st.button("上传ADaM数据", type="primary", key="upload_adam_btn"):
            context = {
                'stage': 'adam_upload',
                'data_source_type': 'adam_upload'
            }
            tfl_module.save_progress('adam_upload', context)
            st.rerun()

def show_adam_upload_interface(tfl_module: TflModule):
    """显示ADaM数据上传界面"""
    st.header("上传ADaM数据")
    
    # 1. 上传ADaM数据集
    st.subheader("1. 上传ADaM数据集")
    adam_files = st.file_uploader(
        "选择ADaM数据集文件",
        type=['csv', 'sas7bdat'],
        accept_multiple_files=True,
        help="支持CSV和SAS7BDAT格式"
    )
    
    # 2. 上传SAP文档
    st.subheader("2. 上传SAP文档")
    sap_file = st.file_uploader(
        "选择SAP文档",
        type=['pdf'],
        help="统计分析计划文档，用于提供分析上下文"
    )
    
    # 3. 上传TFL Shell
    st.subheader("3. 上传TFL Shell")
    shell_file = st.file_uploader(
        "选择TFL Shell文档",
        type=['pdf'],
        help="包含表格模板的TFL Shell PDF文件"
    )
    
    # 处理上传
    if adam_files and sap_file and shell_file:
        st.success(f"已选择 {len(adam_files)} 个ADaM文件、SAP文档和TFL Shell")
        
        if st.button("处理上传文件", type="primary"):
            with st.spinner("正在处理上传的文件..."):
                try:
                    process_uploaded_adam_data(tfl_module, adam_files, sap_file, shell_file)
                    st.success("文件处理完成！")
                    st.rerun()
                except Exception as e:
                    st.error(f"文件处理失败: {e}")
    
    # 返回按钮
    if st.button("返回数据源选择"):
        context = tfl_module.load_progress()
        context['stage'] = 'upload'
        tfl_module.save_progress('upload', context)
        st.rerun()

def process_uploaded_adam_data(tfl_module: TflModule, adam_files, sap_file, shell_file):
    """处理上传的ADaM数据"""
    # 1. 处理ADaM数据集
    adam_datasets = {}
    for file in adam_files:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith('.sas7bdat'):
            df = pd.read_sas(file)
        
        dataset_name = file.name.split('.')[0].upper()
        adam_datasets[dataset_name] = df
    
    # 2. 保存ADaM数据集
    tfl_module.dm.save_datasets(adam_datasets)
    
    # 3. 保存SAP文档并构建RAG索引
    upload_dir = f"data/projects/{tfl_module.project_id}/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    
    sap_path = os.path.join(upload_dir, "sap.pdf")
    with open(sap_path, "wb") as f:
        f.write(sap_file.getbuffer())
    
    # 构建RAG索引
    rag_system = get_project_rag_system(tfl_module.project_id)
    rag_system.build_index(sap_path)
    
    # 4. 处理TFL Shell
    shell_path = os.path.join(upload_dir, "shell.pdf")
    with open(shell_path, "wb") as f:
        f.write(shell_file.getbuffer())
    
    parser = TFLShellParserV2(tfl_module.project_id)
    table_mapping = parser.parse_and_convert(shell_path)
    
    # 5. 保存上下文
    stage = 'table_selection'
    context = {
        'stage': stage,
        'data_source_type': 'adam_upload',
        'table_mapping': table_mapping,
        'adam_datasets': {k: v.to_dict() for k, v in adam_datasets.items()},
        'sap_path': sap_path,
        'tfl_pdf_path': shell_path
    }
    if not table_mapping:
        context['table_mapping'] = _recover_table_mapping_without_manual(tfl_module, context)
    tfl_module.save_progress('table_selection', context)


def show_manual_add_interface(tfl_module: TflModule):
    """显示手动添加表格界面"""
    st.header("手动添加表格")
    
    context = tfl_module.load_progress()
    table_mapping = context.get('table_mapping', {})
    
    st.info("PDF文件已转换为图片，请手动指定表格信息")
    
    # 获取PDF总页数
    parser = TFLShellParserV2(tfl_module.project_id)
    images_dir = parser.images_dir
    total_pages = len([f for f in os.listdir(images_dir) if f.endswith('.png')])
    
    st.write(f"PDF总页数: {total_pages}")
    
    # 表单：添加新表格
    with st.form("add_table_form"):
        st.subheader("添加新表格")
        
        table_name = st.text_input(
            "表格名称",
            placeholder="例如: 表14.1.1 人口统计学特征",
            help="输入完整的表格名称"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            start_page = st.number_input(
                "起始页码",
                min_value=1,
                max_value=total_pages,
                value=1,
                help="表格开始的页码"
            )
        
        with col2:
            end_page = st.number_input(
                "结束页码（可选）",
                min_value=1,
                max_value=total_pages,
                value=start_page,
                help="如果表格跨多页，指定结束页码"
            )
        
        submitted = st.form_submit_button("添加表格", type="primary")
        
        if submitted:
            if not table_name:
                st.error("请输入表格名称")
            elif start_page > end_page:
                st.error("起始页码不能大于结束页码")
            else:
                # 添加表格
                table_mapping = parser.manual_add_table(table_name, start_page, end_page)
                context['table_mapping'] = table_mapping
                tfl_module.save_progress('manual_add', context)
                st.success(f"成功添加表格: {table_name}")
                st.rerun()
    
    # 显示已添加的表格
    if table_mapping:
        st.divider()
        st.subheader(f"已添加的表格 ({len(table_mapping)})")
        
        for table_name, pages in table_mapping.items():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"**{table_name}** - 页码: {pages[0]}-{pages[-1]}")
            with col2:
                if st.button("删除", key=f"del_{table_name}"):
                    del table_mapping[table_name]
                    parser._save_metadata(table_mapping)
                    context['table_mapping'] = table_mapping
                    tfl_module.save_progress('manual_add', context)
                    st.rerun()
    
    # 操作按钮
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        if table_mapping and st.button("完成，进入表格选择", type="primary"):
            context['stage'] = 'table_selection'
            tfl_module.save_progress('table_selection', context)
            st.rerun()
    
    with col2:
        if st.button("返回上传界面"):
            context['stage'] = 'upload'
            tfl_module.save_progress('upload', context)
            st.rerun()
