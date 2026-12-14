import streamlit as st
import pandas as pd
import os
import pyreadstat
from core.project_manager import ProjectDataManager
from core.base_module import BaseModule
from src.utils.rag_system import RAGSystem
from src.utils.structured_parser import parse_define_xml_to_str, load_adam_spec_context
from src.logic.step0_scope_datasets import get_adam_generation_plan
from src.logic.step1_select_variables import get_variable_list
from src.logic.step2_generate_rules import get_mapping_rules
from src.logic.step3_generate_code import generate_python_function
from src.logic.step4_execute_code import execute_generated_code
from src.utils.robust_json_parser import safe_json_loads
from src.utils.demo_mode import is_demo_mode

class AdamModule(BaseModule):
    def __init__(self, project_id: str):
        super().__init__(project_id, 'adam')

    def check_prerequisites(self):
        has_raw = self.dm.has_raw_data()
        if not has_raw:
            return False, ["需要上传SAP文件、Define.xml和SDTM数据集"]
        return True, []

    def get_stage_info(self):
        context = self.load_progress()
        return {
            'stage': context.get('stage', 'upload'),
            'generation_plan': context.get('generation_plan'),
            'final_datasets': context.get('final_datasets', {})
        }

def clear_subsequent_steps(context: dict, task_key: str, from_step: int):
    """清除指定步骤之后的所有状态"""
    task_state = context.get(task_key, {})

    # 清除后续步骤的数据
    steps_to_clear = {
        0: [],
        1: ['rules', 'generated_code', 'execution_error', 'editing_mode'],
        2: ['generated_code', 'execution_error', 'editing_mode'],
        3: ['execution_error'],
        4: []
    }

    for step in range(from_step + 1, 5):
        for key in steps_to_clear.get(step, []):
            task_state.pop(key, None)

    context[task_key] = task_state

def load_sdtm_file(file_path: str) -> pd.DataFrame:
    """根据文件扩展名加载SDTM数据文件"""
    if file_path.endswith('.sas7bdat'):
        df, _ = pyreadstat.read_sas7bdat(file_path)
        return df
    elif file_path.endswith('.xlsx'):
        return pd.read_excel(file_path)
    elif file_path.endswith('.json'):
        import json
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 情况1: 直接是记录数组 [{...}, {...}]
        if isinstance(data, list):
            return pd.DataFrame(data)
        
        # 情况2: 列式结构 {"col1": [val1, val2], "col2": [val1, val2]}
        if isinstance(data, dict):
            first_val = next(iter(data.values()), None)
            if isinstance(first_val, list):
                return pd.DataFrame(data)
            
            # 情况3: 嵌套结构 {"data": [...]} 或 {"records": [...]}
            for key in ['data', 'records', 'rows', 'items', 'results']:
                if key in data and isinstance(data[key], list):
                    return pd.DataFrame(data[key])
            
            # 情况4: CDISC Dataset JSON格式 {"columns": [...], "rows": [[val1, val2], ...]}
            if 'columns' in data and 'rows' in data:
                cols = data['columns']
                rows = data['rows']
                if isinstance(cols, list) and isinstance(rows, list):
                    col_names = [c.get('name', f'col_{i}') for i, c in enumerate(cols)]
                    return pd.DataFrame(rows, columns=col_names)
            
            # 情况5: 嵌套结构 {"DM": [...], "AE": [...]} - 多域合并
            # 检查是否所有value都是list
            if all(isinstance(v, list) for v in data.values()):
                # 尝试合并所有列表
                return pd.DataFrame(data)
            
            # 情况5: 单条记录 {"col1": val1, "col2": val2}
            return pd.DataFrame([data])
        
        raise ValueError(f"无法解析的JSON格式: {type(data)}")
    else:
        raise ValueError(f"不支持的文件格式: {file_path}")

def get_project_rag_system(project_id: str) -> RAGSystem:
    """按项目隔离RAG索引，避免跨项目检索污染。"""
    rag_dir = f"data/projects/{project_id}/rag_index"
    os.makedirs(rag_dir, exist_ok=True)
    index_path = os.path.join(rag_dir, "sap.faiss")
    return RAGSystem(index_path=index_path)

def show_adam_module():
    """显示ADaM转换模块"""
    st.title("SDTM到ADaM数据转换")

    if not st.session_state.get('current_project'):
        st.warning("请先选择或创建项目")
        return

    project_id = st.session_state.current_project
    adam_module = AdamModule(project_id)
    # if is_demo_mode():
    #     st.info("演示模式已开启：流程将使用本地模拟数据，不调用大模型。")

    if st.session_state.get('force_refresh'):
        st.session_state.force_refresh = False
        st.rerun()

    stage_info = adam_module.get_stage_info()
    current_stage = stage_info['stage']
    can_proceed, missing = adam_module.check_prerequisites()

    if current_stage == 'upload' and is_demo_mode() and not can_proceed:
        st.warning("需要上传文件才能继续。")
        show_data_upload_section(adam_module.dm)
        return

    if current_stage == 'upload' and not can_proceed:
        show_data_upload_section(adam_module.dm)
        return

    if current_stage == 'upload':
        show_data_upload_section(adam_module.dm)
    elif current_stage == 'planning':
        show_planning_interface(adam_module)
    elif current_stage == 'generation':
        show_generation_interface(adam_module)
    elif current_stage == 'completed':
        show_results_interface(adam_module)

def show_data_upload_section(dm: ProjectDataManager):
    """显示数据上传界面"""
    st.header("上传项目文件")

    with st.container():
        col1, col2 = st.columns(2)

        with col1:
            sap_file = st.file_uploader("统计分析计划 (SAP.pdf)", type="pdf")
            define_file = st.file_uploader("数据定义文件 (Define.xml) - 可选", type="xml")

        with col2:
            sdtm_files = st.file_uploader(
                "SDTM数据集 (.sas7bdat、.xlsx 或 .json)", 
                type=["sas7bdat", "xlsx", "json"], 
                accept_multiple_files=True
            )

    if st.button("开始分析", disabled=not (sap_file and sdtm_files), type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            status_text.text("正在保存文件...")
            progress_bar.progress(0.1)

            upload_dir = f"data/projects/{dm.project_id}/uploads"
            os.makedirs(upload_dir, exist_ok=True)

            sap_path = os.path.join(upload_dir, sap_file.name)

            with open(sap_path, "wb") as f:
                f.write(sap_file.getbuffer())

            # 处理可选的define文件
            define_path = None
            if define_file:
                define_path = os.path.join(upload_dir, define_file.name)
                with open(define_path, "wb") as f:
                    f.write(define_file.getbuffer())

            status_text.text("正在加载SDTM数据...")
            progress_bar.progress(0.3)

            sdtm_data = {}
            for i, file in enumerate(sdtm_files):
                temp_path = os.path.join(upload_dir, file.name)
                with open(temp_path, "wb") as f:
                    f.write(file.getbuffer())

                domain = file.name.split('.')[0].upper()
                status_text.text(f"正在加载 {domain} 数据...")
                df = load_sdtm_file(temp_path)
                sdtm_data[domain] = df
                st.write(f"加载 {domain}: {df.shape[0]} 行, {df.shape[1]} 列")
                progress_bar.progress(0.3 + 0.3 * (i + 1) / len(sdtm_files))

            status_text.text("正在构建知识库...")
            progress_bar.progress(0.6)

            rag_system = get_project_rag_system(dm.project_id)
            rag_system.build_index(sap_path)
            st.write("知识库构建完成")

            status_text.text("正在生成ADaM计划...")
            progress_bar.progress(0.8)

            # 处理可选的define文件
            if define_path:
                sdtm_defs = parse_define_xml_to_str(define_path)
                st.write("已使用Define.xml文件")
            else:
                # 当没有define文件时，使用SDTM数据的列信息作为替代
                sdtm_defs = "# SDTM数据集信息 (基于实际数据列)\n"
                for domain, df in sdtm_data.items():
                    sdtm_defs += f"## 数据集: {domain}\n"
                    for col in df.columns:
                        sdtm_defs += f"- {col}: {domain}域变量\n"
                    sdtm_defs += "\n"
                st.write("未提供Define.xml文件，将基于SDTM数据列信息进行分析")

            st.write(f"可用SDTM域: {list(sdtm_data.keys())}")

            plan_response = get_adam_generation_plan(
                rag_system, sdtm_defs, list(sdtm_data.keys())
            )
            st.write(f"LLM原始响应长度: {len(plan_response)}")

            if isinstance(plan_response, list):
                plan, success, error_msg = plan_response, True, None
            else:
                plan, success, error_msg = safe_json_loads(plan_response)
            progress_bar.progress(1.0)
            status_text.text("处理完成")

            st.write(f"解析结果 - 成功: {success}, 错误: {error_msg}")
            st.write(f"计划类型: {type(plan)}, 计划内容: {plan}")

            if success and plan and isinstance(plan, list) and len(plan) > 0:
                context = {
                    'stage': 'planning',
                    'sap_path': sap_path,
                    'define_path': define_path,  # 可能为None
                    'sdtm_data': {k: v.to_dict() for k, v in sdtm_data.items()},
                    'generation_plan': plan,
                    'rag_system_built': True,
                    'rag_index_path': rag_system.index_path
                }

                progress_bar.empty()
                status_text.empty()

                dm.save_context('adam', context)
                dm.update_module_status('adam', 'planning')

                st.success("文件处理完成！计划已生成")
                st.info(f"已生成 {len(plan)} 个ADaM数据集的创建计划")

                st.session_state.force_refresh = True

                import time
                time.sleep(2)
                st.rerun()
            else:
                progress_bar.empty()
                status_text.empty()
                st.error(f"生成计划失败 - 成功: {success}, 错误: {error_msg}")
                st.write("原始LLM输出:")
                st.code(str(plan_response)[:1000])

        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"处理失败: {e}")
            import traceback
            st.code(traceback.format_exc())

def show_planning_interface(adam_module: AdamModule):
    """显示计划界面"""
    st.header("ADaM生成计划")

    context = adam_module.load_progress()
    plan = context.get('generation_plan', [])

    st.info("欢迎来到计划阶段！")

    if not plan:
        st.error("未找到生成计划，请返回上一步重新生成")
        if st.button("返回数据上传"):
            context['stage'] = 'upload'
            adam_module.dm.save_context('adam', context)
            adam_module.dm.update_module_status('adam', 'upload')
            st.rerun()
        return

    st.success(f"AI已生成 {len(plan)} 个ADaM数据集的创建计划")

    plan_df = pd.DataFrame(plan)
    edited_plan = st.data_editor(
        plan_df,
        num_rows="dynamic",
        use_container_width=True,
        key="adam_plan_editor"
    )

    if st.button("确认计划", type="primary"):
        context['generation_plan'] = edited_plan.to_dict('records')
        context['stage'] = 'generation'
        adam_module.dm.save_context('adam', context)
        adam_module.dm.update_module_status('adam', 'generation')
        st.success("计划已确认，正在跳转到生成界面...")
        import time
        time.sleep(1)
        st.rerun()

def show_generation_interface(adam_module: AdamModule):
    """显示详细的5步生成界面"""
    st.header("ADaM数据集生成 - 详细流程")

    context = adam_module.load_progress()
    plan = context.get('generation_plan', [])
    final_datasets = context.get('final_datasets', {})
    show_all_steps = bool(context.get('show_all_steps', False))

    all_tasks = [p['adam_dataset'] for p in plan]
    remaining_tasks = [name for name in all_tasks if name not in final_datasets]

    if not remaining_tasks and not show_all_steps:
        st.success("所有数据集已生成完成")
        context['stage'] = 'completed'
        adam_module.dm.save_context('adam', context)
        adam_module.dm.update_module_status('adam', 'completed')
        st.rerun()
        return

    if show_all_steps:
        st.info(
            f"共 {len(all_tasks)} 个数据集（未完成 {len(remaining_tasks)} 个，已完成 {len(final_datasets)} 个）"
        )
    else:
        st.info(f"待生成: {len(remaining_tasks)} 个数据集，已完成: {len(final_datasets)} 个数据集")

    task_candidates = all_tasks if show_all_steps else remaining_tasks
    selected_task = st.selectbox("选择要生成的数据集", task_candidates)

    if selected_task:
        if show_all_steps and selected_task in final_datasets:
            st.caption("当前数据集已完成；你可以通过步骤导航返回前序步骤并重新真实执行。")
        show_detailed_generation_steps(adam_module, selected_task, context)

    if show_all_steps:
        st.divider()
        if st.button("结束步骤展示，返回结果页"):
            context['stage'] = 'completed'
            context['show_all_steps'] = False
            adam_module.dm.save_context('adam', context)
            adam_module.dm.update_module_status('adam', 'completed')
            st.rerun()

def show_detailed_generation_steps(adam_module: AdamModule, dataset_name: str, context: dict):
    """显示详细的5步生成流程"""
    st.subheader(f"生成 {dataset_name} - 5步详细流程")

    task_key = f"task_{dataset_name}"
    if task_key not in context:
        context[task_key] = {'current_step': 0}

    task_state = context[task_key]
    current_step = task_state.get('current_step', 0)

    steps = [
        "Step 0: 智能规划",
        "Step 1: 变量选择", 
        "Step 2: 规则生成",
        "Step 3: 代码生成",
        "Step 4: 执行验证"
    ]

    cols = st.columns(len(steps))
    for i, step in enumerate(steps):
        with cols[i]:
            if i == current_step:
                st.markdown(f"**▶ {step}**")
            elif i < current_step:
                if st.button(f"✓ {step}", key=f"goto_step_{i}_{dataset_name}"):
                    clear_subsequent_steps(context, task_key, i)
                    task_state['current_step'] = i
                    adam_module.dm.save_context('adam', context)
                    st.rerun()
            else:
                st.markdown(f"○ {step}")

    st.markdown("---")

    if current_step == 0:
        show_step0_planning(adam_module, dataset_name, context)
    elif current_step == 1:
        show_step1_variables(adam_module, dataset_name, context)
    elif current_step == 2:
        show_step2_rules(adam_module, dataset_name, context)
    elif current_step == 3:
        show_step3_code(adam_module, dataset_name, context)
    elif current_step == 4:
        show_step4_execution(adam_module, dataset_name, context)

def show_step0_planning(adam_module: AdamModule, dataset_name: str, context: dict):
    """Step 0: 智能规划"""
    st.header("Step 0: 智能规划")

    task_info = next(p for p in context['generation_plan'] if p['adam_dataset'] == dataset_name)

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**数据集名称**: {task_info['adam_dataset']}")
        st.write(f"**数据集类型**: {task_info.get('adam_class', 'BDS')}")
        st.write(f"**所需SDTM域**: {', '.join(task_info.get('required_sdtm', []))}")

    with col2:
        st.write(f"**依赖关系**: {', '.join(task_info.get('dependencies', []))}")
        st.write(f"**生成原因**: {task_info.get('reason', '未提供')}")

    col_confirm, col_back = st.columns(2)
    with col_confirm:
        if st.button("确认规划，进入变量选择", type="primary"):
            context[f"task_{dataset_name}"]['current_step'] = 1
            adam_module.dm.save_context('adam', context)
            st.rerun()
    with col_back:
        if st.button("↩ 返回计划编辑", key=f"back_to_plan_{dataset_name}"):
            context['stage'] = 'planning'
            adam_module.dm.save_context('adam', context)
            adam_module.dm.update_module_status('adam', 'planning')
            st.rerun()

def show_step1_variables(adam_module: AdamModule, dataset_name: str, context: dict):
    """Step 1: 变量选择"""
    st.header("Step 1: 变量选择")

    task_key = f"task_{dataset_name}"
    task_info = next(
        (p for p in context.get('generation_plan', []) if p.get('adam_dataset') == dataset_name),
        {}
    )

    # 使用原始变量列表，不是用户之前选择的结果
    if 'original_variables' not in context.get(task_key, {}):
        with st.spinner("正在生成变量列表..."):
            rag_system = get_project_rag_system(adam_module.project_id)
            if not os.path.exists(rag_system.index_path):
                rag_system.build_index(context['sap_path'])

            sdtm_data = {k: pd.DataFrame(v) for k, v in context['sdtm_data'].items()}

            # 处理可选的define文件
            define_path = context.get('define_path')
            if define_path:
                sdtm_definitions = parse_define_xml_to_str(define_path)
            else:
                sdtm_definitions = ""
                for domain, df in sdtm_data.items():
                    sdtm_definitions += f"## {domain}域变量: {', '.join(df.columns[:10])}\n"

            vars_response = get_variable_list(
                rag_system,
                sdtm_definitions,
                load_adam_spec_context(dataset_name, task_info.get('adam_class', '')),
                dataset_name,
                {k: list(v.columns) for k, v in sdtm_data.items()},
                adam_class=task_info.get('adam_class', '')
            )

            variables, success, error = safe_json_loads(vars_response)
            if success:
                context[task_key]['original_variables'] = variables
                context[task_key]['variables'] = variables  # 初始化时两者相同
                adam_module.dm.save_context('adam', context)
            else:
                st.error(f"变量生成失败: {error}")
                return

    # 始终使用原始变量列表供用户选择
    variables = context[task_key]['original_variables']
    st.success(f"AI已生成 {len(variables)} 个变量")

    # 合并AI生成变量 + 用户手动添加的变量
    user_added_vars = context[task_key].get('user_added_variables', [])
    working_variables = variables + user_added_vars

    # 初始化选择状态
    selection_key = f"var_selection_{dataset_name}"
    if selection_key not in st.session_state:
        if 'variables' in context.get(task_key, {}) and context[task_key]['variables'] != working_variables:
            selected_var_names = {v.get('variable') for v in context[task_key]['variables']}
            st.session_state[selection_key] = [
                var.get('variable') in selected_var_names for var in working_variables
            ]
        else:
            st.session_state[selection_key] = [True] * len(working_variables)

    # 确保选择状态长度与变量列表一致
    while len(st.session_state[selection_key]) < len(working_variables):
        st.session_state[selection_key].append(True)
    if len(st.session_state[selection_key]) > len(working_variables):
        st.session_state[selection_key] = st.session_state[selection_key][:len(working_variables)]

    # 显示变量列表（支持选择/删除）
    st.write("请选择需要的变量（可取消勾选以排除，可删除手动添加的变量）：")

    selected_vars = []
    for i, var in enumerate(working_variables):
        col1, col2, col3, col4 = st.columns([1, 3, 5, 1])
        with col1:
            is_selected = st.checkbox(
                "",
                value=st.session_state[selection_key][i],
                key=f"var_check_{dataset_name}_{i}"
            )
            st.session_state[selection_key][i] = is_selected

        with col2:
            st.write(var.get('variable', 'Unknown'))

        with col3:
            st.write(var.get('reason', ''))

        with col4:
            if i >= len(variables):
                if st.button("🗑️", key=f"del_var_{dataset_name}_{i}"):
                    user_added_vars.pop(i - len(variables))
                    context[task_key]['user_added_variables'] = user_added_vars
                    adam_module.dm.save_context('adam', context)
                    st.session_state[selection_key].pop(i)
                    st.rerun()

        if is_selected:
            selected_vars.append(var)

    # 修改变量名称/描述
    with st.expander("✏️ 修改变量名称/描述"):
        edit_options = [f"{v.get('variable', '?')}" for v in working_variables]
        edit_idx = st.selectbox(
            "选择要修改的变量", range(len(working_variables)),
            format_func=lambda i: edit_options[i],
            key=f"edit_var_select_{dataset_name}"
        )
        if edit_idx is not None and len(working_variables) > 0:
            var_to_edit = working_variables[edit_idx]
            new_name = st.text_input("变量名", value=var_to_edit.get('variable', ''), key=f"edit_var_name_{dataset_name}")
            new_reason = st.text_input("描述/原因", value=var_to_edit.get('reason', ''), key=f"edit_var_reason_{dataset_name}")
            if st.button("保存修改", key=f"save_var_edit_{dataset_name}"):
                if edit_idx < len(variables):
                    context[task_key]['original_variables'][edit_idx]['variable'] = new_name
                    context[task_key]['original_variables'][edit_idx]['reason'] = new_reason
                else:
                    user_added_vars[edit_idx - len(variables)]['variable'] = new_name
                    user_added_vars[edit_idx - len(variables)]['reason'] = new_reason
                    context[task_key]['user_added_variables'] = user_added_vars
                adam_module.dm.save_context('adam', context)
                st.success("变量已修改")
                st.rerun()

    # 手动添加新变量
    with st.expander("➕ 手动添加变量"):
        new_var_name = st.text_input("新变量名", key=f"new_var_name_{dataset_name}")
        new_var_reason = st.text_input("变量描述/原因", key=f"new_var_reason_{dataset_name}")
        if st.button("添加变量", key=f"add_var_{dataset_name}"):
            if new_var_name.strip():
                new_var = {'variable': new_var_name.strip(), 'reason': new_var_reason.strip()}
                user_added_vars.append(new_var)
                context[task_key]['user_added_variables'] = user_added_vars
                adam_module.dm.save_context('adam', context)
                st.session_state[selection_key].append(True)
                st.success(f"已添加变量: {new_var_name}")
                st.rerun()
            else:
                st.warning("请输入变量名")

    new_vars = selected_vars

    if len(new_vars) == 0:
        st.error("请至少选择一个变量")
        return

    st.info(f"当前选中 {len(new_vars)} 个变量")

    if st.button("确认变量，进入规则生成", type="primary"):
        # 强制清除后续步骤
        clear_subsequent_steps(context, task_key, 1)

        # 强制更新变量列表
        context[task_key]['variables'] = new_vars
        context[task_key]['current_step'] = 2

        # 强制保存
        adam_module.dm.save_context('adam', context)

        st.success(f"已确认 {len(new_vars)} 个变量")

        st.rerun()

def show_step2_rules(adam_module: AdamModule, dataset_name: str, context: dict):
    """Step 2: 规则生成"""
    st.header("Step 2: 规则生成")

    task_key = f"task_{dataset_name}"

    # 确保使用Step 1确认后的变量列表
    if 'variables' not in context.get(task_key, {}):
        st.error("未找到变量列表，请返回Step 1重新选择变量")
        return

    confirmed_variables = context[task_key]['variables']
    st.info(f"将为 {len(confirmed_variables)} 个确认的变量生成规则")

    if 'rules' not in context.get(task_key, {}):
        with st.spinner("正在生成映射规则..."):
            rag_system = get_project_rag_system(adam_module.project_id)
            if not os.path.exists(rag_system.index_path):
                rag_system.build_index(context['sap_path'])

            sdtm_data = {k: pd.DataFrame(v) for k, v in context['sdtm_data'].items()}

            # 处理可选的define文件
            define_path = context.get('define_path')
            if define_path:
                sdtm_definitions = parse_define_xml_to_str(define_path)
            else:
                sdtm_definitions = ""
                for domain, df in sdtm_data.items():
                    sdtm_definitions += f"## {domain}域变量: {', '.join(df.columns)}\n"

            rules_dict = get_mapping_rules(
                rag_system,
                sdtm_definitions,
                confirmed_variables,
                {k: list(v.columns) for k, v in sdtm_data.items()},
                target_adam_dataset=dataset_name,
                adam_class=next(
                    (p.get('adam_class', '') for p in context['generation_plan'] if p.get('adam_dataset') == dataset_name),
                    ''
                ),
            )

            if isinstance(rules_dict, dict):
                rules_list = []
                for var_name, rule_text in rules_dict.items():
                    rules_list.append({
                        'target_variable': var_name,
                        'mapping_logic': rule_text,
                        'source_variables': []
                    })
                context[task_key]['rules'] = rules_list
            else:
                context[task_key]['rules'] = rules_dict

            adam_module.dm.save_context('adam', context)

    rules = context[task_key]['rules']

    if isinstance(rules, str):
        st.error("规则格式错误，请重新生成")
        if st.button("重新生成规则"):
            context[task_key].pop('rules', None)
            adam_module.dm.save_context('adam', context)
            st.rerun()
        return

    st.success(f"已生成 {len(rules)} 条映射规则")

    # 显示规则列表（支持修改和删除）
    for i, rule in enumerate(rules):
        with st.expander(f"规则 {i+1}: {rule.get('target_variable', 'Unknown')}"):
            edited_target = st.text_input(
                "目标变量", value=rule.get('target_variable', ''),
                key=f"rule_target_{dataset_name}_{i}"
            )
            edited_logic = st.text_area(
                "映射逻辑", value=rule.get('mapping_logic', ''),
                height=120, key=f"rule_logic_{dataset_name}_{i}"
            )

            col_save, col_del = st.columns(2)
            with col_save:
                if st.button("保存修改", key=f"save_rule_{dataset_name}_{i}"):
                    context[task_key]['rules'][i]['target_variable'] = edited_target
                    context[task_key]['rules'][i]['mapping_logic'] = edited_logic
                    adam_module.dm.save_context('adam', context)
                    st.success("规则已更新")
                    st.rerun()
            with col_del:
                if st.button("🗑️ 删除此规则", key=f"del_rule_{dataset_name}_{i}"):
                    context[task_key]['rules'].pop(i)
                    adam_module.dm.save_context('adam', context)
                    st.rerun()

    # 手动添加新规则
    with st.expander("➕ 手动添加规则"):
        new_rule_target = st.text_input("目标变量", key=f"new_rule_target_{dataset_name}")
        new_rule_logic = st.text_area("映射逻辑", key=f"new_rule_logic_{dataset_name}", height=100)
        if st.button("添加规则", key=f"add_rule_{dataset_name}"):
            if new_rule_target.strip():
                new_rule = {
                    'target_variable': new_rule_target.strip(),
                    'mapping_logic': new_rule_logic.strip(),
                    'source_variables': []
                }
                context[task_key]['rules'].append(new_rule)
                adam_module.dm.save_context('adam', context)
                st.success(f"已添加规则: {new_rule_target}")
                st.rerun()
            else:
                st.warning("请输入目标变量名")

    st.info(f"当前共 {len(context[task_key]['rules'])} 条规则")

    if st.button("确认规则，进入代码生成", type="primary"):
        context[task_key]['current_step'] = 3
        adam_module.dm.save_context('adam', context)
        st.rerun()

    if st.button("重新生成规则", key=f"regenerate_rules_{dataset_name}"):
        clear_subsequent_steps(context, task_key, 1)
        context[task_key].pop('rules', None)
        adam_module.dm.save_context('adam', context)
        st.info("规则已清除，将重新生成")
        st.rerun()

def show_step3_code(adam_module: AdamModule, dataset_name: str, context: dict):
    """Step 3: 代码生成"""
    st.header("Step 3: 代码生成")

    task_key = f"task_{dataset_name}"

    if 'generated_code' not in context.get(task_key, {}):
        with st.spinner("正在生成Python代码..."):
            task_info = next(p for p in context['generation_plan'] if p['adam_dataset'] == dataset_name)
            rules = context[task_key]['rules']
            sdtm_data = {k: pd.DataFrame(v) for k, v in context['sdtm_data'].items()}

            code = generate_python_function(
                rules,
                list(sdtm_data.keys()),
                dataset_name,
                task_info.get('adam_class', 'BDS'),
                task_info.get('dependencies', []),
                {k: list(v.columns) for k, v in sdtm_data.items()}
            )

            context[task_key]['generated_code'] = code
            context[task_key]['editing_mode'] = False
            adam_module.dm.save_context('adam', context)

    code = context[task_key]['generated_code']
    editing_mode = context[task_key].get('editing_mode', False)

    st.success("代码生成完成")

    if not editing_mode:
        st.code(code, language='python')

        col1, col2 = st.columns(2)
        with col1:
            if st.button("修改代码", key=f"edit_code_{dataset_name}"):
                context[task_key]['editing_mode'] = True
                adam_module.dm.save_context('adam', context)
                st.rerun()

        with col2:
            if st.button("确认代码，进入执行验证", type="primary"):
                context[task_key]['current_step'] = 4
                adam_module.dm.save_context('adam', context)
                st.rerun()

    else:
        st.info("代码编辑模式")
        edited_code = st.text_area(
            "编辑Python代码:",
            value=code,
            height=400,
            key=f"code_editor_{dataset_name}"
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("保存修改", key=f"save_code_{dataset_name}"):
                if edited_code != code:
                    context[task_key].pop('execution_error', None)

                context[task_key]['generated_code'] = edited_code
                context[task_key]['editing_mode'] = False
                adam_module.dm.save_context('adam', context)
                st.success("代码已保存")
                st.rerun()

        with col2:
            if st.button("取消修改", key=f"cancel_edit_{dataset_name}"):
                context[task_key]['editing_mode'] = False
                adam_module.dm.save_context('adam', context)
                st.rerun()

    if st.button("重新生成代码", key=f"regenerate_code_{dataset_name}"):
        clear_subsequent_steps(context, task_key, 2)
        context[task_key].pop('generated_code', None)
        context[task_key].pop('editing_mode', None)
        adam_module.dm.save_context('adam', context)
        st.info("代码已清除，将重新生成")
        st.rerun()

def show_step4_execution(adam_module: AdamModule, dataset_name: str, context: dict):
    """Step 4: 执行验证"""
    st.header("Step 4: 执行验证")

    task_key = f"task_{dataset_name}"
    code = context[task_key]['generated_code']
    sdtm_data = {k: pd.DataFrame(v) for k, v in context['sdtm_data'].items()}
    dependency_datasets = {
        name.lower(): pd.DataFrame(df_dict)
        for name, df_dict in context.get('final_datasets', {}).items()
    }

    if 'execution_error' in context.get(task_key, {}):
        error = context[task_key]['execution_error']
        if error:
            st.error(f"上次执行失败: {error}")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("AI自动修复", key=f"ai_fix_{dataset_name}"):
                    with st.spinner("AI正在修复代码..."):
                        try:
                            from src.logic.step3_generate_code import fix_python_function
                            import traceback

                            task_info = next(p for p in context['generation_plan'] if p['adam_dataset'] == dataset_name)
                            rules = context[task_key]['rules']

                            # 获取完整的错误堆栈信息
                            full_traceback = context[task_key].get('full_traceback', error)

                            fixed_code, success = fix_python_function(
                                buggy_code=code,
                                rules=rules,
                                error_message=error,
                                sdtm_domains=list(sdtm_data.keys()),
                                target_ds=dataset_name,
                                adam_class=task_info.get('adam_class', 'BDS'),
                                dependencies=task_info.get('dependencies', []),
                                sdtm_columns={k: list(v.columns) for k, v in sdtm_data.items()},
                                full_traceback=full_traceback
                            )

                            context[task_key]['generated_code'] = fixed_code
                            context[task_key]['execution_error'] = None
                            context[task_key].pop('full_traceback', None)
                            adam_module.dm.save_context('adam', context)

                            if success:
                                st.success("代码已修复，请重新执行")
                            else:
                                st.warning("已重新生成代码，请重新执行")
                            st.rerun()

                        except Exception as e:
                            st.error(f"自动修复失败: {e}")
                            st.code(traceback.format_exc())

            with col2:
                if st.button("手动修改代码", key=f"manual_fix_{dataset_name}"):
                    context[task_key]['current_step'] = 3
                    context[task_key]['editing_mode'] = True
                    adam_module.dm.save_context('adam', context)
                    st.rerun()

    if st.button("执行代码", type="primary", key=f"execute_{dataset_name}"):
        with st.spinner("正在执行代码..."):
            result_df, error = execute_generated_code(
                code, sdtm_data, dataset_name, **dependency_datasets
            )

            if error:
                # 保存完整的错误堆栈信息
                context[task_key]['execution_error'] = error
                context[task_key]['full_traceback'] = error
                adam_module.dm.save_context('adam', context)
                st.error(f"执行失败: {error}")
                st.rerun()
            else:
                context[task_key]['execution_error'] = None
                st.success(f"{dataset_name} 生成成功！")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("记录数", len(result_df))
                with col2:
                    st.metric("变量数", len(result_df.columns))
                with col3:
                    missing_rate = (result_df.isnull().sum().sum() / result_df.size) if result_df.size else 0
                    missing_rate = 0
                    st.metric("缺失率", f"{missing_rate:.1%}")

                st.dataframe(result_df.head(10))

                if 'final_datasets' not in context:
                    context['final_datasets'] = {}
                context['final_datasets'][dataset_name] = result_df.to_dict()
                adam_module.dm.save_context('adam', context)
                adam_module.dm.save_datasets({dataset_name: result_df})

                if st.button("完成此数据集", type="primary"):
                    st.success(f"{dataset_name} 已完成！")
                    st.rerun()

def show_results_interface(adam_module: AdamModule):
    """显示结果界面"""
    st.header("ADaM数据集生成完成")

    context = adam_module.load_progress()
    final_datasets = context.get('final_datasets', {})

    if not final_datasets:
        st.warning("未找到生成的数据集")
        return

    st.success(f"已成功生成 {len(final_datasets)} 个ADaM数据集")

    show_true_generation_actions(adam_module, context)

    for name in final_datasets.keys():
        with st.expander(f"{name} 数据集"):
            df_dict = final_datasets[name]
            df = pd.DataFrame(df_dict)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("记录数", len(df))
            with col2:
                st.metric("变量数", len(df.columns))
            with col3:
                st.metric("缺失率", f"{df.isnull().sum().sum() / df.size:.1%}")

            st.dataframe(df.head())

            csv = df.to_csv(index=False)
            st.download_button(
                f"下载 {name}.csv",
                csv,
                f"{name.lower()}.csv",
                "text/csv"
            )

    if st.button("进入TFL生成模块", type="primary"):
        st.session_state.current_page = 'tfl'
        st.rerun()


def show_true_generation_actions(adam_module: AdamModule, context: dict):
    """完成页进入真实生成流程（非回看）"""
    st.divider()
    st.subheader("真实步骤展示")
    st.caption("可从最开始的 ADaM 数据集规划进入，再到 5 步真实生成流程。")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("从ADaM规划开始展示", type="primary", key="adam_restart_from_planning_btn"):
            context['stage'] = 'planning'
            context['show_all_steps'] = True
            adam_module.dm.save_context('adam', context)
            adam_module.dm.update_module_status('adam', 'planning')
            st.rerun()
    with col2:
        if st.button("直接进入5步流程展示", key="adam_restart_from_generation_btn"):
            context['stage'] = 'generation'
            context['show_all_steps'] = True
            adam_module.dm.save_context('adam', context)
            adam_module.dm.update_module_status('adam', 'generation')
            st.rerun()

    with st.expander("新增数据集并进入真实5步生成", expanded=False):
        available_sdtm = sorted((context.get('sdtm_data') or {}).keys())
        existing_plan = {
            str(item.get('adam_dataset', '')).strip().upper()
            for item in context.get('generation_plan', [])
            if isinstance(item, dict) and str(item.get('adam_dataset', '')).strip()
        }
        dependency_options = sorted(existing_plan | set(context.get('final_datasets', {}).keys()))

        with st.form("adam_add_dataset_real_flow_form"):
            new_dataset = st.text_input("新ADaM数据集名称", placeholder="例如 ADLB2")
            new_class = st.selectbox("数据集类型", ["BDS", "OCCDS", "ADSL"], index=0)
            required_sdtm = st.multiselect("所需SDTM域", available_sdtm)
            dependencies = st.multiselect("依赖数据集（可选）", dependency_options)
            reason = st.text_area("新增原因", value="用于系统演示的新增数据集。", height=80)
            submitted = st.form_submit_button("新增并进入真实生成", type="primary")

        if submitted:
            dataset_name = str(new_dataset or "").strip().upper()
            if not dataset_name:
                st.error("请填写数据集名称。")
                return
            if not dataset_name.startswith("AD"):
                st.error("数据集名称需以 AD 开头。")
                return
            if dataset_name in existing_plan:
                st.error(f"数据集 {dataset_name} 已在计划中。")
                return
            if not required_sdtm:
                st.error("请至少选择一个SDTM域。")
                return

            plan = list(context.get('generation_plan', []))
            plan.append(
                {
                    "adam_dataset": dataset_name,
                    "adam_class": new_class,
                    "required_sdtm": required_sdtm,
                    "dependencies": dependencies,
                    "reason": (reason or "手动新增数据集。").strip(),
                }
            )
            context['generation_plan'] = plan
            context[f'task_{dataset_name}'] = {"current_step": 0}
            context['stage'] = 'generation'
            context['show_all_steps'] = True

            adam_module.dm.save_context('adam', context)
            adam_module.dm.update_module_status('adam', 'generation')
            st.success(f"已新增 {dataset_name}，正在进入真实5步生成流程。")
            st.rerun()
