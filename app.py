import streamlit as st
import pandas as pd
import json
import os
import pyreadstat
from typing import Dict, Any, List

# 导入改进的模块
from config import USER_UPLOADS_DIR, ADAM_SPECS_PATH
from src.utils.rag_system import RAGSystem
from src.utils.structured_parser import parse_define_xml_to_str, parse_adam_spec_to_str
from src.utils.robust_json_parser import safe_json_loads


from src.logic.step0_scope_datasets import get_adam_generation_plan
from src.logic.step1_select_variables import get_variable_list
from src.logic.step2_generate_rules import get_mapping_rules
from src.logic.step3_generate_code import generate_python_function
from src.logic.step4_execute_code import execute_generated_code

# --- Streamlit页面配置 ---
st.set_page_config(page_title="ADaM Factory Pro", layout="wide")
st.title("🏭 ADaM 数据集生成工厂 Pro")
st.markdown("**改进版本** - 提升准确率与用户体验的智能ADaM生成系统")

# --- 会话状态管理 ---
class SessionStateManager:
    """改进的会话状态管理器"""
    
    @staticmethod
    def init_state():
        """初始化会话状态"""
        default_states = {
            'stage': 'initial',
            'generation_plan': None,
            'selected_task': None,
            'rag_system': None,
            'sdtm_data': {},
            'sdtm_columns': {},
            'sdtm_definitions_str': None,
            'final_datasets': {},
            'task_states': {},
            'error_history': [],
            'success_metrics': {'total_attempts': 0, 'successful_executions': 0}
        }
        
        for key, value in default_states.items():
            if key not in st.session_state:
                st.session_state[key] = value
    
    @staticmethod
    def get_task_state(task_name: str = None) -> Dict[str, Any]:
        """获取任务状态"""
        if not task_name:
            task_name = st.session_state.get('selected_task')
        
        if task_name:
            if task_name not in st.session_state.task_states:
                st.session_state.task_states[task_name] = {}
            return st.session_state.task_states[task_name]
        return {}
    
    @staticmethod
    def update_task_state(key: str, value: Any, task_name: str = None):
        """更新任务状态"""
        if not task_name:
            task_name = st.session_state.get('selected_task')
        
        if task_name:
            if task_name not in st.session_state.task_states:
                st.session_state.task_states[task_name] = {}
            st.session_state.task_states[task_name][key] = value
    
    @staticmethod
    def record_error(error_msg: str, context: str = ""):
        """记录错误"""
        st.session_state.error_history.append({
            'timestamp': pd.Timestamp.now(),
            'error': error_msg,
            'context': context
        })
    
    @staticmethod
    def update_metrics(success: bool):
        """更新成功率指标"""
        st.session_state.success_metrics['total_attempts'] += 1
        if success:
            st.session_state.success_metrics['successful_executions'] += 1

# 初始化
SessionStateManager.init_state()

# --- 改进的UI组件 ---


def safe_json_parse_with_feedback(json_string: str, context: str = ""):
    """带用户反馈的JSON解析"""
    result, success, message = safe_json_loads(json_string)
    
    if not success:
        st.error(f"JSON解析失败 ({context}): {message}")
        with st.expander("查看原始输出"):
            st.text_area("LLM原始输出", json_string, height=200)
        SessionStateManager.record_error(message, context)
        return None
    
    if message:  # 有警告信息
        st.warning(f"JSON解析警告 ({context}): {message}")
    
    return result

# --- 主要流程 ---



# 阶段一：文件上传与规划
st.header("第一阶段：项目盘点与智能规划")
with st.container(border=True):
    st.info("📋 请上传项目文件，系统将进行智能分析和规划")
    
    col1, col2 = st.columns(2)
    with col1:
        sap_file = st.file_uploader("统计分析计划 (SAP.pdf)", type="pdf")
        define_file = st.file_uploader("数据定义文件 (Define.xml)", type="xml")
    with col2:
        sdtm_files = st.file_uploader("SDTM数据集 (.sas7bdat)", type="sas7bdat", accept_multiple_files=True)

    if st.button("🚀 开始智能分析", disabled=(not sap_file or not define_file or not sdtm_files), type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # 1. 文件上传
            progress_bar.progress(0.25)
            status_text.text("正在保存文件...")
            sap_path = os.path.join(USER_UPLOADS_DIR, sap_file.name)
            define_path = os.path.join(USER_UPLOADS_DIR, define_file.name)
            with open(sap_path, "wb") as f: f.write(sap_file.getbuffer())
            with open(define_path, "wb") as f: f.write(define_file.getbuffer())
            
            # 2. SDTM数据加载
            progress_bar.progress(0.5)
            status_text.text("正在加载SDTM数据...")
            sdtm_dataframes = {}
            sdtm_columns_map = {}
            
            for file in sdtm_files:
                try:
                    temp_file_path = os.path.join(USER_UPLOADS_DIR, file.name)
                    with open(temp_file_path, "wb") as f: f.write(file.getbuffer())
                    domain_name = file.name.split('.')[0].upper()
                    df, _ = pyreadstat.read_sas7bdat(temp_file_path, user_missing=True)
                    sdtm_dataframes[domain_name] = df
                    sdtm_columns_map[domain_name] = df.columns.tolist()
                except Exception as e:
                    st.warning(f"跳过文件 {file.name}: {e}")
            
            # 3. 知识库构建
            progress_bar.progress(0.75)
            status_text.text("正在构建知识库...")
            sdtm_defs_str = parse_define_xml_to_str(define_path)
            rag_system = RAGSystem()
            rag_system.build_index(sap_path)
            
            # 4. 智能规划
            progress_bar.progress(1.0)
            status_text.text("正在生成规划...")
            plan_response = get_adam_generation_plan(rag_system, sdtm_defs_str, list(sdtm_dataframes.keys()))
            plan = safe_json_parse_with_feedback(plan_response, "智能规划")
            
            progress_bar.empty()
            status_text.empty()
            
            if plan:
                
                # 保存到会话状态
                st.session_state.generation_plan = plan
                st.session_state.stage = 'plan_generated'
                st.session_state.rag_system = rag_system
                st.session_state.sdtm_definitions_str = sdtm_defs_str
                st.session_state.sdtm_data = sdtm_dataframes
                st.session_state.sdtm_columns = sdtm_columns_map
                
                st.success("✅ 项目分析完成！")
                st.balloons()
                st.rerun()
            else:
                st.error("规划生成失败")
                
        except Exception as e:
            error_msg = f"分析过程出错: {str(e)}"
            st.error(error_msg)
            SessionStateManager.record_error(error_msg, "项目分析")

# 阶段二：计划审核与任务选择
if st.session_state.stage in ['plan_generated', 'task_selected']:
    st.header("第二阶段：计划审核与任务选择")
    with st.container(border=True):
        if st.session_state.generation_plan:
            st.success("🎯 AI已生成以下ADaM创建计划，您可以直接编辑")
            
            # 可编辑的计划表格
            plan_df = pd.DataFrame(st.session_state.generation_plan)
            edited_plan_df = st.data_editor(
                plan_df,
                num_rows="dynamic",
                use_container_width=True,
                key="plan_editor_improved"
            )
            st.session_state.generation_plan = edited_plan_df.to_dict('records')
            
            # 任务选择
            st.markdown("---")
            task_options = [p['adam_dataset'] for p in st.session_state.generation_plan if p.get('adam_dataset')]
            
            if task_options:
                selected_task = st.selectbox(
                    "🎯 选择要生成的ADaM数据集:",
                    task_options,
                    index=0 if not st.session_state.selected_task else 
                          (task_options.index(st.session_state.selected_task) if st.session_state.selected_task in task_options else 0)
                )
                
                if st.session_state.selected_task != selected_task:
                    st.session_state.selected_task = selected_task
                    st.rerun()

# 阶段三：执行生成流程
if st.session_state.selected_task:
    task_info = next((p for p in st.session_state.generation_plan if p['adam_dataset'] == st.session_state.selected_task), None)
    
    if task_info:
        st.session_state.stage = 'task_selected'
        target_ds = task_info['adam_dataset']
        st.header(f"第三阶段：生成 **{target_ds}** 数据集")
        
        # 依赖检查
        dependencies = task_info.get("dependencies", [])
        missing_deps = [dep for dep in dependencies if st.session_state.final_datasets.get(dep) is None]

        if missing_deps:
            st.error(f"❌ **依赖缺失**: 需要先生成 **{', '.join(missing_deps)}**")
        else:
            task_state = SessionStateManager.get_task_state()
            
            with st.container(border=True):
                # 步骤3.1: 变量选择
                st.subheader(f"3.1 变量选择 - {target_ds}")
                
                col1, col2 = st.columns([3, 1])
                with col1:
                    if st.button("🧠 AI生成变量建议", key=f"vars_{target_ds}"):
                        with st.spinner("AI正在分析所需变量..."):
                            try:
                                adam_spec_path = os.path.join(ADAM_SPECS_PATH, f"{task_info.get('adam_class', 'bds').lower()}.xlsx")
                                adam_spec_str = parse_adam_spec_to_str(adam_spec_path) if os.path.exists(adam_spec_path) else ""
                                
                                vars_response = get_variable_list(
                                    st.session_state.rag_system,
                                    st.session_state.sdtm_definitions_str,
                                    adam_spec_str,
                                    target_ds,
                                    st.session_state.sdtm_columns
                                )
                                
                                vars_list = safe_json_parse_with_feedback(vars_response, "变量选择")
                                if vars_list:
                                    # 确保是字典列表格式
                                    if isinstance(vars_list, list) and all(isinstance(v, dict) for v in vars_list):
                                        SessionStateManager.update_task_state('variable_list', vars_list)
                                        st.success(f"✅ 已生成 {len(vars_list)} 个变量建议")
                                    else:
                                        st.error("变量列表格式不正确")
                                        
                            except Exception as e:
                                error_msg = f"变量生成失败: {str(e)}"
                                st.error(error_msg)
                                SessionStateManager.record_error(error_msg, "变量选择")
                
                with col2:
                    if 'variable_list' in task_state:
                        st.metric("建议变量数", len(task_state['variable_list']))
                
                # 显示和编辑变量列表
                if 'variable_list' in task_state:
                    st.info("📝 请审核变量列表，可以直接编辑")
                    
                    # 使用session state存储编辑状态
                    editor_key = f"vars_editor_{target_ds}"
                    
                    # 确保数据是DataFrame格式
                    if editor_key not in st.session_state:
                        var_data = task_state['variable_list']
                        if isinstance(var_data, list):
                            st.session_state[editor_key] = pd.DataFrame(var_data)
                        else:
                            st.session_state[editor_key] = pd.DataFrame()
                    
                    edited_vars_df = st.data_editor(
                        st.session_state[editor_key],
                        key=f"data_editor_{target_ds}",
                        num_rows="dynamic",
                        use_container_width=True
                    )
                    
                    # 更新数据
                    SessionStateManager.update_task_state('variable_list', edited_vars_df.to_dict('records'))
                    
                    if st.button("✅ 确认变量选择", key=f"confirm_vars_{target_ds}"):
                        approved_vars = edited_vars_df[edited_vars_df['required'] == True].to_dict('records')
                        SessionStateManager.update_task_state('approved_vars', approved_vars)
                        st.success(f"已确认 {len(approved_vars)} 个变量")
                        st.rerun()

                # 步骤3.2: 规则生成
                if 'approved_vars' in task_state:
                    st.subheader(f"3.2 规则生成 - {target_ds}")
                    
                    if st.button("📋 生成推导规则", key=f"rules_{target_ds}"):
                        approved_vars = task_state['approved_vars']
                        
                        with st.spinner("AI正在生成推导规则..."):
                            try:
                                # 使用进度条显示规则生成进度
                                progress_bar = st.progress(0)
                                status_text = st.empty()
                                
                                def progress_callback(current, total):
                                    progress = current / total
                                    progress_bar.progress(progress)
                                    status_text.text(f"正在处理变量 {current}/{total}")
                                
                                rules = get_mapping_rules(
                                    st.session_state.rag_system,
                                    st.session_state.sdtm_definitions_str,
                                    approved_vars,
                                    st.session_state.sdtm_columns,
                                    progress_callback
                                )
                                
                                progress_bar.empty()
                                status_text.empty()
                                
                                SessionStateManager.update_task_state('generated_rules', rules)
                                SessionStateManager.update_task_state('approved_rules', rules.copy())
                                st.success(f"✅ 已生成 {len(rules)} 个推导规则")
                                
                            except Exception as e:
                                error_msg = f"规则生成失败: {str(e)}"
                                st.error(error_msg)
                                SessionStateManager.record_error(error_msg, "规则生成")
                    
                    # 显示和编辑规则
                    if 'approved_rules' in task_state:
                        st.info("📝 请审核推导规则，可以直接修改")
                        rules = task_state['approved_rules'].copy()
                        
                        for var_name, rule in rules.items():
                            with st.expander(f"**变量: {var_name}**", expanded=False):
                                rule_key = f"rule_{target_ds}_{var_name}"
                                if rule_key not in st.session_state:
                                    st.session_state[rule_key] = rule
                                
                                new_rule = st.text_area(
                                    "推导规则:",
                                    value=st.session_state[rule_key],
                                    height=100,
                                    key=rule_key
                                )
                                rules[var_name] = new_rule
                        
                        SessionStateManager.update_task_state('approved_rules', rules)

                # 步骤3.3: 代码生成
                if 'approved_rules' in task_state:
                    st.subheader(f"3.3 代码生成 - {target_ds}")
                    
                    if 'generated_code' not in task_state:
                        if st.button("💻 生成Python代码", key=f"code_{target_ds}"):
                            with st.spinner("正在生成代码..."):
                                code = generate_python_function(
                                    rules=task_state['approved_rules'],
                                    sdtm_domains=list(st.session_state.sdtm_data.keys()),
                                    target_ds=target_ds,
                                    adam_class=task_info.get('adam_class', 'BDS'),
                                    dependencies=dependencies,
                                    sdtm_columns=st.session_state.sdtm_columns
                                )
                                SessionStateManager.update_task_state('generated_code', code)
                                st.success("✅ 代码生成完成")
                                st.rerun()
                    
                    # 显示生成的代码
                    if 'generated_code' in task_state:
                        st.info("📝 生成的代码如下：")
                        
                        # 默认显示代码块
                        if not task_state.get('editing_code', False):
                            st.code(task_state['generated_code'], language='python')
                            if st.button("✏️ 修改代码", key=f"edit_code_{target_ds}"):
                                SessionStateManager.update_task_state('editing_code', True)
                                st.rerun()
                        else:
                            # 编辑模式
                            edited_code = st.text_area(
                                "编辑Python代码:",
                                value=task_state['generated_code'],
                                height=400,
                                key=f"code_editor_{target_ds}"
                            )
                            col1, col2 = st.columns(2)
                            with col1:
                                if st.button("💾 保存修改", key=f"save_code_{target_ds}"):
                                    SessionStateManager.update_task_state('generated_code', edited_code)
                                    SessionStateManager.update_task_state('editing_code', False)
                                    st.success("代码已保存")
                                    st.rerun()
                            with col2:
                                if st.button("❌ 取消修改", key=f"cancel_edit_{target_ds}"):
                                    SessionStateManager.update_task_state('editing_code', False)
                                    st.rerun()

                # 步骤3.4: 执行代码
                if 'generated_code' in task_state:
                    st.subheader(f"3.4 执行代码 - {target_ds}")
                    
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        if st.button(f"🚀 执行转换", key=f"exec_{target_ds}", type="primary"):
                            with st.spinner("正在执行代码..."):
                                try:
                                    dependencies_data = {dep.lower(): st.session_state.final_datasets[dep] for dep in dependencies}
                                    
                                    result_df, error = execute_generated_code(
                                        task_state['generated_code'],
                                        st.session_state.sdtm_data,
                                        target_ds,
                                        **dependencies_data
                                    )
                                    
                                    SessionStateManager.update_metrics(error is None)
                                    
                                    if error:
                                        SessionStateManager.update_task_state('execution_error', error)
                                        SessionStateManager.record_error(error, "代码执行")
                                        st.error("❌ 执行失败")
                                    else:
                                        SessionStateManager.update_task_state('final_df', result_df)
                                        SessionStateManager.update_task_state('execution_error', None)
                                        st.session_state.final_datasets[target_ds] = result_df
                                        st.success(f"✅ {target_ds} 生成成功！")
                                        
                                except Exception as e:
                                    error_msg = f"执行异常: {str(e)}"
                                    SessionStateManager.update_task_state('execution_error', error_msg)
                                    SessionStateManager.record_error(error_msg, "代码执行")
                                    SessionStateManager.update_metrics(False)
                            
                            st.rerun()
                    
                    with col2:
                        if 'execution_error' in task_state and task_state['execution_error']:
                            if st.button("🔧 AI自动修复", key=f"fix_{target_ds}"):
                                with st.spinner("AI正在修复代码..."):
                                    try:
                                        from src.logic.step3_generate_code import fix_python_function
                                        
                                        fixed_code = fix_python_function(
                                            buggy_code=task_state['generated_code'],
                                            rules=task_state['approved_rules'],
                                            error_message=task_state['execution_error'],
                                            sdtm_domains=list(st.session_state.sdtm_data.keys()),
                                            target_ds=target_ds,
                                            adam_class=task_info.get('adam_class', 'BDS'),
                                            dependencies=dependencies,
                                            sdtm_columns=st.session_state.sdtm_columns
                                        )
                                        
                                        SessionStateManager.update_task_state('generated_code', fixed_code)
                                        SessionStateManager.update_task_state('execution_error', None)
                                        st.success("🔧 代码已修复，请重新执行")
                                        st.rerun()
                                        
                                    except Exception as e:
                                        error_msg = f"自动修复失败: {str(e)}"
                                        st.error(error_msg)
                                        SessionStateManager.record_error(error_msg, "自动修复")
                    
                    # 显示执行错误
                    if 'execution_error' in task_state and task_state['execution_error']:
                        st.error(f"执行错误: {task_state['execution_error']}")

                # 步骤3.5: 结果展示
                if 'final_df' in task_state and task_state['final_df'] is not None:
                    st.subheader(f"🎉 {target_ds} 生成结果")
                    
                    result_df = task_state['final_df']
                    
                    # 数据集摘要
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("记录数", len(result_df))
                    with col2:
                        st.metric("变量数", len(result_df.columns))
                    with col3:
                        st.metric("缺失率", f"{result_df.isnull().sum().sum() / result_df.size:.1%}")
                    
                    # 数据预览
                    st.dataframe(result_df.head(10), use_container_width=True)
                    
                    # 下载按钮
                    csv = result_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label=f"📥 下载 {target_ds}.csv",
                        data=csv,
                        file_name=f"{target_ds.lower()}.csv",
                        mime="text/csv",
                    )

# 底部状态栏
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    if st.session_state.final_datasets:
        st.success(f"✅ 已完成 {len(st.session_state.final_datasets)} 个数据集")
with col2:
    if st.session_state.error_history:
        st.warning(f"⚠️ 共 {len(st.session_state.error_history)} 个错误")
with col3:
    if st.button("🔄 重置系统"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()