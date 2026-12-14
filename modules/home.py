import streamlit as st
from core.project_manager import ProjectManager
from core.base_module import ModuleInterface

def show_home_page():
    """显示首页"""
    st.title("临床试验数据统计分析平台")
    st.markdown("**智能化临床试验数据处理与统计分析系统**")
    
    # 项目管理区域
    with st.container():
        st.header("项目管理")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # 项目选择
            projects = st.session_state.pm.list_projects()
            project_options = {f"{p['name']} ({p['id']})": p['id'] for p in projects}
            
            if project_options:
                selected_project = st.selectbox(
                    "选择项目",
                    options=list(project_options.keys()),
                    key="project_selector"
                )
                st.session_state.current_project = project_options[selected_project]
            else:
                st.info("暂无项目，请创建新项目")
                st.session_state.current_project = None
        
        with col2:
            # 新建项目
            if st.button("新建项目", type="primary"):
                st.session_state.show_create_project = True
    
    # 新建项目对话框
    if st.session_state.get('show_create_project', False):
        with st.form("create_project_form"):
            st.subheader("创建新项目")
            project_name = st.text_input("项目名称", placeholder="例如：研究ABC-001")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.form_submit_button("创建", type="primary"):
                    if project_name:
                        project_id = st.session_state.pm.create_project(project_name)
                        st.session_state.current_project = project_id
                        st.session_state.show_create_project = False
                        st.success(f"项目 '{project_name}' 创建成功")
                        st.rerun()
                    else:
                        st.error("请输入项目名称")
            
            with col2:
                if st.form_submit_button("取消"):
                    st.session_state.show_create_project = False
                    st.rerun()
    
    # 项目概览
    if st.session_state.get('current_project'):
        st.markdown("---")
        show_project_overview()

def show_project_overview():
    """显示项目概览"""
    project_id = st.session_state.current_project
    status = st.session_state.pm.get_project_status(project_id)
    
    st.header("项目概览")
    st.write(f"**项目名称**: {status.get('name', 'Unknown')}")
    st.write(f"**项目ID**: {project_id}")
    st.write(f"**创建时间**: {status.get('created_at', 'Unknown')}")
    
    # 模块状态卡片
    st.subheader("模块状态")
    
    modules = ['adam', 'tfl', 'csr']
    cols = st.columns(len(modules))
    
    for i, module in enumerate(modules):
        with cols[i]:
            show_module_card(module, status.get('modules', {}).get(module, {}))

def show_module_card(module_name: str, module_status: dict):
    """显示模块状态卡片"""
    info = ModuleInterface.get_module_info(module_name)
    stage = module_status.get('stage', 'not_started')
    
    # # 状态图标和颜色
    # status_config = {
    #     'not_started': {'icon': '[未开始]', 'color': 'gray'},
    #     'in_progress': {'icon': '[进行中]', 'color': 'orange'},
    #     'completed': {'icon': '[已完成]', 'color': 'green'}
    # }
    
    # config = status_config.get(stage, status_config['not_started'])
    
    with st.container():
        st.markdown(f"""
        <div style="
            border: 1px solid #ddd;
            border-radius: 10px;
            padding: 15px;
            text-align: center;
            background-color: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        ">
            <h3>{info.get('name', module_name)}</h3>
            <p style="color: #666; font-size: 14px;">{info.get('description', '')}</p>
            <p><strong>状态</strong>: {stage.replace('_', ' ').title()}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 进入模块按钮
        if st.button(f"进入 {info.get('name', module_name)}", key=f"enter_{module_name}"):
            st.session_state.current_page = module_name
            st.rerun()

def show_quick_actions():
    """显示快速操作"""
    st.header("快速操作")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("上传数据", use_container_width=True):
            st.session_state.current_page = 'adam'
            st.rerun()
    
    with col2:
        if st.button("查看数据集", use_container_width=True):
            st.info("功能开发中...")
    
    with col3:
        if st.button("生成报告", use_container_width=True):
            st.session_state.current_page = 'tfl'
            st.rerun()
