import streamlit as st
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.project_manager import ProjectManager
from core.base_module import ModuleInterface
from src.utils.demo_mode import set_demo_mode

# 页面配置
st.set_page_config(
    page_title="临床试验数据统计分析平台",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 初始化会话状态
def init_session_state():
    """初始化会话状态"""
    if 'pm' not in st.session_state:
        st.session_state.pm = ProjectManager()
    
    if 'current_project' not in st.session_state:
        st.session_state.current_project = None
    
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'home'

    if 'demo_mode' not in st.session_state:
        st.session_state.demo_mode = False

    set_demo_mode(bool(st.session_state.demo_mode))

def hide_streamlit_navigation():
    """隐藏Streamlit默认导航"""
    st.markdown("""
    <style>
        /* 隐藏页面顶部的导航链接 */
        .css-1544g2n {display: none;}
        .css-eczf16 {display: none;}
        .css-jn99sy {display: none;}
        .css-1d391kg {display: none;}
        .css-k1vhr4 {display: none;}
        .css-18e3th9 {display: none;}
        .css-1v0mbdj {display: none;}
        
        /* 隐藏页面导航栏 */
        section[data-testid="stSidebarNav"] {display: none;}
        .css-1cypcdb {display: none;}
        .css-17lntkn {display: none;}
        
        /* 调整页面边距 */
        .block-container {padding-top: 2rem;}
        .main .block-container {padding-top: 2rem;}
    </style>
    """, unsafe_allow_html=True)

# 侧边栏导航
def show_sidebar():
    """显示侧边栏导航"""
    with st.sidebar:
        st.title("临床试验数据统计分析平台")
        st.markdown("**智能化数据处理与分析**")

        demo_mode = st.checkbox(
            "演示模式（禁用模型调用）",
            value=bool(st.session_state.get("demo_mode", False)),
            help="开启后将使用本地模拟数据与本地逻辑，不调用大模型API。",
        )
        st.session_state.demo_mode = bool(demo_mode)
        set_demo_mode(bool(demo_mode))
        if demo_mode:
            st.caption("当前为演示模式：已跳过真实LLM调用。")
        
        # 项目选择
        st.markdown("---")
        st.subheader("当前项目")
        
        projects = st.session_state.pm.list_projects()
        if projects:
            project_options = {f"{p['name']}": p['id'] for p in projects}
            
            # 找到当前选中项目的显示名称
            current_display_name = None
            if st.session_state.current_project:
                for display_name, project_id in project_options.items():
                    if project_id == st.session_state.current_project:
                        current_display_name = display_name
                        break
            
            selected_display = st.selectbox(
                "选择项目",
                options=list(project_options.keys()),
                index=list(project_options.keys()).index(current_display_name) if current_display_name else 0,
                key="sidebar_project_selector"
            )
            
            st.session_state.current_project = project_options[selected_display]
        else:
            st.info("暂无项目")
            st.session_state.current_project = None

        # 模块导航
        if st.session_state.current_project:
            st.markdown("---")
            st.subheader("模块导航")
            
            # 获取项目状态
            try:
                status = st.session_state.pm.get_project_status(st.session_state.current_project)
                modules_status = status.get('modules', {})
            except:
                modules_status = {}
            
            # 模块列表
            modules = [
                ('home', '', '首页', 'always_available'),
                ('adam', '', 'SDTM到ADaM转换', 'always_available'),
                ('tfl', '', 'TFL生成', 'requires_adam'),
                ('csr', '', 'CSR报告生成', 'requires_tfl')
            ]
            
            for module_key, icon, name, requirement in modules:
                # 检查模块可用性
                available = True
                if not demo_mode:
                    if requirement == 'requires_adam':
                        adam_status = modules_status.get('adam', {}).get('stage', 'not_started')
                        available = adam_status == 'completed'
                    elif requirement == 'requires_tfl':
                        tfl_status = modules_status.get('tfl', {}).get('stage', 'not_started')
                        available = tfl_status == 'completed'
                
                # 获取模块状态
                module_status = modules_status.get(module_key, {}).get('stage', 'not_started')
                # status_icons = {
                #     'not_started': '[未开始]',
                #     'in_progress': '[进行中]', 
                #     'completed': '[已完成]'
                # }
                # status_icon = status_icons.get(module_status, '[未开始]')
                
                # 显示按钮
                button_text = f"{name}"
                if not available:
                    st.button(button_text, disabled=True, help=f"需要完成前置模块")
                else:
                    if st.button(button_text, key=f"nav_{module_key}"):
                        st.session_state.current_page = module_key
                        st.rerun()
        
        # 系统信息
        st.markdown("---")
        st.subheader("系统信息")
        
        if st.session_state.current_project:
            try:
                status = st.session_state.pm.get_project_status(st.session_state.current_project)
                st.write(f"**项目**: {status.get('name', 'Unknown')}")
                st.write(f"**ID**: {st.session_state.current_project}")
                
                # 显示模块完成情况
                modules_status = status.get('modules', {})
                completed_modules = sum(1 for m in modules_status.values() if m.get('stage') == 'completed')
                st.write(f"**进度**: {completed_modules}/3 模块完成")
                st.write(f"**演示模式**: {'开启' if demo_mode else '关闭'}")
                
            except Exception as e:
                st.error(f"获取项目信息失败: {e}")

# 主页面路由
def show_main_content():
    """显示主要内容"""
    current_page = st.session_state.current_page
    
    try:
        if current_page == 'home':
            from modules.home import show_home_page
            show_home_page()
        elif current_page == 'adam':
            from modules.adam_module import show_adam_module
            show_adam_module()
        elif current_page == 'tfl':
            from modules.tfl_module import show_tfl_module
            show_tfl_module()
        elif current_page == 'csr':
            from modules.csr_module import show_csr_module
            show_csr_module()
        else:
            st.error(f"未知页面: {current_page}")
            st.session_state.current_page = 'home'
            st.rerun()
    
    except Exception as e:
        st.error(f"页面加载失败: {e}")
        st.write("**错误详情:**")
        st.code(str(e))
        
        if st.button("返回首页"):
            st.session_state.current_page = 'home'
            st.rerun()

# 主函数
def main():
    """主函数"""
    # 初始化
    init_session_state()
    
    # # 隐藏页面导航
    # hide_streamlit_navigation()
    
    # 显示侧边栏
    show_sidebar()
    
    # 显示主要内容
    show_main_content()
    
    # 底部信息
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666; font-size: 12px;'>"
        "临床试验数据统计分析平台 v2.0 | 基于AI的智能化数据处理系统"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
