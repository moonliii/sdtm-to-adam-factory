#!/usr/bin/env python3
"""
临床数据分析平台 v2.0 启动脚本
"""

import os
import sys
import subprocess

def check_dependencies():
    """检查依赖"""
    try:
        import streamlit
        import pandas
        import openai
        print("核心依赖检查通过")
        return True
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("请运行: pip install -r requirements.txt")
        return False

def check_environment():
    """检查环境变量"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("警告: 未设置 DASHSCOPE_API_KEY 环境变量")
        print("部分AI功能可能无法使用")
        return False
    else:
        print("API密钥配置正确")
        return True

def create_directories():
    """创建必要目录"""
    dirs = [
        "data/projects",
        "data/user_uploads", 
        "data/knowledge_base"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("目录结构创建完成")

def main():
    """主函数"""
    print("临床数据分析平台 v2.0")
    print("=" * 40)
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    # 检查环境
    check_environment()
    
    # 创建目录
    create_directories()
    
    print("\n启动应用...")
    print("访问地址: http://localhost:8501")
    print("按 Ctrl+C 停止应用")
    print("-" * 40)
    
    # 启动Streamlit应用
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app_new.py",
            "--server.address", "0.0.0.0",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n应用已停止")
    except Exception as e:
        print(f"启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()