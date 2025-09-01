# config.py
import os

# --- 统一模型服务配置 (通义千问 DashScope) ---
# 请设置您的DashScope API密钥 (来自阿里云)
# 终端命令: export DASHSCOPE_API_KEY="sk-xxxxxxxx"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") 
# DashScope的OpenAI兼容模式端点
DASHSCOPE_API_BASE = os.getenv("DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

# 用于聊天/生成的模型名称
CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "qwen-plus") 

# 用于生成向量的嵌入模型名称
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v4")

# 代码生成专用模型
CODE_GENERATION_MODEL = os.getenv("CODE_GENERATION_MODEL", "qwen-coder-plus")


# --- 文件路径部分 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 知识库主目录
KB_PATH = os.path.join(BASE_DIR, "data", "knowledge_base")
# ADaM规范文件目录
ADAM_SPECS_PATH = os.path.join(KB_PATH, "adam_specs")
# 用户上传文件和生成的索引的目录
USER_UPLOADS_DIR = os.path.join(BASE_DIR, "data", "user_uploads")
FAISS_INDEX_DIR = os.path.join(USER_UPLOADS_DIR, "faiss_index")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
FAISS_INDEX_PATH = os.path.join(FAISS_INDEX_DIR, "project_index.faiss")

