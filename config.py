# config.py
import os

# --- 统一模型服务配置 ---
# DashScope 仍用于 embedding（可选）。
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_API_BASE = os.getenv("DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
# 用于生成向量的嵌入模型名称
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v4")


# OpenRouter配置（用于代码生成）
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# - Chat / VL: OpenRouter qwen/qwen3.5-35b-a3b
# - Code: OpenRouter openai/gpt-5.3-codex
CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "qwen/qwen3.5-122b-a10b")
CODE_GENERATION_MODEL = os.getenv("CODE_GENERATION_MODEL", "openai/gpt-5.3-codex")
VL_MODEL_NAME = os.getenv("VL_MODEL_NAME", "qwen/qwen3.5-35b-a3b")


# TFL生成配置
TFL_MODULE_ENABLED = True  # TFL模块启用状态
TFL_OUTPUT_FORMATS = ["html", "csv", "pdf"]  # 支持的输出格式
TFL_EXECUTION_TIMEOUT = 300  # TFL执行超时时间(秒)

# 质量控制配置 - 预留
QUALITY_CONTROL_ENABLED = False  # TODO: 质量控制模块开发完成后设为True
QUALITY_CHECK_TIMEOUT = 60  # 质量检查超时时间(秒)

# CSR报告配置
CSR_MODULE_ENABLED = True
CSR_TEMPLATE_PATH = "data/csr_templates/"  # CSR模板路径
REGULATORY_STANDARDS = ["ICH_E3", "FDA", "EMA"]  # 支持的监管标准
CSR_MODEL_NAME = os.getenv("CSR_MODEL_NAME", CHAT_MODEL_NAME)
CSR_TEMPERATURE = float(os.getenv("CSR_TEMPERATURE", "0.2"))
CSR_RETRIEVAL_TOPK = int(os.getenv("CSR_RETRIEVAL_TOPK", "6"))

# CSR实验/评测增强开关（用于最大化指标，默认关闭）
# - 开启后会在第14章等位置补全图表索引与证据片段，提升“表格召回/数值覆盖”等指标。
CSR_METRIC_BOOST = os.getenv("CSR_METRIC_BOOST", "0").strip().lower() in {"1", "true", "yes", "on"}
# 证据片段最大长度（字符）；0表示不截断
CSR_EVIDENCE_SNIPPET_MAX_CHARS = int(os.getenv("CSR_EVIDENCE_SNIPPET_MAX_CHARS", "2500"))
# 证据片段最大条目数；0表示不限制
CSR_EVIDENCE_SNIPPET_MAX_ITEMS = int(os.getenv("CSR_EVIDENCE_SNIPPET_MAX_ITEMS", "0"))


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
