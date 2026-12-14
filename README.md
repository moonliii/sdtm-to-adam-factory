# 临床试验数据统计分析平台

AI 驱动的临床试验数据自动化处理与分析平台，支持 SDTM → ADaM 转换、TFL 生成和 CSR 报告撰写。

## 功能模块

- **SDTM → ADaM 转换**：基于 LLM 的 5 步流程（范围界定 → 变量选择 → 规则生成 → 代码生成 → 执行验证）
- **TFL 生成**：从 ADaM 数据集生成统计表格、图表和清单
- **CSR 报告**：遵循 ICH E3/E6 规范的临床研究报告自动生成

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
export DASHSCOPE_API_KEY=your_dashscope_key      # Qwen 模型 API
export OPENROUTER_API_KEY=your_openrouter_key    # 代码生成模型 API
```

### 3. 启动应用

```bash
python run_new.py
```

或直接运行：

```bash
streamlit run app_new.py
```

## 项目结构

```
├── app_new.py              # Streamlit 入口
├── run_new.py              # 启动脚本
├── config.py               # 配置文件
├── requirements.txt        # 依赖列表
├── core/                   # 核心抽象（项目管理、模块基类）
├── modules/                # Streamlit UI 页面
├── src/logic/              # 业务逻辑（各步骤实现）
│   ├── csr/                # CSR 报告生成
│   └── prompts/            # LLM 提示词模板
├── src/utils/              # 工具函数（LLM 调用、RAG、解析器等）
├── data/config/adam/       # ADaM 转换策略配置
├── data/knowledge_base/    # 规范文件
│   ├── adam_specs/         # ADaM 数据集规范（Excel）
│   └── csr_specs/          # CSR 监管指南（ICH E3, E6 等）
```

## Demo 模式

无需 API 调用，使用本地模拟数据运行：

```bash
export DEMO_MODE=1
python run_new.py
```

## 技术栈

- Python 3.9+
- Streamlit
- DashScope (Qwen) / OpenRouter
- FAISS + Pandas + PyMuPDF

## License

MIT
