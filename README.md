# 🏭 ADaM 数据集生成工厂

一个基于AI的智能临床试验数据转换系统，自动将SDTM（Study Data Tabulation Model）标准数据转换为ADaM（Analysis Data Model）标准数据集。

## 🎯 项目概述

### 核心功能
- **智能规划**：自动分析SAP文档，生成ADaM数据集创建计划
- **变量选择**：结合标准ADaM变量库和项目特异性需求，智能选择所需变量
- **规则生成**：AI生成数据映射和推导规则
- **代码生成**：自动生成Python数据转换代码
- **安全执行**：在隔离环境中执行代码并生成最终数据集

### 技术特点
- 🤖 **AI驱动**：使用通义千问大模型进行智能分析
- 📚 **RAG检索**：基于FAISS的文档检索增强生成
- 🛡️ **健壮解析**：智能JSON解析和错误修复
- 🎨 **友好界面**：Streamlit构建的直观Web界面
- 📊 **多格式支持**：支持SAS7BDAT、XPT等临床数据格式

## 🏗️ 系统架构

```
ADaM Factory
├── 智能规划层 (step0) - 分析SAP，制定转换计划
├── 变量选择层 (step1) - 标准变量库 + AI识别
├── 规则生成层 (step2) - 专家规则 + AI推导
├── 代码生成层 (step3) - 自动生成Python代码
└── 执行引擎层 (step4) - 安全执行和验证
```

## 📋 系统要求

### 环境要求
- Python 3.8+
- 8GB+ RAM（推荐16GB）
- 2GB+ 磁盘空间

### 依赖库
- streamlit
- pandas
- openai
- pyreadstat
- faiss-cpu
- PyMuPDF
- lxml

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd sdtm_to_adam_demo

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置API密钥

```bash
# 设置通义千问API密钥
export DASHSCOPE_API_KEY="your-dashscope-api-key"

# 可选：自定义API配置
export DASHSCOPE_API_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"
export CHAT_MODEL_NAME="qwen-plus"
export CODE_GENERATION_MODEL="qwen-coder-plus"
export EMBEDDING_MODEL_NAME="text-embedding-v4"
```

### 3. 启动应用

```bash
streamlit run app.py
```

应用将在 `http://localhost:8501` 启动。

## 📖 使用指南

### 第一步：准备数据文件

1. **SAP文档** (PDF格式)
   - 统计分析计划文档
   - 包含研究目标和分析需求

2. **Define.xml** (XML格式)
   - SDTM数据定义文件
   - 包含所有变量的详细定义

3. **SDTM数据集** (SAS7BDAT格式)
   - 一个或多个SDTM域数据文件
   - 如：DM.sas7bdat, AE.sas7bdat, LB.sas7bdat等

### 第二步：上传文件并生成计划

1. 在Web界面上传所需文件
2. 点击"开始智能分析"
3. 系统将自动：
   - 解析SAP文档内容
   - 分析SDTM数据结构
   - 生成ADaM创建计划

### 第三步：执行数据转换

1. 审核并编辑生成的计划
2. 选择要生成的ADaM数据集
3. 系统将逐步执行：
   - 变量选择和确认
   - 推导规则生成
   - Python代码生成
   - 代码执行和验证

### 第四步：下载结果

- 预览生成的ADaM数据集
- 下载CSV格式的最终结果

## 🔧 高级配置

### 自定义模型配置

在 `config.py` 中修改模型设置：

```python
# 聊天模型
CHAT_MODEL_NAME = "qwen-plus"

# 代码生成模型  
CODE_GENERATION_MODEL = "qwen-coder-plus"

# 嵌入模型
EMBEDDING_MODEL_NAME = "text-embedding-v4"
```

### 知识库扩展

在 `data/knowledge_base/adam_specs/` 目录下添加ADaM规范文件：

```
adam_specs/
├── adsl.xlsx    # ADSL变量规范
├── bds.xlsx     # BDS变量规范
└── occds_spec.xlsx  # OCCDS变量规范
```

## 🐳 Docker部署

### 构建镜像

```bash
# 创建Dockerfile
cat > Dockerfile << EOF
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
EOF

# 构建镜像
docker build -t adam-factory .
```

### 运行容器

```bash
docker run -d \
  -p 8501:8501 \
  -e DASHSCOPE_API_KEY="your-api-key" \
  -v $(pwd)/data:/app/data \
  --name adam-factory \
  adam-factory
```

## ☁️ 云端部署

### Streamlit Cloud

1. 将代码推送到GitHub
2. 在 [Streamlit Cloud](https://streamlit.io/cloud) 创建应用
3. 在Secrets中配置API密钥：
   ```toml
   DASHSCOPE_API_KEY = "your-api-key"
   ```

### 其他云平台

- **AWS**: 使用ECS或Lambda部署
- **Azure**: 使用Container Instances
- **Google Cloud**: 使用Cloud Run

## 📁 项目结构

```
sdtm_to_adam_demo/
├── app.py                      # 主应用入口
├── config.py                   # 配置文件
├── requirements.txt            # 依赖列表
├── README.md                   # 项目文档
├── data/                       # 数据目录
│   ├── knowledge_base/         # 知识库
│   │   └── adam_specs/         # ADaM规范文件
│   └── user_uploads/           # 用户上传文件
├── src/                        # 源代码
│   ├── logic/                  # 核心逻辑
│   │   ├── step0_scope_datasets.py    # 智能规划
│   │   ├── step1_select_variables.py  # 变量选择
│   │   ├── step2_generate_rules.py    # 规则生成
│   │   ├── step3_generate_code.py     # 代码生成
│   │   └── step4_execute_code.py      # 代码执行
│   └── utils/                  # 工具模块
│       ├── rag_system.py       # RAG检索系统
│       ├── llm_handler.py      # LLM调用处理
│       ├── structured_parser.py # 结构化解析
│       ├── robust_json_parser.py # JSON解析
│       └── variable_validator.py # 变量验证
└── evaluation/                 # 评估模块
    ├── datasets/               # 测试数据集
    └── manual_evaluation/      # 手动评估
```

## 🔍 支持的数据格式

### 输入格式
- **SAP文档**: PDF
- **数据定义**: Define.xml
- **SDTM数据**: SAS7BDAT, XPT

### 输出格式
- **ADaM数据**: CSV, DataFrame

### 支持的ADaM结构
- **ADSL**: 受试者级别数据
- **BDS**: 基础数据结构（如ADLB, ADVS, ADEG）
- **OCCDS**: 事件发生数据结构（如ADAE, ADCM, ADEX）

## 🛠️ 故障排除

### 常见问题

**Q: API调用失败**
```bash
# 检查API密钥设置
echo $DASHSCOPE_API_KEY

# 测试网络连接
curl -H "Authorization: Bearer $DASHSCOPE_API_KEY" \
     https://dashscope.aliyuncs.com/compatible-mode/v1/models
```

**Q: 内存不足**
```bash
# 增加虚拟内存或使用更小的模型
export CHAT_MODEL_NAME="qwen-turbo"
```

**Q: 文件上传失败**
```bash
# 检查文件权限和大小
ls -la data/user_uploads/
```

### 日志调试

启用详细日志：
```bash
export STREAMLIT_LOGGER_LEVEL=debug
streamlit run app.py
```

## 🤝 贡献指南

1. Fork项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 📞 支持与联系

- **问题反馈**: 在GitHub Issues中提交
- **功能建议**: 通过Pull Request提交
- **技术讨论**: 在Discussions中参与

## 🔄 版本历史

### v1.0.0 (当前版本)
- ✅ 完整的SDTM到ADaM转换流程
- ✅ AI驱动的智能分析和代码生成
- ✅ Web界面和用户友好的操作流程
- ✅ 支持多种ADaM数据结构
- ✅ 健壮的错误处理和自动修复

---

**开始使用ADaM Factory，让AI为您的临床数据分析工作提速！** 🚀