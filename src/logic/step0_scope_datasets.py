import json
from typing import List, Dict
import re

from src.utils.llm_handler import call_llm
from src.utils.rag_system import RAGSystem
from config import CHAT_MODEL_NAME 

def robust_json_loads(json_string: str) -> List[Dict]:
    """
    一个健壮的JSON解析器，用于处理LLM可能返回的、不纯净的JSON字符串。
    """
    if not isinstance(json_string, str):
        # 如果输入已经是Python对象，直接返回
        if isinstance(json_string, (list, dict)):
             return json_string
        raise TypeError(f"Expected a string, but got {type(json_string)}")

    # 尝试从Markdown代码块中提取
    match = re.search(r'```(json)?\s*([\s\S]*?)\s*```', json_string)
    if match:
        json_string = match.group(2)

    # 查找第一个 '{' 或 '['
    start_brace = json_string.find('{')
    start_bracket = json_string.find('[')

    if start_brace == -1 and start_bracket == -1:
        raise json.JSONDecodeError("在字符串中未找到JSON对象或数组的起始符号。", json_string, 0)

    # 确定JSON内容的起始位置
    start_pos = -1
    if start_brace != -1 and start_bracket != -1:
        start_pos = min(start_brace, start_bracket)
    elif start_brace != -1:
        start_pos = start_brace
    else:
        start_pos = start_bracket

    # 尝试从起始位置解码
    json_substring = json_string[start_pos:]
    try:
        decoder = json.JSONDecoder()
        parsed_data, _ = decoder.raw_decode(json_substring)
        return parsed_data
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"从提取的子字符串中解码JSON失败。错误: {e.msg}", json_string, e.pos)

def get_adam_generation_plan(
    rag_system: RAGSystem,
    sdtm_definitions_str: str,
    available_sdtm_domains: List[str] # 接收用户实际上传的SDTM域名列表
) -> List[Dict]:
    """
    系统的“总规划师”。分析所有可用信息，生成一个完整的ADaM创建计划。
    这是一个数据驱动的决策过程。
    """
    
    # 1. 首先，通过RAG从SAP中检索高层级的分析目标
    sap_context_query = "这个临床试验的主要分析目标是什么？包括但不限于安全性分析、有效性分析、生存期分析、实验室检查分析、不良事件分析等。"
    sap_context = rag_system.search(sap_context_query, k=5)

    # 2. 构建一个高度智能的、数据驱动的提示词
    prompt = f"""
你是一位拥有20年经验的顶尖临床数据策略师和统计程序员，精通CDISC标准，特别是ADaM的实施。
你的任务是为一个新的临床试验项目制定一份完整的“ADaM数据集创建计划”。

你的决策必须严格基于以下三份核心材料：
---
# 背景材料 1: 用户实际拥有的SDTM数据集列表 (最关键的依据)
这是一个该项目实际拥有的、可用于生成ADaM的SDTM数据集的域名列表。任何计划生成的ADaM，其主要源数据集必须在此列表中。
可用SDTM域名: {', '.join(available_sdtm_domains)}
---
# 背景材料 2: 研究方案(SAP)中的关键分析目标 (需求)
这是从研究方案中提取的关键信息，描述了计划进行的分析类型。
{sap_context}
---
# 背景材料 3: SDTM数据集中所有变量的详细定义 (技术规范)
这是从Define.xml中解析出的所有潜在SDTM数据集及其变量的完整描述。
{sdtm_definitions_str}
---

# 你的思考框架与任务

现在，请遵循以下严谨的、数据驱动的推理流程，来制定这份计划：

1.  **ADaM结构原则**: 你需要运用你对ADaM三大数据结构（ADSL, BDS, OCCDS）的内置知识。
    * **ADSL**: 受试者级别，每个受试者一条记录，是所有其他ADaM的基础。因此，**ADSL必须且总是被包含在计划的第一项**。其主要源是DM。
    * **BDS (基础数据结构)**: 结果类数据，如ADLB, ADVS。通常，一个BDS数据集（如ADLB）直接对应一个同名的主要源SDTM数据集（LB）。
    * **OCCDS (事件发生数据结构)**: 事件类数据，如ADAE, ADCM。同样，一个OCCDS数据集（如ADAE）直接对应一个同名的主要源SDTM数据集（AE）。

2.  **决策逻辑 (必须严格遵守)**: 对于除ADSL外的每一个潜在的ADaM数据集（如ADAE, ADLB等），你必须进行**双重验证**来决定是否需要创建它：
    * **条件一 (数据可用性)**: 创建它所必需的主要源SDTM数据集，是否在“背景材料1”的**可用SDTM域名列表**中？ (例如，要创建ADAE，列表中必须有'AE')。
    * **条件二 (分析必要性)**: 在“背景材料2”的研究方案摘要中，是否有证据表明需要进行与该数据集相关的分析？(例如，要创建ADAE，SAP中应提到“安全性分析”或“不良事件分析”)。
    * **最终决策**: **只有当上述两个条件同时满足时**，你才能将这个ADaM数据集加入到最终的计划中。

3.  **输出格式**: 你的最终输出**必须**是一个纯粹的、不含任何解释性文字的JSON数组。数组中的每个对象都代表一个计划生成的ADaM数据集，且必须包含以下所有键：
    * `adam_dataset`: (string) 目标ADaM数据集的名称 (例如, "ADSL", "ADAE")。
    * `adam_class`: (string) 该数据集所属的ADaM结构类别 ("ADSL", "BDS", 或 "OCCDS")。
    * `required_sdtm`: (list of strings) 创建此ADaM所需的主要SDTM源数据集列表。
    * `dependencies`: (list of strings) 创建此ADaM所需的前置ADaM数据集列表 (例如，BDS和OCCDS都依赖 "ADSL")。
    * `reason`: (string) 一个简明扼要的、结合了数据可用性和分析必要性的推荐理由。

# 任务开始
请现在开始你的分析，并生成这份ADaM创建计划。

"""
    
    # 调用LLM并进行健壮的JSON解析
    response = call_llm(prompt, is_json_output=True, model_name=CHAT_MODEL_NAME)
    
    try:
        plan = robust_json_loads(response)
        if not isinstance(plan, list):
             # 如果解析后不是列表，尝试从字典中提取
             if isinstance(plan, dict) and 'plan' in plan and isinstance(plan['plan'], list):
                 plan = plan['plan']
             else:
                 raise ValueError("解析后的JSON根对象不是一个列表。")
        return plan
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        print(f"解析ADaM生成计划失败: {e}")
        print(f"原始LLM输出: {response}")
        # 返回一个包含错误信息的默认计划，以便UI可以显示问题
        return [{
            "adam_dataset": "ERROR",
            "adam_class": "ERROR",
            "required_sdtm": [],
            "dependencies": [],
            "reason": f"无法解析LLM的响应。错误: {e}. 请检查LLM输出或重试。"
        }]
