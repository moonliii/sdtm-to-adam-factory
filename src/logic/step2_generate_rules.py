from typing import Dict, List, Callable
from src.utils.llm_handler import call_llm
from src.utils.rag_system import RAGSystem
from config import CHAT_MODEL_NAME
import json

class ADaMRuleExpert:
    """ADaM规则生成专家，内置标准推导规则"""
    
    # 标准规则模板
    STANDARD_RULES = {
        'USUBJID': "直接从SDTM.DM数据集复制USUBJID变量",
        'STUDYID': "直接从SDTM.DM数据集复制STUDYID变量", 
        'AGE': "从SDTM.DM获取BRTHDTC和RFSTDTC，计算年龄：floor((RFSTDTC - BRTHDTC) / 365.25)",
        'SEX': "直接从SDTM.DM数据集复制SEX变量",
        'RACE': "直接从SDTM.DM数据集复制RACE变量",
        'ARM': "直接从SDTM.DM数据集复制ARM变量",
        'TRT01A': "从SDTM.EX数据集获取实际治疗信息，取第一次给药的EXTRT",
        'RFSTDTC': "直接从SDTM.DM数据集复制RFSTDTC变量",
        'PARAM': "从对应的SDTM数据集获取测试名称（如LB.LBTEST, VS.VSTEST）",
        'PARAMCD': "从对应的SDTM数据集获取测试代码（如LB.LBTESTCD, VS.VSTESTCD）",
        'AVAL': "从对应的SDTM数据集获取数值结果（如LB.LBSTRESN, VS.VSSTRESN）",
        'ADT': "从对应的SDTM数据集获取日期（如LB.LBDT, VS.VSDT）",
        'VISIT': "从对应的SDTM数据集获取访问信息（如LB.VISIT, VS.VISIT）",
        'ASTDT': "从对应的SDTM数据集获取开始日期（如AE.AESTDT, CM.CMSTDT）",
        'AENDT': "从对应的SDTM数据集获取结束日期（如AE.AEENDT, CM.CMENDT）"
    }
    
    def get_rule_for_variable(self, var_name: str, adam_dataset: str, available_sdtm: Dict[str, List[str]]) -> str:
        """为单个变量生成规则"""
        
        # 1. 检查是否有标准规则
        if var_name in self.STANDARD_RULES:
            base_rule = self.STANDARD_RULES[var_name]
            
            # 2. 验证SDTM数据可用性并调整规则
            if var_name in ['PARAM', 'PARAMCD', 'AVAL', 'ADT', 'VISIT']:
                # BDS变量需要确定具体的SDTM域
                if adam_dataset == 'ADLB' and 'LB' in available_sdtm:
                    return base_rule.replace('对应的SDTM数据集', 'SDTM.LB')
                elif adam_dataset == 'ADVS' and 'VS' in available_sdtm:
                    return base_rule.replace('对应的SDTM数据集', 'SDTM.VS')
                elif adam_dataset == 'ADEG' and 'EG' in available_sdtm:
                    return base_rule.replace('对应的SDTM数据集', 'SDTM.EG')
            
            elif var_name in ['ASTDT', 'AENDT']:
                # OCCDS变量需要确定具体的SDTM域
                if adam_dataset == 'ADAE' and 'AE' in available_sdtm:
                    return base_rule.replace('对应的SDTM数据集', 'SDTM.AE')
                elif adam_dataset == 'ADCM' and 'CM' in available_sdtm:
                    return base_rule.replace('对应的SDTM数据集', 'SDTM.CM')
            
            return base_rule
        
        # 3. 对于非标准变量，返回通用规则（标记需要LLM处理）
        return f"需要为{var_name}定义具体的推导规则，请参考{adam_dataset}的业务逻辑"

def get_mapping_rules(
    rag_system: RAGSystem,
    sdtm_definitions_str: str,
    approved_variables: List[Dict],
    available_sdtm_columns: Dict[str, List[str]],
    on_progress: Callable[[int, int], None] = None
) -> Dict[str, str]:
    """改进的规则生成 - 专家系统 + 精准LLM"""
    
    expert = ADaMRuleExpert()
    all_rules = {}
    total_vars = len(approved_variables)
    
    # 推断ADaM数据集类型（从第一个变量的上下文推断）
    adam_dataset = "ADSL"  # 默认值
    if approved_variables:
        first_var = approved_variables[0].get('variable', '')
        if any(v in first_var for v in ['PARAM', 'AVAL', 'ADT']):
            adam_dataset = "ADLB"  # 或其他BDS
        elif any(v in first_var for v in ['ASTDT', 'AENDT']):
            adam_dataset = "ADAE"  # 或其他OCCDS
    
    for i, var_info in enumerate(approved_variables):
        var_name = var_info['variable']
        
        # 1. 尝试使用专家规则
        rule = expert.get_rule_for_variable(var_name, adam_dataset, available_sdtm_columns)
        
        # 2. 对于复杂变量，使用精准的LLM查询
        if "需要为" in rule and "定义具体的推导规则" in rule:
            rule = _generate_custom_rule(var_name, adam_dataset, available_sdtm_columns, rag_system)
        
        all_rules[var_name] = rule
        
        # 更新进度
        if on_progress:
            on_progress(i + 1, total_vars)
    
    return all_rules

def _generate_custom_rule(var_name: str, adam_dataset: str, available_sdtm: Dict[str, List[str]], rag_system: RAGSystem) -> str:
    """为复杂变量生成自定义规则，增强上下文和精度"""
    
    # 1. 多角度检索相关信息
    contexts = [
        rag_system.search(f"{var_name} derivation calculation", k=2),
        rag_system.search(f"{adam_dataset} {var_name} definition", k=2),
        rag_system.search(f"how to derive {var_name} from SDTM", k=2)
    ]
    combined_context = " ".join(contexts)[:800]
    
    # 2. 分析可用的SDTM列
    available_columns = []
    for domain, cols in available_sdtm.items():
        available_columns.extend([f"{domain}.{col}" for col in cols[:10]])  # 限制数量避免过长
    
    # 3. 根据变量类型提供不同的提示策略
    if any(keyword in var_name.upper() for keyword in ['CHG', 'PCHG', 'BASE']):
        rule_type = "change_from_baseline"
        example = f"1. 从基线访问获取{var_name[:-3]}的基线值\n2. 从当前访问获取{var_name[:-3]}的当前值\n3. 计算变化值：{var_name} = 当前值 - 基线值"
    elif any(keyword in var_name.upper() for keyword in ['FL', 'FLAG']):
        rule_type = "flag_variable"
        example = f"1. 根据特定条件判断\n2. 如果满足条件，{var_name}='Y'\n3. 否则{var_name}='N'"
    elif 'DT' in var_name.upper():
        rule_type = "date_variable"
        example = f"1. 从相关SDTM域获取日期变量\n2. 转换为标准日期格式\n3. 赋值给{var_name}"
    else:
        rule_type = "general"
        example = f"1. 从相关SDTM域获取源数据\n2. 按业务逻辑处理\n3. 赋值给{var_name}"
    
    # 4. 构建中文增强提示词
    prompt = f"""作为临床数据专家，请为{adam_dataset}数据集中的ADaM变量'{var_name}'生成详细的推导规则。

**研究方案中的相关信息**：
{combined_context}

**可用SDTM数据列（示例）**：
{', '.join(available_columns[:20])}

**变量类型**：{rule_type}

**规则要求**：
1. 引用具体存在的SDTM域和变量
2. 适当处理缺失值情况
3. 提供逐步的逻辑步骤
4. 考虑数据类型一致性
5. 符合CDISC ADaM标准

**{rule_type}类型示例格式**：
{example}

**请生成{var_name}的具体规则**："""

    try:
        response = call_llm(prompt, is_json_output=False, model_name=CHAT_MODEL_NAME)
        
        # 清理和验证响应
        rule = response.strip()
        if len(rule) < 20:  # 太短的规则可能有问题
            rule = f"需要为{var_name}定义具体的推导规则。请参考{adam_dataset}的业务逻辑和可用的SDTM数据。"
        
        return rule
        
    except Exception as e:
        return f"为{var_name}生成规则时出错：{str(e)}。请手动定义推导逻辑。"

