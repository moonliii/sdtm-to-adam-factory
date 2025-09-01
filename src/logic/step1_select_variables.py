from typing import List, Dict, Set
from src.utils.llm_handler import call_llm
from src.utils.rag_system import RAGSystem
from config import CHAT_MODEL_NAME
import json

class VariableSelector:
    """变量选择器，结合标准变量和动态分析"""
    
    # 完整的变量库
    VARIABLE_LIBRARY = {
        'ADSL': {
            'core': ['USUBJID', 'STUDYID', 'SITEID', 'AGE', 'SEX', 'RACE'],
            'treatment': ['ARM', 'TRT01P', 'TRT01A', 'TRT01PN', 'TRT01AN'],
            'dates': ['RFSTDTC', 'RFENDTC', 'RFXSTDTC', 'RFXENDTC', 'RFICDTC'],
            'flags': ['SAFFL', 'ITTFL', 'EFFFL', 'COMP24FL', 'DTHFL'],
            'demographics': ['ETHNIC', 'COUNTRY', 'REGION1', 'AGEGR1', 'AGEGR1N'],
            'derived': ['DTHCAT', 'DTHDTC', 'DURDIS', 'DURDSGR1']
        },
        'BDS': {
            'core': ['USUBJID', 'STUDYID', 'PARAM', 'PARAMCD', 'AVAL', 'AVALU'],
            'timing': ['ADT', 'ADTM', 'ADY', 'VISIT', 'VISITNUM', 'VISITDY'],
            'analysis': ['BASE', 'BASETYPE', 'CHG', 'PCHG', 'SHIFT1'],
            'flags': ['ABLFL', 'ANL01FL', 'ANL02FL', 'DTYPE'],
            'categories': ['ACAT', 'ACATN', 'ATPT', 'ATPTN'],
            'quality': ['QNAM', 'QVAL', 'QLABEL', 'QORIG']
        },
        'OCCDS': {
            'core': ['USUBJID', 'STUDYID', 'ASTDT', 'ASTDTM', 'ASTTMF'],
            'timing': ['AENDT', 'AENDTM', 'AENTMF', 'ADUR', 'ADY', 'AENDY'],
            'flags': ['AOCCFL', 'AOCCSFL', 'TRTEMFL', 'TRTSDT', 'TRTSDTM'],
            'categories': ['ACAT', 'ACATN', 'ASEV', 'ASEVN'],
            'relationships': ['AREL', 'ARELN', 'AACT', 'AACTN']
        }
    }
    
    def __init__(self):
        pass
    
    def select_variables(self, target_dataset: str, available_sdtm: Dict[str, List[str]], sap_context: str = "") -> List[Dict]:
        """选择变量，结合标准集和分析需求"""
        
        # 1. 确定数据集类型
        dataset_type = self._get_dataset_type(target_dataset)
        
        # 2. 获取基础变量集
        base_vars = self._get_base_variables(dataset_type)
        
        # 3. 基于SDTM可用性筛选
        available_vars = self._filter_by_sdtm_availability(base_vars, available_sdtm, target_dataset)
        
        # 4. 基于分析需求调整
        final_vars = self._adjust_by_analysis_needs(available_vars, sap_context, target_dataset)
        
        return final_vars
    
    def _get_dataset_type(self, dataset_name: str) -> str:
        """确定数据集类型"""
        if dataset_name == 'ADSL':
            return 'ADSL'
        elif dataset_name in ['ADAE', 'ADCM', 'ADEX']:
            return 'OCCDS'
        else:
            return 'BDS'
    
    def _get_base_variables(self, dataset_type: str) -> Dict[str, List[str]]:
        """获取基础变量集"""
        return self.VARIABLE_LIBRARY.get(dataset_type, {})
    
    def _filter_by_sdtm_availability(self, var_groups: Dict[str, List[str]], available_sdtm: Dict[str, List[str]], target_dataset: str) -> List[Dict]:
        """基于SDTM可用性筛选变量"""
        
        # SDTM到ADaM的映射检查
        sdtm_support = {
            'USUBJID': 'DM' in available_sdtm,
            'AGE': 'DM' in available_sdtm,
            'SEX': 'DM' in available_sdtm,
            'RACE': 'DM' in available_sdtm,
            'ARM': 'DM' in available_sdtm,
            'PARAM': any(d in available_sdtm for d in ['LB', 'VS', 'EG']),
            'AVAL': any(d in available_sdtm for d in ['LB', 'VS', 'EG']),
            'ASTDT': any(d in available_sdtm for d in ['AE', 'CM', 'EX']),
            'RFSTDTC': 'DM' in available_sdtm,
            'TRT01A': any(d in available_sdtm for d in ['EX', 'DM'])
        }
        
        result = []
        
        # 核心变量（必需）
        for var in var_groups.get('core', []):
            has_support = sdtm_support.get(var, True)
            result.append({
                'variable': var,
                'required': True,
                'reason': f'{target_dataset}核心变量' + ('，有SDTM数据支持' if has_support else '，需要推导生成')
            })
        
        # 其他类别变量（条件性）
        for category, vars_list in var_groups.items():
            if category == 'core':
                continue
                
            for var in vars_list:
                has_support = sdtm_support.get(var, True)
                # 只包含有数据支持的变量，或者是重要的衍生变量
                if has_support or var in ['CHG', 'PCHG', 'BASE', 'ADUR']:
                    result.append({
                        'variable': var,
                        'required': False,
                        'reason': f'{target_dataset}{category}变量' + ('，有SDTM数据支持' if has_support else '，需要推导生成')
                    })
        
        return result
    
    def _adjust_by_analysis_needs(self, variables: List[Dict], sap_context: str, target_dataset: str) -> List[Dict]:
        """基于分析需求调整变量重要性"""
        
        # 分析关键词映射
        analysis_keywords = {
            'baseline': ['BASE', 'BASETYPE', 'ABLFL'],
            'change': ['CHG', 'PCHG'],
            'safety': ['SAFFL', 'TRTEMFL', 'DTHFL'],
            'efficacy': ['EFFFL', 'ANL01FL'],
            'visit': ['VISIT', 'VISITNUM', 'ADY'],
            'demographics': ['AGE', 'SEX', 'RACE', 'ETHNIC']
        }
        
        sap_lower = sap_context.lower()
        
        # 根据SAP内容调整变量重要性
        for var_info in variables:
            var_name = var_info['variable']
            
            # 检查是否在分析需求中提到
            for keyword, related_vars in analysis_keywords.items():
                if keyword in sap_lower and var_name in related_vars:
                    var_info['required'] = True
                    var_info['reason'] += f' (required for {keyword} analysis)'
                    break
        
        return variables

def get_variable_list(rag_system, sdtm_definitions_str, adam_spec_str, target_adam_dataset, available_sdtm_columns):
    """改进的变量选择：标准变量 + LLM识别项目特异性变量"""
    
    # 1. 获取标准变量集（作为基础）
    selector = VariableSelector()
    sap_context = rag_system.search(f"{target_adam_dataset} analysis requirements", k=3)
    standard_vars = selector.select_variables(target_adam_dataset, available_sdtm_columns, sap_context)
    
    # 2. 使用LLM识别项目特异性变量
    project_specific_vars = _identify_project_specific_variables(
        rag_system, sdtm_definitions_str, adam_spec_str, target_adam_dataset, available_sdtm_columns
    )
    
    # 3. 合并变量列表（去重）
    all_vars = _merge_variable_lists(standard_vars, project_specific_vars)
    
    return json.dumps(all_vars, indent=2)

def _identify_project_specific_variables(rag_system, sdtm_definitions_str, adam_spec_str, target_adam_dataset, available_sdtm_columns):
    """使用LLM识别项目特异性变量"""
    
    # 获取项目特定上下文
    project_context = rag_system.search(f"{target_adam_dataset} specific variables endpoints biomarkers subgroups", k=5)
    
    # 简化的SDTM信息
    sdtm_summary = "\n".join([f"- {domain}: {len(cols)} variables" for domain, cols in available_sdtm_columns.items()])
    
    # 精简的LLM提示词
    # 增强的项目上下文检索
    enhanced_context = rag_system.search(f"{target_adam_dataset} 终点 分析 变量 生物标志物 亚组", k=8)
    
    prompt = f"""作为临床数据专家，请为{target_adam_dataset}数据集识别项目特异性变量。

**重要：变量名必须是英文大写，符合CDISC ADaM标准**

**研究方案中的关键信息**：
{enhanced_context[:1200]}

**可用SDTM数据域**：
{sdtm_summary}

**ADaM规范参考**：
{adam_spec_str[:600] if adam_spec_str else '未提供规范文件'}

**分析任务**：
从研究方案中识别以下类型的特异性变量：
1. **主要/次要终点变量**：如AVAL, CHG, PCHG
2. **生物标志物变量**：如BIOMARK1, BIOMARK2
3. **亚组分析变量**：如SUBGRP1, SUBGRP2
4. **时间窗变量**：如AVISIT, AVISITN
5. **安全性特定变量**：如SAFFL, TRTEMFL

**输出JSON格式**（变量名必须是英文大写）：
[{{"variable": "BIOMARK1", "required": true, "reason": "主要生物标志物终点"}}]

如果没有发现特异性变量，返回[]。请仔细分析方案内容。"""
    
    try:
        response = call_llm(prompt, is_json_output=True, model_name=CHAT_MODEL_NAME)
        # 使用健壮的JSON解析
        from src.utils.robust_json_parser import safe_json_loads
        project_vars, success, error = safe_json_loads(response)
        
        if success and isinstance(project_vars, list):
            # 验证和修复变量名
            from src.utils.variable_validator import validate_and_fix_variables
            validated_vars = validate_and_fix_variables(project_vars)
            return validated_vars
        else:
            print(f"LLM项目变量识别失败: {error}")
            return []
            
    except Exception as e:
        print(f"LLM项目变量识别异常: {e}")
        return []

def _merge_variable_lists(standard_vars, project_vars):
    """合并标准变量和项目变量，去重"""
    
    # 标准变量名集合
    standard_names = {var['variable'] for var in standard_vars}
    
    # 合并列表
    merged = standard_vars.copy()
    
    # 添加非重复的项目变量
    for proj_var in project_vars:
        if isinstance(proj_var, dict) and 'variable' in proj_var:
            if proj_var['variable'] not in standard_names:
                merged.append(proj_var)
            else:
                # 如果变量已存在，但项目中标记为必需，则更新
                for std_var in merged:
                    if std_var['variable'] == proj_var['variable'] and proj_var.get('required', False):
                        std_var['required'] = True
                        std_var['reason'] += ' + 项目特定需求'
                        break
    
    return merged

