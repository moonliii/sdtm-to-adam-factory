from typing import Dict, List
from src.utils.llm_handler import call_llm
from config import CODE_GENERATION_MODEL
import ast
import re

def generate_python_function(
    rules: Dict[str, str],
    sdtm_domains: List[str],
    target_ds: str,
    adam_class: str,
    dependencies: List[str],
    sdtm_columns: Dict[str, List[str]]
) -> str:
    """最终版本：真正智能的代码生成"""
    
    func_name = f"transform_to_{target_ds.lower()}"
    
    # 分析可用的SDTM列
    available_cols = {}
    for domain, cols in sdtm_columns.items():
        available_cols[domain] = cols
    
    # 构建智能提示词
    prompt = f"""你是临床数据专家，请为{target_ds}数据集生成完整的Python转换函数。

**可用SDTM数据**：
{chr(10).join([f"- {domain}: {cols}" for domain, cols in available_cols.items()])}

**变量推导规则**：
{chr(10).join([f"- {var}: {rule}" for var, rule in rules.items()])}

**要求**：
1. 函数名必须是：{func_name}(sdtm_data{', ' + ', '.join([dep.lower() for dep in dependencies]) if dependencies else ''})
2. 处理所有可能的数据缺失情况
3. 使用安全的列访问方式
4. 确保返回的DataFrame行数一致
5. 包含完整的错误处理

**代码结构**：
```python
import pandas as pd
import numpy as np

def {func_name}(sdtm_data{', ' + ', '.join([dep.lower() for dep in dependencies]) if dependencies else ''}):
    # 创建基础DataFrame
    # 变量推导（根据规则实现）
    # 返回结果
```

请生成完整可执行的代码："""

    try:
        response = call_llm(prompt, is_json_output=False, model_name=CODE_GENERATION_MODEL)
        
        # 提取代码
        if "```python" in response:
            code = response.split("```python")[1].split("```")[0].strip()
        else:
            code = response.strip()
        
        # 验证代码
        if _validate_generated_code(code, func_name):
            return code
        else:
            return _generate_safe_fallback(target_ds, adam_class, rules, dependencies)
            
    except Exception as e:
        return _generate_safe_fallback(target_ds, adam_class, rules, dependencies)

def _validate_generated_code(code: str, expected_func_name: str) -> bool:
    """验证生成的代码"""
    try:
        # 语法检查
        ast.parse(code)
        
        # 检查函数名
        if expected_func_name not in code:
            return False
            
        # 检查基本结构
        if "def " not in code or "return " not in code:
            return False
            
        return True
    except:
        return False

def _generate_safe_fallback(target_ds: str, adam_class: str, rules: Dict[str, str], dependencies: List[str]) -> str:
    """生成安全的回退代码"""
    
    func_name = f"transform_to_{target_ds.lower()}"
    params = ["sdtm_data"] + [dep.lower() for dep in dependencies]
    
    # 确定主数据源
    if adam_class == "ADSL":
        primary_source = "DM"
    else:
        mapping = {"ADLB": "LB", "ADVS": "VS", "ADAE": "AE", "ADCM": "CM", "ADEG": "EG"}
        primary_source = mapping.get(target_ds, "DM")
    
    # 生成变量赋值
    var_assignments = []
    for var_name in rules.keys():
        if var_name == 'USUBJID':
            var_assignments.append(f"    if 'USUBJID' in base_df.columns:\n        result['USUBJID'] = base_df['USUBJID']\n    else:\n        result['USUBJID'] = range(len(base_df))")
        elif var_name in ['STUDYID', 'SEX', 'RACE', 'ARM']:
            var_assignments.append(f"    if '{var_name}' in base_df.columns:\n        result['{var_name}'] = base_df['{var_name}'].astype(str)\n    else:\n        result['{var_name}'] = ''")
        elif var_name == 'AGE':
            var_assignments.append(f"    if 'AGE' in base_df.columns:\n        result['{var_name}'] = pd.to_numeric(base_df['AGE'], errors='coerce').fillna(0).astype(int)\n    else:\n        result['{var_name}'] = 0")
        else:
            var_assignments.append(f"    result['{var_name}'] = ''  # TODO: 实现{var_name}")
    
    return f"""import pandas as pd
import numpy as np

def {func_name}({', '.join(params)}):
    try:
        # 获取基础数据
        if '{primary_source}' in sdtm_data and not sdtm_data['{primary_source}'].empty:
            base_df = sdtm_data['{primary_source}'].copy()
        else:
            return pd.DataFrame()
        
        # 创建结果DataFrame
        result = pd.DataFrame(index=base_df.index)
        
        # 变量赋值
{chr(10).join(var_assignments)}
        
        return result
        
    except Exception as e:
        print(f"Error in {func_name}: {{e}}")
        return pd.DataFrame()"""

# 添加修复函数
def fix_python_function(
    buggy_code: str,
    rules: Dict[str, str],
    error_message: str,
    sdtm_domains: List[str],
    target_ds: str,
    adam_class: str,
    dependencies: List[str],
    sdtm_columns: Dict[str, List[str]]
) -> str:
    """修复有问题的代码"""
    # 简单的修复策略：重新生成代码
    return generate_python_function(rules, sdtm_domains, target_ds, adam_class, dependencies, sdtm_columns)