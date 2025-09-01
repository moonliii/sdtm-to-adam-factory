import re
from typing import List, Dict, Any

def validate_and_fix_variables(variables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """验证并修复变量列表，确保符合ADaM标准"""
    
    valid_variables = []
    
    for var in variables:
        if not isinstance(var, dict) or 'variable' not in var:
            continue
            
        var_name = var['variable']
        
        # 检查是否是有效的ADaM变量名
        if is_valid_adam_variable(var_name):
            valid_variables.append(var)
        else:
            # 尝试修复中文或无效变量名
            fixed_name = fix_variable_name(var_name)
            if fixed_name:
                var['variable'] = fixed_name
                var['reason'] = f"修正变量名: {var.get('reason', '')}"
                valid_variables.append(var)
    
    return valid_variables

def is_valid_adam_variable(var_name: str) -> bool:
    """检查是否是有效的ADaM变量名"""
    
    # ADaM变量名规则：
    # 1. 只能包含大写字母、数字、下划线
    # 2. 长度不超过32个字符
    # 3. 必须以字母开头
    
    if not isinstance(var_name, str):
        return False
        
    if len(var_name) > 32:
        return False
        
    if not re.match(r'^[A-Z][A-Z0-9_]*$', var_name):
        return False
        
    return True

def fix_variable_name(var_name: str) -> str:
    """尝试修复无效的变量名"""
    
    # 常见中文到英文的映射
    chinese_mapping = {
        '死亡日期': 'DTHDTC',
        '最后一次存活日期': 'LSTALVDT', 
        '随机日期': 'RANDDT',
        '因毒性或其他原因终止治疗': 'DCTREAS',
        '最后一次影像学检查日期': 'LSTIMGDT',
        '总生存期': 'OS',
        '无进展生存期': 'PFS',
        '客观缓解率': 'ORR',
        '疾病控制率': 'DCR',
        '生物标志物': 'BIOMARK1',
        '亚组分析': 'SUBGRP1'
    }
    
    # 直接映射
    if var_name in chinese_mapping:
        return chinese_mapping[var_name]
    
    # 如果包含中文，返回None（无法修复）
    if re.search(r'[\u4e00-\u9fff]', var_name):
        return None
        
    # 尝试转换为大写并移除无效字符
    fixed = re.sub(r'[^A-Z0-9_]', '', var_name.upper())
    
    # 确保以字母开头
    if fixed and not fixed[0].isalpha():
        fixed = 'VAR' + fixed
        
    # 限制长度
    if len(fixed) > 32:
        fixed = fixed[:32]
        
    return fixed if is_valid_adam_variable(fixed) else None