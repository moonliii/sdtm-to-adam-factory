import os
from typing import Any, Dict, List, Optional

import lxml.etree as et
import pandas as pd

from config import ADAM_SPECS_PATH

def parse_define_xml_to_str(file_path: str) -> str:
    """
    解析define.xml文件，并将其内容格式化为一个对LLM友好的字符串。
    
    Args:
        file_path: define.xml文件的路径。

    Returns:
        一个包含所有数据集和变量定义的、格式化的字符串。
    """
    try:
        tree = et.parse(file_path)
        # 定义XML的命名空间，这对于使用XPath至关重要
        ns = {"odm": "http://www.cdisc.org/ns/odm/v1.3"}
        output_lines = ["# SDTM数据集和变量定义 (来自define.xml)\n"]
        
        # 遍历XML中所有的ItemGroupDef元素，它们代表了数据集
        for item_group in tree.xpath('//odm:ItemGroupDef', namespaces=ns):
            domain_name = item_group.get('Name')
            domain_label_node = item_group.find('odm:Description/odm:TranslatedText', namespaces=ns)
            domain_label = domain_label_node.text if domain_label_node is not None else "N/A"
            
            output_lines.append(f"## 数据集: {domain_name} ({domain_label})")
            
            # 遍历当前数据集中引用的所有变量 (ItemRef)
            for item_ref in item_group.xpath(f"odm:ItemRef", namespaces=ns):
                item_oid = item_ref.get('ItemOID')
                # 根据引用ID (ItemOID) 找到全局的变量定义 (ItemDef)
                item_def = tree.xpath(f"//odm:ItemDef[@OID='{item_oid}']", namespaces=ns)
                if item_def:
                    item = item_def[0]
                    var_name = item.get('Name')
                    label_node = item.find('odm:Description/odm:TranslatedText', namespaces=ns)
                    var_label = label_node.text if label_node is not None else "No label"
                    output_lines.append(f"- {var_name}: {var_label}")
            output_lines.append("") # 添加空行以增加可读性

        return "\n".join(output_lines)
    except Exception as e:
        return f"解析define.xml失败: {e}"

def _normalize_col_name(name: str) -> str:
    """列名标准化：移除空白/换行并转小写，便于兼容不同版本规范模板。"""
    return "".join(str(name).strip().lower().split())


def _pick_first(row: Dict[str, Any], aliases: List[str]) -> str:
    """从行字典中按候选别名取第一个非空值。"""
    for alias in aliases:
        value = row.get(alias)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return ""


def parse_adam_spec_to_str(file_path: str, max_rows: int = 300) -> str:
    """
    解析ADaM标准描述的xlsx文件，并将其格式化为字符串。
    此函数能兼容处理不同版本的列名。
    
    Args:
        file_path: ADaM规范xlsx文件的路径。

    Returns:
        一个包含所有变量标准定义的、格式化的字符串。
    """
    try:
        df = pd.read_excel(file_path, dtype=str)
        dataset_name = os.path.basename(file_path).split('.')[0].upper()
        output_lines = [f"# {dataset_name} 变量标准\n"]

        # 兼容中英文列名和换行列名。
        renamed = {_normalize_col_name(col): col for col in df.columns}

        normalized_rows: List[Dict[str, Any]] = []
        for _, raw_row in df.iterrows():
            row = {key: raw_row[val] for key, val in renamed.items()}
            normalized_rows.append(row)

        var_aliases = ["字段", "variablename", "variablenam", "variable", "变量名"]
        label_aliases = ["variablelabel", "中文", "label", "变量标签"]
        type_aliases = ["数据类型", "数据\n类型", "type", "datatype"]
        ctl_aliases = ["受控术语/格式", "codelist/controlledterms", "codelist", "format"]
        core_aliases = ["core", "核心等级", "required"]
        notes_aliases = ["cdiscnotes", "notes", "表单说明", "说明"]

        used = 0
        for row in normalized_rows:
            var_name = _pick_first(row, var_aliases).upper()
            if not var_name:
                continue

            label = _pick_first(row, label_aliases) or "N/A"
            core = _pick_first(row, core_aliases) or "N/A"
            var_type = _pick_first(row, type_aliases) or "N/A"
            codelist = _pick_first(row, ctl_aliases) or "N/A"
            notes = _pick_first(row, notes_aliases) or "N/A"

            output_lines.append(
                f"- 变量名: {var_name}, 标签: {label}, 核心等级: {core}\n"
                f"  数据类型: {var_type}\n"
                f"  受控术语或格式: {codelist}\n"
                f"  CDISC Notes: {notes}"
            )

            used += 1
            if used >= max_rows:
                output_lines.append(f"... 已截断，仅展示前 {max_rows} 条规范项")
                break

        if used == 0:
            return f"# {dataset_name} 变量标准\n未在规范文件中识别到可用变量。"

        return "\n".join(output_lines)
    except Exception as e:
        return f"解析{file_path}失败: {e}"


def resolve_adam_spec_path(
    target_adam_dataset: str,
    adam_class: str = "",
    specs_dir: Optional[str] = None,
) -> Optional[str]:
    """根据目标数据集或类别自动定位最相关的ADaM规范文件。"""
    specs_dir = specs_dir or ADAM_SPECS_PATH
    if not os.path.isdir(specs_dir):
        return None

    target = (target_adam_dataset or "").strip().upper()
    adam_class = (adam_class or "").strip().upper()

    # 1) 优先匹配数据集同名规范，如 adsl.xlsx。
    direct_candidates = [
        f"{target.lower()}.xlsx",
        f"{target.upper()}.xlsx",
        f"{target}.xlsx",
    ]
    for name in direct_candidates:
        path = os.path.join(specs_dir, name)
        if os.path.exists(path):
            return path

    # 2) 回退到类别级规范。
    class_to_file = {
        "ADSL": "adsl.xlsx",
        "BDS": "bds.xlsx",
        "OCCDS": "occds_spec.xlsx",
    }
    fallback_file = class_to_file.get(adam_class)
    if fallback_file:
        path = os.path.join(specs_dir, fallback_file)
        if os.path.exists(path):
            return path

    # 3) 最后按关键字模糊匹配。
    keywords = [target.lower(), adam_class.lower()]
    for file_name in os.listdir(specs_dir):
        lower = file_name.lower()
        if not lower.endswith(".xlsx"):
            continue
        if any(kw and kw in lower for kw in keywords):
            return os.path.join(specs_dir, file_name)

    return None


def load_adam_spec_context(
    target_adam_dataset: str,
    adam_class: str = "",
    specs_dir: Optional[str] = None,
    max_rows: int = 300,
) -> str:
    """加载目标数据集对应的ADaM规范文本，不可用时返回空串。"""
    spec_path = resolve_adam_spec_path(target_adam_dataset, adam_class, specs_dir=specs_dir)
    if not spec_path:
        return ""
    return parse_adam_spec_to_str(spec_path, max_rows=max_rows)

def parse_define_xml_to_variables(file_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    解析define.xml文件，提取变量信息用于综合分析
    
    Args:
        file_path: define.xml文件的路径
    
    Returns:
        字典，键为域名，值为变量信息列表
    """
    try:
        tree = et.parse(file_path)
        ns = {"odm": "http://www.cdisc.org/ns/odm/v1.3"}
        domain_variables = {}
        
        # 遍历所有数据集
        for item_group in tree.xpath('//odm:ItemGroupDef', namespaces=ns):
            domain_name = item_group.get('Name', '').upper()
            if not domain_name:
                continue
            
            variables = []
            
            # 遍历该域下的所有变量引用
            for item_ref in item_group.xpath('odm:ItemRef', namespaces=ns):
                item_oid = item_ref.get('ItemOID')
                mandatory = item_ref.get('Mandatory', 'No') == 'Yes'
                
                # 查找变量定义
                item_def = tree.xpath(f"//odm:ItemDef[@OID='{item_oid}']", namespaces=ns)
                if item_def:
                    item = item_def[0]
                    var_name = item.get('Name', '')
                    data_type = item.get('DataType', 'text')
                    
                    # 获取变量标签
                    label_node = item.find('odm:Description/odm:TranslatedText', namespaces=ns)
                    var_label = label_node.text if label_node is not None else ''
                    
                    if var_name:
                        variables.append({
                            'name': var_name,
                            'label': var_label,
                            'type': data_type,
                            'mandatory': mandatory,
                            'oid': item_oid
                        })
            
            if variables:
                domain_variables[domain_name] = variables
        
        return domain_variables
    
    except Exception as e:
        print(f"解析Define.xml变量失败: {e}")
        return {}

