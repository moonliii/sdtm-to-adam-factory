import pandas as pd
import lxml.etree as et
from typing import Dict, List
import os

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

def parse_adam_spec_to_str(file_path: str) -> str:
    """
    解析ADaM标准描述的xlsx文件，并将其格式化为字符串。
    此函数能兼容处理不同版本的列名。
    
    Args:
        file_path: ADaM规范xlsx文件的路径。

    Returns:
        一个包含所有变量标准定义的、格式化的字符串。
    """
    try:
        df = pd.read_excel(file_path)
        # 从文件名中提取数据集名称，例如 'adsl.xlsx' -> 'ADSL'
        dataset_name = os.path.basename(file_path).split('.')[0].upper()
        output_lines = [f"# {dataset_name} 变量标准\n"]

        for _, row in df.iterrows():
            line = (
                f"- 变量名: {row.get('字段', 'N/A')}, "
                f"标签: {row.get('Variable Label', 'N/A')}, "
                f"核心等级: {row.get('Core', 'N/A')}\n"
                f"  数据类型: {row.get('数据类型', 'N/A')}\n"
                f"  受控术语或格式: {row.get('受控术语/格式', 'N/A')}\n"
                f"  CDISC Notes: {row.get('CDISC Notes', 'N/A')}"
            )
            output_lines.append(line)
        return "\n".join(output_lines)
    except Exception as e:
        return f"解析{file_path}失败: {e}"


