import fitz  # PyMuPDF
import pandas as pd
from typing import List, Dict, Any
import re

class TFLShellParser:
    """TFL Shell PDF解析器"""
    
    def __init__(self):
        self.page_templates = []
    
    def parse_tfl_shell(self, pdf_path: str) -> List[Dict[str, Any]]:
        """解析TFL Shell PDF文件，按页面提取表格模板"""
        try:
            doc = fitz.open(pdf_path)
            templates = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                template = self._extract_page_template(page, page_num + 1)
                if template:
                    templates.append(template)
            
            doc.close()
            return templates
            
        except Exception as e:
            print(f"PDF解析失败: {e}")
            return []
    
    def _extract_page_template(self, page, page_num: int) -> Dict[str, Any]:
        """从单个页面提取表格模板"""
        # 提取文本
        text = page.get_text()
        
        # 提取表格结构
        tables = self._extract_tables_from_page(page)
        
        # 分析表格类型和结构
        template_info = self._analyze_template_structure(text, tables, page_num)
        
        return template_info
    
    def _extract_tables_from_page(self, page) -> List[Dict]:
        """从页面提取表格"""
        tables = []
        
        try:
            # 尝试提取表格
            table_list = page.find_tables()
            
            for table in table_list:
                table_data = table.extract()
                if table_data:
                    tables.append({
                        'data': table_data,
                        'bbox': table.bbox,
                        'rows': len(table_data),
                        'cols': len(table_data[0]) if table_data else 0
                    })
        
        except Exception as e:
            print(f"表格提取失败: {e}")
            # 回退到文本解析
            tables = self._parse_table_from_text(page.get_text())
        
        return tables
    
    def _parse_table_from_text(self, text: str) -> List[Dict]:
        """从文本中解析表格结构"""
        tables = []
        lines = text.split('\n')
        
        # 查找表格标题和结构
        current_table = None
        table_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 检测表格开始（通常包含标题）
            if self._is_table_title(line):
                if current_table and table_lines:
                    # 保存前一个表格
                    current_table['data'] = self._parse_table_lines(table_lines)
                    tables.append(current_table)
                
                # 开始新表格
                current_table = {
                    'title': line,
                    'data': [],
                    'type': self._classify_table_type(line)
                }
                table_lines = []
            
            elif current_table and self._is_table_row(line):
                table_lines.append(line)
        
        # 保存最后一个表格
        if current_table and table_lines:
            current_table['data'] = self._parse_table_lines(table_lines)
            tables.append(current_table)
        
        return tables
    
    def _is_table_title(self, line: str) -> bool:
        """判断是否为表格标题"""
        title_patterns = [
            r'表\s*\d+',  # 表1, 表 2
            r'Table\s*\d+',  # Table 1
            r'人口学',  # 人口学特征
            r'基线',  # 基线特征
            r'疗效',  # 疗效分析
            r'安全性',  # 安全性分析
            r'不良事件',  # 不良事件
            r'实验室',  # 实验室检查
        ]
        
        for pattern in title_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                return True
        
        return False
    
    def _is_table_row(self, line: str) -> bool:
        """判断是否为表格行"""
        # 简单判断：包含多个空格分隔的内容
        parts = line.split()
        return len(parts) >= 2 and not self._is_table_title(line)
    
    def _parse_table_lines(self, lines: List[str]) -> List[List[str]]:
        """解析表格行"""
        table_data = []
        
        for line in lines:
            # 简单的列分割（基于空格）
            parts = line.split()
            if parts:
                table_data.append(parts)
        
        return table_data
    
    def _classify_table_type(self, title: str) -> str:
        """分类表格类型"""
        title_lower = title.lower()
        
        if any(keyword in title_lower for keyword in ['人口学', 'demographic', '基线', 'baseline']):
            return 'demographic'
        elif any(keyword in title_lower for keyword in ['疗效', 'efficacy', '终点', 'endpoint']):
            return 'efficacy'
        elif any(keyword in title_lower for keyword in ['安全', 'safety', '不良事件', 'adverse']):
            return 'safety'
        elif any(keyword in title_lower for keyword in ['实验室', 'laboratory', 'lab']):
            return 'laboratory'
        else:
            return 'other'
    
    def _analyze_template_structure(self, text: str, tables: List[Dict], page_num: int) -> Dict[str, Any]:
        """分析模板结构"""
        # 提取页面标题
        lines = text.split('\n')
        title = self._extract_page_title(lines)
        
        # 分析表格结构
        table_info = []
        for table in tables:
            info = {
                'title': table.get('title', f'表格{len(table_info)+1}'),
                'type': table.get('type', 'other'),
                'rows': table.get('rows', 0),
                'cols': table.get('cols', 0),
                'structure': self._analyze_table_structure(table.get('data', []))
            }
            table_info.append(info)
        
        return {
            'page_num': page_num,
            'title': title,
            'tables': table_info,
            'raw_text': text[:500],  # 保留前500字符作为参考
            'template_type': self._determine_template_type(title, table_info)
        }
    
    def _extract_page_title(self, lines: List[str]) -> str:
        """提取页面标题"""
        for line in lines[:10]:  # 检查前10行
            line = line.strip()
            if line and len(line) > 5:  # 标题通常较长
                if self._is_table_title(line) or any(keyword in line for keyword in ['表', 'Table']):
                    return line
        
        return f"页面标题"
    
    def _analyze_table_structure(self, table_data: List[List[str]]) -> Dict[str, Any]:
        """分析表格结构"""
        if not table_data:
            return {'headers': [], 'data_rows': 0}
        
        # 假设第一行是表头
        headers = table_data[0] if table_data else []
        data_rows = len(table_data) - 1 if len(table_data) > 1 else 0
        
        return {
            'headers': headers,
            'data_rows': data_rows,
            'total_rows': len(table_data),
            'columns': len(headers)
        }
    
    def _determine_template_type(self, title: str, table_info: List[Dict]) -> str:
        """确定模板类型"""
        if not table_info:
            return 'unknown'
        
        # 基于标题和表格类型判断
        title_lower = title.lower()
        
        if any(keyword in title_lower for keyword in ['人口学', 'demographic']):
            return 'demographic_table'
        elif any(keyword in title_lower for keyword in ['疗效', 'efficacy']):
            return 'efficacy_table'
        elif any(keyword in title_lower for keyword in ['安全', 'safety']):
            return 'safety_table'
        else:
            # 基于表格类型判断
            table_types = [t.get('type', 'other') for t in table_info]
            if 'demographic' in table_types:
                return 'demographic_table'
            elif 'efficacy' in table_types:
                return 'efficacy_table'
            elif 'safety' in table_types:
                return 'safety_table'
            else:
                return 'general_table'