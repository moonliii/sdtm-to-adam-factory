import json
import re
from typing import Any, Dict, List, Union, Optional, Tuple

class RobustJSONParser:
    """健壮的JSON解析器，专门处理LLM返回的不规范JSON"""
    
    def __init__(self):
        self.common_fixes = [
            self._fix_markdown_blocks,
            self._fix_trailing_commas,
            self._fix_single_quotes,
            self._fix_unescaped_quotes,
            self._fix_missing_quotes,
            self._fix_python_literals,
        ]
    
    def parse(self, json_string: str) -> Tuple[Any, Optional[str]]:
        """
        解析JSON字符串，返回解析结果和可能的警告信息
        
        Returns:
            Tuple[parsed_data, warning_message]
        """
        if not isinstance(json_string, str):
            if isinstance(json_string, (list, dict)):
                return json_string, None
            return None, f"输入类型错误: 期望字符串，得到 {type(json_string)}"
        
        # 尝试直接解析
        try:
            return json.loads(json_string), None
        except json.JSONDecodeError:
            pass
        
        # 应用修复策略
        for fix_func in self.common_fixes:
            try:
                fixed_string = fix_func(json_string)
                if fixed_string != json_string:
                    result = json.loads(fixed_string)
                    return result, f"JSON已自动修复 (使用 {fix_func.__name__})"
            except (json.JSONDecodeError, Exception):
                continue
        
        # 尝试提取JSON片段
        extracted_json = self._extract_json_fragment(json_string)
        if extracted_json:
            try:
                result = json.loads(extracted_json)
                return result, "从文本中提取了JSON片段"
            except json.JSONDecodeError:
                pass
        
        # 最后尝试：宽松解析
        try:
            result = self._lenient_parse(json_string)
            if result is not None:
                return result, "使用宽松模式解析"
        except Exception:
            pass
        
        return None, f"无法解析JSON: {json_string[:200]}..."
    
    def _fix_markdown_blocks(self, text: str) -> str:
        """移除markdown代码块标记"""
        # 匹配 ```json 或 ``` 包围的内容
        pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
        return text
    
    def _fix_trailing_commas(self, text: str) -> str:
        """修复尾随逗号"""
        # 移除对象和数组中的尾随逗号
        text = re.sub(r',(\s*[}\]])', r'\1', text)
        return text
    
    def _fix_single_quotes(self, text: str) -> str:
        """将单引号替换为双引号"""
        # 简单的单引号到双引号转换
        # 注意：这个方法可能不完美，但对大多数情况有效
        return text.replace("'", '"')
    
    def _fix_unescaped_quotes(self, text: str) -> str:
        """修复未转义的引号"""
        # 这是一个简化的实现，实际情况可能更复杂
        # 在字符串值中转义双引号
        def escape_quotes_in_strings(match):
            content = match.group(1)
            # 转义内部的双引号
            escaped_content = content.replace('"', '\\"')
            return f'"{escaped_content}"'
        
        # 匹配字符串值并转义内部引号
        pattern = r'"([^"\\]*(?:\\.[^"\\]*)*)"'
        return re.sub(pattern, escape_quotes_in_strings, text)
    
    def _fix_missing_quotes(self, text: str) -> str:
        """为缺少引号的键添加引号"""
        # 匹配没有引号的键
        pattern = r'(\w+)(\s*:\s*)'
        return re.sub(pattern, r'"\1"\2', text)
    
    def _fix_python_literals(self, text: str) -> str:
        """修复Python字面量（如True/False/None）"""
        replacements = {
            'True': 'true',
            'False': 'false',
            'None': 'null',
        }
        
        for python_literal, json_literal in replacements.items():
            # 使用单词边界确保完整匹配
            pattern = r'\b' + python_literal + r'\b'
            text = re.sub(pattern, json_literal, text)
        
        return text
    
    def _extract_json_fragment(self, text: str) -> Optional[str]:
        """从文本中提取JSON片段"""
        # 寻找JSON对象或数组的开始
        start_brace = text.find('{')
        start_bracket = text.find('[')
        
        if start_brace == -1 and start_bracket == -1:
            return None
        
        # 确定起始位置
        if start_brace == -1:
            start_pos = start_bracket
            start_char = '['
            end_char = ']'
        elif start_bracket == -1:
            start_pos = start_brace
            start_char = '{'
            end_char = '}'
        else:
            start_pos = min(start_brace, start_bracket)
            start_char = text[start_pos]
            end_char = '}' if start_char == '{' else ']'
        
        # 寻找匹配的结束位置
        bracket_count = 0
        for i, char in enumerate(text[start_pos:], start_pos):
            if char == start_char:
                bracket_count += 1
            elif char == end_char:
                bracket_count -= 1
                if bracket_count == 0:
                    return text[start_pos:i+1]
        
        return None
    
    def _lenient_parse(self, text: str) -> Optional[Any]:
        """宽松的解析模式，尝试修复常见问题"""
        try:
            # 移除注释
            text = re.sub(r'//.*$', '', text, flags=re.MULTILINE)
            text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
            
            # 尝试使用ast.literal_eval作为最后手段
            import ast
            return ast.literal_eval(text)
        except:
            return None

# 全局实例
_parser = RobustJSONParser()

def robust_json_loads(json_string: str) -> Any:
    """
    健壮的JSON解析函数，兼容原有接口
    
    Args:
        json_string: 要解析的JSON字符串
        
    Returns:
        解析后的Python对象
        
    Raises:
        json.JSONDecodeError: 当无法解析时抛出异常
    """
    result, warning = _parser.parse(json_string)
    
    if result is None:
        raise json.JSONDecodeError(
            f"无法解析JSON字符串。{warning}",
            json_string,
            0
        )
    
    if warning:
        print(f"JSON解析警告: {warning}")
    
    return result

def safe_json_loads(json_string: str) -> Tuple[Any, bool, Optional[str]]:
    """
    安全的JSON解析函数，不抛出异常
    
    Args:
        json_string: 要解析的JSON字符串
        
    Returns:
        Tuple[parsed_data, success, error_message]
    """
    result, warning = _parser.parse(json_string)
    
    if result is None:
        return None, False, warning
    
    return result, True, warning