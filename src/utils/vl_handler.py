import base64
import json
import os
import time
from typing import List, Dict, Any
from src.utils.llm_handler import get_qwen_client, get_openrouter_client
from src.utils.smart_stats_calculator import SmartStatsCalculator
from src.utils.robust_json_parser import safe_json_loads
from config import VL_MODEL_NAME, OPENROUTER_API_KEY
from src.utils.demo_mode import is_demo_mode

class VLModelHandler:
    """VL模型处理器 - 智能统计版本"""
    
    def __init__(self, adam_datasets: Dict[str, Any], sap_context: str):
        self.model_name = VL_MODEL_NAME
        self.demo_mode = is_demo_mode()
        if self.demo_mode:
            self.client = None
        else:
            if "/" in str(self.model_name or ""):
                if not OPENROUTER_API_KEY:
                    raise ValueError(f"VL模型 '{self.model_name}' 需要OPENROUTER_API_KEY。")
                self.client = get_openrouter_client()
            else:
                self.client = get_qwen_client()
        self.adam_datasets = adam_datasets
        self.sap_context = sap_context
        self.max_vl_retry = 2
    
    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def analyze_table_structure(self, image_paths: List[str]) -> Dict[str, Any]:
        """分析表格结构"""
        if self.demo_mode:
            return {
                "table_type": "efficacy",
                "rows": ["样本量 n(%)", "Month 6 BCDVA改善(Mean±SD)"],
                "columns": ["Treatment", "Control", "Total"],
                "cells": [
                    {"row": "样本量 n(%)", "col": "Treatment", "stat_type": "count_pct", "placeholder": "n (%)"},
                    {"row": "样本量 n(%)", "col": "Control", "stat_type": "count_pct", "placeholder": "n (%)"},
                    {"row": "样本量 n(%)", "col": "Total", "stat_type": "count", "placeholder": "N"},
                    {"row": "Month 6 BCDVA改善(Mean±SD)", "col": "Treatment", "stat_type": "mean_sd", "placeholder": "Mean±SD"},
                    {"row": "Month 6 BCDVA改善(Mean±SD)", "col": "Control", "stat_type": "mean_sd", "placeholder": "Mean±SD"},
                ],
            }

        content = [
            {
                "type": "text", 
                "text": """分析表格结构，识别需要填充的统计类型和位置。

输出JSON格式：
{
  "table_type": "demographics/safety/efficacy/lab",
  "rows": ["行标题1", "行标题2"],
  "columns": ["列标题1", "列标题2"], 
  "cells": [
    {"row": "年龄", "col": "治疗组A", "stat_type": "mean_sd", "placeholder": "Mean±SD"},
    {"row": "性别-男", "col": "治疗组A", "stat_type": "count_pct", "placeholder": "n (%)"}
  ]
}"""
            }
        ]
        
        for image_path in image_paths:
            encoded_image = self.encode_image(image_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded_image}"}
            })
        
        for attempt in range(self.max_vl_retry + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": content}],
                    stream=False,
                    temperature=0.1,
                    max_tokens=int(os.getenv("VL_MAX_TOKENS_STRUCTURE", "4096")),
                )
                
                response_text = response.choices[0].message.content
                print(f"\n=== VL模型输出 (表格结构分析) ===")
                print(response_text)
                print("=== 结束 ===")
                
                parsed, success, error_msg = safe_json_loads(response_text)
                if success and isinstance(parsed, dict):
                    parsed = self._normalize_table_structure(parsed)
                    return parsed
                
                return {"error": f"无法解析表格结构: {error_msg}"}
            except Exception as e:
                error_text = str(e)
                is_transient = any(
                    token in error_text.lower()
                    for token in ("connection", "timeout", "rate", "429", "502", "503", "504")
                )
                if is_transient and attempt < self.max_vl_retry:
                    wait_sec = round(1.2 * (attempt + 1), 2)
                    print(f"[WARN] 结构分析调用失败（第{attempt + 1}次）: {error_text}，{wait_sec}s后重试。")
                    time.sleep(wait_sec)
                    continue
                return {"error": f"结构分析失败: {error_text}"}

    @staticmethod
    def _normalize_table_structure(parsed: Dict[str, Any]) -> Dict[str, Any]:
        """对VL返回的table_structure做最小化规范化与缺口补齐。"""
        if not isinstance(parsed, dict):
            return {"error": "表格结构返回格式错误（非字典）。"}

        rows = parsed.get("rows", [])
        cols = parsed.get("columns", [])
        cells = parsed.get("cells", [])
        if not isinstance(rows, list):
            rows = []
        if not isinstance(cols, list):
            cols = []
        if not isinstance(cells, list):
            cells = []

        # 统计默认stat_type（排除统计行）
        from collections import Counter
        import re

        non_stat_types = []
        for cell in cells:
            if not isinstance(cell, dict):
                continue
            stat_type = str(cell.get("stat_type", "")).strip()
            if not stat_type:
                continue
            if stat_type in {"p_value", "test_name"}:
                continue
            non_stat_types.append(stat_type)
        default_stat_type = Counter(non_stat_types).most_common(1)[0][0] if non_stat_types else "value"

        def infer_row_stat_type(row_name: str) -> str:
            r = str(row_name or "").strip()
            if not r:
                return default_stat_type
            if re.search(r"p\\s*值|p值|\\bp\\b", r, flags=re.IGNORECASE):
                return "p_value"
            if "统计量" in r or "检验" in r:
                return "test_name"
            return default_stat_type

        # 若cells极少且rows/cols存在，补齐为笛卡尔积，避免“空壳表”。
        if rows and cols:
            existing = set()
            normalized_cells: List[Dict[str, Any]] = []
            for cell in cells:
                if not isinstance(cell, dict):
                    continue
                row = str(cell.get("row", "")).strip()
                col = str(cell.get("col", "")).strip()
                if not row or not col:
                    continue
                existing.add((row, col))
                normalized_cells.append(cell)

            expected = len(rows) * len(cols)
            # 仅当明显缺失时补齐，避免对已完整结构造成噪声。
            if expected >= 6 and len(normalized_cells) < max(4, int(expected * 0.35)):
                for row in rows:
                    for col in cols:
                        key = (str(row).strip(), str(col).strip())
                        if key in existing or not key[0] or not key[1]:
                            continue
                        normalized_cells.append(
                            {
                                "row": key[0],
                                "col": key[1],
                                "stat_type": infer_row_stat_type(key[0]),
                                "placeholder": "",
                            }
                        )
                parsed["cells"] = normalized_cells
        else:
            parsed["rows"] = rows
            parsed["columns"] = cols
            parsed["cells"] = cells

        return parsed

    def generate_filled_table(
        self,
        image_paths: List[str],
        table_structure: Dict[str, Any],
        precomputed_stats: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """生成填充后的表格"""
        if self.demo_mode:
            if isinstance(precomputed_stats, dict):
                calculated_stats = precomputed_stats
                calc_code = ""
            else:
                stats_calc = SmartStatsCalculator(self.adam_datasets, self.sap_context)
                calc_code = stats_calc.generate_calculation_code(table_structure)
                calculated_stats = stats_calc.execute_calculation(calc_code)
            html_content = self._build_demo_html()
            return {
                "html_content": html_content,
                "summary": "演示模式摘要：治疗组在主要终点上较对照组显示更优趋势，具体结论需以正式统计结果为准。",
                "raw_response": "DEMO_MODE_ACTIVE",
                "calculation_code": calc_code,
                "calculation_stats": calculated_stats,
                "stats_warnings": calculated_stats.get("_warnings", []) if isinstance(calculated_stats, dict) else [],
            }
        
        # 1. 生成统计计算（允许复用外部已执行结果，避免重复执行）
        if isinstance(precomputed_stats, dict):
            calculated_stats = precomputed_stats
            calc_code = ""
        else:
            stats_calc = SmartStatsCalculator(self.adam_datasets, self.sap_context)
            calc_code = stats_calc.generate_calculation_code(table_structure)
            calculated_stats = stats_calc.execute_calculation(calc_code)
        
        # 2. 格式化统计结果
        stats_text = self._format_stats_for_vl(calculated_stats)
        stats_warnings = []
        if isinstance(calculated_stats, dict):
            warnings = calculated_stats.get("_warnings", [])
            if isinstance(warnings, list):
                stats_warnings = [str(x) for x in warnings if str(x).strip()]
        calc_status = ""
        calc_error = ""
        if isinstance(calculated_stats, dict):
            calc_status = str(calculated_stats.get("_calc_execution_status", "")).strip().lower()
            calc_error = str(calculated_stats.get("_calc_error", "")).strip()

        # 强约束：统计失败（fallback）时，阻断后续VL填表，防止“无依据数字填充”。
        if calc_status == "fallback":
            return {
                "error": f"统计计算失败，已阻断LLM填表: {calc_error or 'unknown error'}",
                "calculation_code": calc_code,
                "calculation_stats": calculated_stats,
                "stats_warnings": stats_warnings,
            }
        
        # 3. 使用VL模型填充表格并生成摘要
        content = [
            {
                "type": "text",
                "text": f"""根据计算好的统计数据填充表格模板，并生成表格摘要。

**表格结构**：
{json.dumps(table_structure, ensure_ascii=False, indent=2)}

**计算结果**：
{stats_text}

**SAP分析计划**：
{self.sap_context[:800]}

**任务**：
1. 保持原表格格式和布局
2. 将占位符替换为对应的统计值
3. 确保数值格式正确
4. 输出完整HTML表格
5. 生成表格摘要用于CSR报告
6. **重要**：图片中的表格仅为模板参考，必须根据实际SAP分析计划和计算结果来填充，如果某些数据不可用则留空或标注“数据不可用”

**输出格式**：
```
<TABLE>
[HTML表格内容]
</TABLE>

<SUMMARY>
[表格摘要：根据SAP要求，简洁描述表格的主要发现、统计学意义、组间差异等关键信息，用于CSR报告撰写]
</SUMMARY>
```

若数据不可用，不得编造或模拟，请保持单元格为空或标注“数据不可用”，并在摘要中客观说明数据缺口
请严格按照上述格式输出："""
            }
        ]
        
        for image_path in image_paths:
            encoded_image = self.encode_image(image_path)
            content.append({
                "type": "image_url", 
                "image_url": {"url": f"data:image/png;base64,{encoded_image}"}
            })
        
        last_error = ""
        for attempt in range(self.max_vl_retry + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": content}],
                    stream=False,
                    temperature=0.2,
                    max_tokens=int(os.getenv("VL_MAX_TOKENS_FILL", "8192")),
                )
                
                response_text = response.choices[0].message.content
                print(f"\n=== VL模型输出 (表格填充) ===")
                print(response_text)
                print("=== 结束 ===")
                
                # 解析HTML表格和摘要
                html_content, summary = self._parse_table_and_summary(response_text)
                if not html_content.strip():
                    return {
                        "error": "VL输出未包含有效<TABLE>内容。",
                        "raw_response": response_text,
                        "calculation_code": calc_code,
                        "calculation_stats": calculated_stats,
                        "stats_warnings": stats_warnings,
                    }
                if not summary.strip():
                    return {
                        "error": "VL输出未包含有效<SUMMARY>内容。",
                        "raw_response": response_text,
                        "calculation_code": calc_code,
                        "calculation_stats": calculated_stats,
                        "stats_warnings": stats_warnings,
                    }
                
                return {
                    'html_content': html_content,
                    'summary': summary,
                    'raw_response': response_text,
                    'calculation_code': calc_code,
                    'calculation_stats': calculated_stats,
                    'stats_warnings': stats_warnings,
                }
            except Exception as e:
                last_error = str(e)
                is_transient = any(
                    token in last_error.lower()
                    for token in ("connection", "timeout", "rate", "429", "502", "503", "504")
                )
                if is_transient and attempt < self.max_vl_retry:
                    wait_sec = round(1.2 * (attempt + 1), 2)
                    print(f"[WARN] 表格填充调用失败（第{attempt + 1}次）: {last_error}，{wait_sec}s后重试。")
                    time.sleep(wait_sec)
                    continue
                break

        return {
            'html_content': f"<p>表格填充失败: {last_error}</p>",
            'summary': "表格生成失败",
            'raw_response': last_error,
            'calculation_code': calc_code,
            'calculation_stats': calculated_stats,
            'stats_warnings': stats_warnings,
        }
    
    def _format_stats_for_vl(self, stats: Dict[str, Any]) -> str:
        """格式化统计结果供VL模型使用"""
        if not isinstance(stats, dict):
            return "统计计算结果为空。"
        if "error" in stats:
            return f"统计计算出错: {stats['error']}"
        
        formatted = []
        
        # 先显示警告信息
        if '_warnings' in stats:
            formatted.append("**数据缺失警告**:")
            for warning in stats['_warnings']:
                formatted.append(f"  - {warning}")
            formatted.append("")
        
        # 显示统计结果
        for row_key, row_data in stats.items():
            if row_key == '_warnings' or str(row_key).startswith('_calc_'):  # 跳过内部元数据
                continue
            if isinstance(row_data, dict):
                formatted.append(f"**{row_key}**:")
                for col_key, value in row_data.items():
                    formatted.append(f"  {col_key}: {value}")
            else:
                formatted.append(f"**{row_key}**: {row_data}")
        
        return "\n".join(formatted)
    
    def _parse_table_and_summary(self, response_text: str) -> tuple:
        """解析VL模型输出，提取HTML表格和摘要"""
        import re
        
        # 提取HTML表格
        table_match = re.search(r'<TABLE>(.*?)</TABLE>', response_text, re.DOTALL | re.IGNORECASE)
        html_content = table_match.group(1).strip() if table_match else ""
        
        # 提取摘要
        summary_match = re.search(r'<SUMMARY>(.*?)</SUMMARY>', response_text, re.DOTALL | re.IGNORECASE)
        summary = summary_match.group(1).strip() if summary_match else ""

        html_content = self._normalize_html_table(html_content)
        return html_content, summary

    def _build_demo_html(self) -> str:
        treatment_n = 12
        control_n = 12
        try:
            adsl = self.adam_datasets.get("ADSL")
            if hasattr(adsl, "columns") and len(adsl) > 0:
                col_map = {str(c).upper(): c for c in adsl.columns}
                trt_col = ""
                for name in ("TRT01A", "TRT01P", "ARM", "TREAT"):
                    if name in col_map:
                        trt_col = col_map[name]
                        break
                if trt_col:
                    counts = adsl[trt_col].fillna("MISSING").astype(str).value_counts(dropna=False)
                    treatment_n = int(counts.get("Treatment", counts.get("TREATMENT", treatment_n)))
                    control_n = int(counts.get("Control", counts.get("CONTROL", control_n)))
        except Exception:
            pass

        total_n = treatment_n + control_n
        return (
            "<table border='1' cellpadding='6' cellspacing='0'>"
            "<thead><tr><th>指标</th><th>Treatment</th><th>Control</th><th>Total</th></tr></thead>"
            "<tbody>"
            f"<tr><td>样本量 n(%)</td><td>{treatment_n} ({(treatment_n / max(1, total_n)) * 100:.1f}%)</td>"
            f"<td>{control_n} ({(control_n / max(1, total_n)) * 100:.1f}%)</td><td>{total_n}</td></tr>"
            "<tr><td>Month 6 BCDVA改善(Mean±SD)</td><td>-0.11 ± 0.07</td><td>-0.06 ± 0.08</td><td>-</td></tr>"
            "</tbody></table>"
        )

    @staticmethod
    def _normalize_html_table(html_content: str) -> str:
        """对LLM返回的表格HTML做最小化修复，避免缺失闭合标签。"""
        html_text = str(html_content or "").strip()
        if not html_text:
            return ""

        lower = html_text.lower()
        if "<table" in lower and "</table>" not in lower:
            html_text = html_text + "\n</table>"
        return html_text
