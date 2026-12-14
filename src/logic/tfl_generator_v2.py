from typing import Dict, List
import pandas as pd
from src.utils.vl_handler import VLModelHandler
from src.utils.rag_system import RAGSystem

class TFLGeneratorV2:
    """基于智能统计计算的TFL生成器"""
    
    def __init__(self, rag_system: RAGSystem, adam_datasets: Dict[str, pd.DataFrame]):
        self.rag_system = rag_system
        self.adam_datasets = adam_datasets
    
    def generate_tfl_from_images(self, table_name: str, image_paths: List[str]) -> Dict:
        """生成TFL"""
        
        # 获取SAP上下文
        sap_context = self._get_sap_context(table_name)
        
        # 创建VL处理器
        vl_handler = VLModelHandler(self.adam_datasets, sap_context)
        
        # 分析表格结构
        table_structure = vl_handler.analyze_table_structure(image_paths)
        
        if "error" in table_structure:
            return {"error": table_structure["error"]}
        
        # 生成填充后的表格和摘要
        result = vl_handler.generate_filled_table(image_paths, table_structure)
        if not isinstance(result, dict):
            return {"error": "TFL填充阶段返回格式错误（非字典）。"}
        if result.get("error"):
            return {
                "error": result.get("error", "TFL填充失败"),
                "table_name": table_name,
                "table_structure": table_structure,
                "sap_context": sap_context,
                "image_paths": image_paths,
                "calculation_stats": result.get("calculation_stats", {}),
                "stats_warnings": result.get("stats_warnings", []),
            }
        html_content = result.get("html_content", "")
        if not isinstance(html_content, str) or not html_content.strip():
            return {
                "error": "未生成有效HTML表格内容。",
                "table_name": table_name,
                "table_structure": table_structure,
                "sap_context": sap_context,
                "image_paths": image_paths,
                "calculation_stats": result.get("calculation_stats", {}),
                "stats_warnings": result.get("stats_warnings", []),
            }

        return {
            'table_name': table_name,
            'html_content': html_content,
            'summary': result.get('summary', '') if isinstance(result, dict) else '',
            'table_structure': table_structure,
            'sap_context': sap_context,
            'image_paths': image_paths,
            'calculation_stats': result.get('calculation_stats', {}) if isinstance(result, dict) else {},
            'stats_warnings': result.get('stats_warnings', []) if isinstance(result, dict) else [],
        }
    
    def _get_sap_context(self, table_name: str) -> str:
        """获取相关SAP上下文"""
        queries = [
            f"{table_name} 分析方法",
            f"{table_name} 统计描述",
            "分析人群 统计方法"
        ]
        
        contexts = []
        for query in queries:
            context = self.rag_system.search(query, k=2)
            contexts.append(context)
        
        return "\n---\n".join(contexts)[:2000]
