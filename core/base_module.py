from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any
from .project_manager import ProjectDataManager

class BaseModule(ABC):
    """模块基类"""
    
    def __init__(self, project_id: str, module_name: str):
        self.project_id = project_id
        self.module_name = module_name
        self.dm = ProjectDataManager(project_id)
    
    @abstractmethod
    def check_prerequisites(self) -> Tuple[bool, List[str]]:
        """检查模块执行前提条件"""
        pass
    
    @abstractmethod
    def get_stage_info(self) -> Dict[str, Any]:
        """获取当前阶段信息"""
        pass
    
    def save_progress(self, stage: str, data: Dict):
        """保存模块进度"""
        self.dm.update_module_status(self.module_name, stage, data)
        self.dm.save_context(self.module_name, data)
    
    def load_progress(self) -> Dict:
        """加载模块进度"""
        return self.dm.load_context(self.module_name)
    
    def get_status(self) -> str:
        """获取模块状态"""
        context = self.load_progress()
        return context.get('stage', 'not_started')

class ModuleInterface:
    """模块接口定义"""
    
    @staticmethod
    def get_module_info(module_name: str) -> Dict[str, Any]:
        """获取模块信息"""
        module_info = {
            'adam': {
                'name': 'SDTM到ADaM转换',
                'description': '将SDTM数据转换为ADaM分析数据集',
                'requires': ['raw_data'],
                'produces': ['adam_datasets']
            },
            'tfl': {
                'name': 'TFL生成',
                'description': '生成统计表格、图形和列表',
                'requires': ['adam_datasets'],
                'produces': ['tfl_outputs']
            },
            'csr': {
                'name': 'CSR报告生成',
                'description': '生成临床研究报告',
                'requires': ['adam_datasets', 'tfl_outputs'],
                'produces': ['csr_report']
            }
        }
        return module_info.get(module_name, {})
