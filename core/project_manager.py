import os
import json
import time
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Optional

class ProjectDataManager:
    """项目数据管理器"""
    
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.base_path = f"data/projects/{project_id}"
        os.makedirs(self.base_path, exist_ok=True)
        os.makedirs(f"{self.base_path}/datasets", exist_ok=True)
        os.makedirs(f"{self.base_path}/contexts", exist_ok=True)
    
    def save_context(self, module: str, data: Dict):
        """保存模块上下文"""
        path = f"{self.base_path}/contexts/{module}_context.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    
    def load_context(self, module: str) -> Dict:
        """加载模块上下文"""
        path = f"{self.base_path}/contexts/{module}_context.json"
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def save_datasets(self, datasets: Dict[str, pd.DataFrame]):
        """保存数据集"""
        for name, df in datasets.items():
            path = f"{self.base_path}/datasets/{name.lower()}.csv"
            df.to_csv(path, index=False)
    
    def load_datasets(self) -> Dict[str, pd.DataFrame]:
        """加载所有数据集"""
        datasets = {}
        datasets_dir = f"{self.base_path}/datasets"
        if os.path.exists(datasets_dir):
            for file in os.listdir(datasets_dir):
                if file.endswith('.csv'):
                    name = file.replace('.csv', '').upper()
                    path = os.path.join(datasets_dir, file)
                    datasets[name] = pd.read_csv(path)
        # 清理数据类型以兼容Streamlit
        for name, df in datasets.items():
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].astype(str)
                elif df[col].dtype == 'bool':
                    df[col] = df[col].astype(str)
        return datasets
    
    def has_adam_datasets(self) -> bool:
        """检查是否有ADaM数据集"""
        datasets_dir = f"{self.base_path}/datasets"
        return os.path.exists(datasets_dir) and len(os.listdir(datasets_dir)) > 0
    
    def has_raw_data(self) -> bool:
        """检查是否有原始数据"""
        context = self.load_context('raw_data')
        return bool(context.get('sap_file') and context.get('define_xml'))
    
    def update_module_status(self, module: str, stage: str, data: Dict = None):
        """更新模块状态"""
        metadata_path = f"{self.base_path}/metadata.json"
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        
        if 'modules' not in metadata:
            metadata['modules'] = {}
        
        metadata['modules'][module] = {
            'stage': stage,
            'updated_at': datetime.now().isoformat()
        }
        
        if data:
            metadata['modules'][module].update(data)
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)

class ProjectManager:
    """项目管理器"""
    
    def __init__(self):
        self.base_dir = "data/projects"
        os.makedirs(self.base_dir, exist_ok=True)
    
    def create_project(self, name: str) -> str:
        """创建新项目"""
        project_id = f"proj_{int(time.time())}"
        project_dir = f"{self.base_dir}/{project_id}"
        os.makedirs(project_dir, exist_ok=True)
        
        metadata = {
            "id": project_id,
            "name": name,
            "created_at": datetime.now().isoformat(),
            "modules": {
                "adam": {"stage": "not_started"},
                "tfl": {"stage": "not_started"},
                "csr": {"stage": "not_started"}
            }
        }
        
        with open(f"{project_dir}/metadata.json", "w", encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
        
        return project_id

    def _normalize_metadata(self, project_id: str, metadata_path: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """标准化项目元数据，兼容历史项目缺失字段。"""
        normalized = metadata.copy() if isinstance(metadata, dict) else {}

        if not normalized.get("id"):
            normalized["id"] = project_id
        if not normalized.get("name"):
            normalized["name"] = project_id
        if not normalized.get("created_at"):
            created_at = datetime.fromtimestamp(os.path.getmtime(metadata_path)).isoformat()
            normalized["created_at"] = created_at
        if not isinstance(normalized.get("modules"), dict):
            normalized["modules"] = {}

        return normalized

    def _load_metadata(self, project_id: str, metadata_path: str) -> Optional[Dict[str, Any]]:
        """加载并标准化元数据，必要时自动回写修复。"""
        if not os.path.exists(metadata_path):
            return None

        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

        normalized = self._normalize_metadata(project_id, metadata_path, metadata)
        if normalized != metadata:
            try:
                with open(metadata_path, 'w', encoding='utf-8') as f:
                    json.dump(normalized, f, ensure_ascii=False, indent=2, default=str)
            except OSError:
                # 即使回写失败，也优先保证运行时可用
                pass
        return normalized
    
    def list_projects(self) -> List[Dict[str, str]]:
        """列出所有项目"""
        projects = []
        if os.path.exists(self.base_dir):
            for project_dir in os.listdir(self.base_dir):
                metadata_path = f"{self.base_dir}/{project_dir}/metadata.json"
                metadata = self._load_metadata(project_dir, metadata_path)
                if metadata:
                    projects.append({
                        'id': metadata['id'],
                        'name': metadata['name'],
                        'created_at': metadata['created_at']
                    })
        projects.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        return projects
    
    def get_project_status(self, project_id: str) -> Dict:
        """获取项目状态"""
        metadata_path = f"{self.base_dir}/{project_id}/metadata.json"
        metadata = self._load_metadata(project_id, metadata_path)
        if metadata:
            return metadata
        return {}
    
    def delete_project(self, project_id: str):
        """删除项目"""
        import shutil
        project_dir = f"{self.base_dir}/{project_id}"
        if os.path.exists(project_dir):
            shutil.rmtree(project_dir)
