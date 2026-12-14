import pandas as pd
from typing import Dict, Tuple, Union
import inspect
import re


_SERIES_NA_DTYPE_PATCHES = [
    (
        re.compile(
            r"pd\.Series\(\s*pd\.NA\s*,\s*index\s*=\s*([^,\)\n]+)\s*,\s*dtype\s*=\s*(['\"])(?:float|float64|float32)\2\s*\)"
        ),
        "pd.Series(pd.NA, index=\\1, dtype=\\2Float64\\2)",
    ),
    (
        re.compile(
            r"pd\.Series\(\s*pd\.NA\s*,\s*index\s*=\s*([^,\)\n]+)\s*,\s*dtype\s*=\s*(['\"])(?:int|int64|int32)\2\s*\)"
        ),
        "pd.Series(pd.NA, index=\\1, dtype=\\2Int64\\2)",
    ),
]


def _patch_generated_code(code_str: str) -> str:
    if not isinstance(code_str, str) or not code_str:
        return code_str
    if "pd.Series" not in code_str or "pd.NA" not in code_str:
        return code_str
    patched = code_str
    for pattern, repl in _SERIES_NA_DTYPE_PATCHES:
        patched = pattern.sub(repl, patched)
    return patched

def execute_generated_code(
    code_str: str,
    sdtm_data: Dict[str, pd.DataFrame],
    target_adam_dataset: str,
    **adam_datasets: pd.DataFrame
) -> Tuple[Union[pd.DataFrame, None], Union[str, None]]:
    """执行生成的ADaM转换代码，支持ADaM依赖"""
    
    try:
        # 验证sdtm_data格式
        if not isinstance(sdtm_data, dict):
            return None, f"sdtm_data必须是字典类型，当前类型: {type(sdtm_data)}"
        
        for domain, df in sdtm_data.items():
            if not isinstance(df, pd.DataFrame):
                return None, f"SDTM域 {domain} 必须是DataFrame类型，当前类型: {type(df)}"
        
        # 创建执行环境
        exec_globals = {
            'pd': pd,
            'pandas': pd,
            'np': __import__('numpy'),
            'numpy': __import__('numpy')
        }
        
        # 执行代码
        exec(_patch_generated_code(code_str), exec_globals)
        
        # 获取函数
        function_name = f"transform_to_{target_adam_dataset.lower()}"
        if function_name not in exec_globals:
            return None, f"函数 {function_name} 未找到"
        
        transform_function = exec_globals[function_name]
        
        # 检查函数签名
        sig = inspect.signature(transform_function)
        param_names = list(sig.parameters.keys())
        
        # 准备参数
        args = [sdtm_data]
        # print(param_names)
        
        # 添加ADaM依赖参数
        for param_name in param_names[1:]:  # 跳过第一个sdtm_data参数
            if param_name in adam_datasets:
                args.append(adam_datasets[param_name])
            else:
                # 如果没有提供依赖数据集，传入空DataFrame
                args.append(pd.DataFrame())
        
        # 调用函数
        result_df = transform_function(*args)
        
        # 验证结果
        if not isinstance(result_df, pd.DataFrame):
            return None, f"函数返回类型错误: {type(result_df)}"
        
        if result_df.empty:
            return None, "生成的数据集为空"
        
        return result_df, None
        
    except Exception as e:
        return None, f"执行错误: {type(e).__name__} - {str(e)}"
