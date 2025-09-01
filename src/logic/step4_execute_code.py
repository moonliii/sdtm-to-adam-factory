import pandas as pd
from typing import Dict, Any, Tuple, Union

def execute_generated_code(
    code_str: str,
    sdtm_data: Dict[str, pd.DataFrame],
    target_adam_dataset: str,
    **kwargs: Any
) -> Tuple[Union[pd.DataFrame, None], Union[str, None]]:
    """简化但稳健的代码执行"""
    
    try:
        # 验证sdtm_data格式
        if not isinstance(sdtm_data, dict):
            return None, f"sdtm_data必须是字典类型，当前类型: {type(sdtm_data)}"
        
        # 验证每个域都是DataFrame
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
        exec(code_str, exec_globals)
        
        # 获取函数
        function_name = f"transform_to_{target_adam_dataset.lower()}"
        if function_name not in exec_globals:
            return None, f"函数 {function_name} 未找到"
        
        transform_function = exec_globals[function_name]
        
        # 调用函数
        if kwargs:
            result_df = transform_function(sdtm_data, **kwargs)
        else:
            result_df = transform_function(sdtm_data)
        
        # 验证结果
        if not isinstance(result_df, pd.DataFrame):
            return None, f"函数返回类型错误: {type(result_df)}"
        
        if result_df.empty:
            return None, "生成的数据集为空"
        
        return result_df, None
        
    except SyntaxError as e:
        return None, f"语法错误: {e.msg} (行 {e.lineno})"
    except ImportError as e:
        return None, f"导入错误: {str(e)}"
    except IndentationError as e:
        return None, f"缩进错误: {e.msg} (行 {e.lineno})"
    except AttributeError as e:
        return None, f"属性错误: {str(e)} - 请检查SDTM数据格式"
    except Exception as e:
        return None, f"执行错误: {type(e).__name__} - {str(e)}"

