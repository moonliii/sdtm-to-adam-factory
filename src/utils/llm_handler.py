import openai
from config import DASHSCOPE_API_KEY, DASHSCOPE_API_BASE, CHAT_MODEL_NAME

def get_qwen_client():
    """
    配置并返回一个用于通义千问的OpenAI兼容客户端。
    
    Raises:
        ValueError: 如果未在环境变量中设置DASHSCOPE_API_KEY。
    
    Returns:
        openai.OpenAI: 配置好的客户端实例。
    """
    if not DASHSCOPE_API_KEY:
        raise ValueError("请设置您的DASHSCOPE_API_KEY环境变量 (来自阿里云DashScope)。")
    
    client = openai.OpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_API_BASE
    )
    return client

def call_llm(prompt: str, is_json_output: bool = False, model_name: str = None) -> str:
    """
    通过通义千问(Qwen)服务调用大模型。
    此版本已适配强制流式传输(stream=True)的模型。

    Args:
        prompt: 发送给LLM的完整用户提示词。
        is_json_output: 是否期望LLM返回JSON格式的字符串。

    Returns:
        str: 从LLM返回的完整文本响应或错误信息。
    """
    try:
        client = get_qwen_client()

        model = model_name

        chat_completion_kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": "你是一个遵循指令的、有用的助手。"},
                {"role": "user", "content": prompt}
            ],
            "stream": True  # 强制启用流式传输
        }

        # 尝试请求JSON输出，但需注意流式模式下可能不被严格遵守
        if is_json_output:
            chat_completion_kwargs["response_format"] = {"type": "json_object"}

        # 执行流式API调用
        stream = client.chat.completions.create(**chat_completion_kwargs)
        
        # 将返回的数据块拼接成完整的响应
        full_response = ""
        for chunk in stream:
            # 检查每个数据块中是否有内容
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                full_response += chunk.choices[0].delta.content
        
        return full_response

    except Exception as e:
        print(f"通义千问(Qwen) API 调用失败: {e}")
        # 返回一个清晰的错误信息字符串
        return f"Error calling Qwen API: {e}"
