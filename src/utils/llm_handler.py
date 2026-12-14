import time

try:
    import openai
except Exception:  # pragma: no cover - optional dependency in demo mode
    openai = None
from config import (
    DASHSCOPE_API_KEY, DASHSCOPE_API_BASE, CHAT_MODEL_NAME,
    OPENROUTER_API_KEY, OPENROUTER_API_BASE, CODE_GENERATION_MODEL
)
from src.utils.demo_mode import is_demo_mode

# 瞬态错误重试配置
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2  # 秒，指数退避基数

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
    if openai is None:
        raise ImportError("未安装 openai 依赖，无法调用模型服务。")

    client = openai.OpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_API_BASE
    )
    return client

def get_openrouter_client():
    """
    配置并返回一个用于OpenRouter的OpenAI兼容客户端。

    Returns:
        openai.OpenAI: 配置好的客户端实例。
    """
    if not OPENROUTER_API_KEY:
        raise ValueError("未设置OPENROUTER_API_KEY，无法调用OpenRouter。")
    if openai is None:
        raise ImportError("未安装 openai 依赖，无法调用模型服务。")

    client = openai.OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_API_BASE
    )
    return client

def _should_use_openrouter(model: str) -> bool:
    """根据模型名判断是否走OpenRouter路由。"""
    if not model:
        return False
    # 显式指定OpenRouter模型（通常形如 anthropic/xxx）。
    if "/" in model:
        return True
    # 仅当代码模型与聊天模型不同，才把“代码模型名”路由到OpenRouter。
    # 避免 CHAT_MODEL_NAME 与 CODE_GENERATION_MODEL 被配置成同一值时，全部请求误走OpenRouter。
    return model == CODE_GENERATION_MODEL and CODE_GENERATION_MODEL != CHAT_MODEL_NAME

def _is_transient_error(exc: Exception) -> bool:
    """判断异常是否为可重试的瞬态错误（网络/服务端问题）。"""
    import json as _json
    # OpenAI SDK 解析响应体失败（OpenRouter 返回截断/畸形响应）
    if isinstance(exc, _json.JSONDecodeError):
        return True
    # openai SDK 自带的 API 错误类型
    if openai is not None:
        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
            return True
        if isinstance(exc, openai.APIStatusError) and exc.status_code in (429, 500, 502, 503, 504):
            return True
    # 兜底：根据错误消息关键词判断
    msg = str(exc).lower()
    transient_keywords = ("connection", "timeout", "expecting value", "502", "503", "504", "rate limit")
    return any(kw in msg for kw in transient_keywords)


def call_llm(prompt: str, is_json_output: bool = False, model_name: str = None, temperature: float = 0.7) -> str:
    """
    通过通义千问(Qwen)或OpenRouter服务调用大模型。
    内置指数退避重试，自动处理瞬态网络/服务端错误。

    Args:
        prompt: 发送给LLM的完整用户提示词。
        is_json_output: 是否期望LLM返回JSON格式的字符串。
        model_name: 使用的模型名称。
        temperature: 控制输出随机性，0.0-2.0，越低越确定。

    Returns:
        str: 从LLM返回的完整文本响应或错误信息。
    """
    if is_demo_mode():
        if is_json_output:
            return "{}"
        return "DEMO_MODE_ACTIVE"

    model = model_name or CHAT_MODEL_NAME
    openrouter_requested = _should_use_openrouter(model)
    if openrouter_requested and not OPENROUTER_API_KEY:
        return f"Error calling LLM API: OPENROUTER_API_KEY is required for model '{model}'."
    use_openrouter = openrouter_requested and bool(OPENROUTER_API_KEY)

    last_exception = None
    for attempt in range(_MAX_RETRIES):
        try:
            if use_openrouter:
                routed_model = model
                print(f"calling openrouter model: {routed_model}")
                client = get_openrouter_client()

                openrouter_kwargs = {
                    "model": routed_model,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": temperature,
                }
                # OpenRouter也支持response_format，当期望JSON输出时传递
                if is_json_output:
                    openrouter_kwargs["response_format"] = {"type": "json_object"}
                    if "json" not in prompt.lower():
                        openrouter_kwargs["messages"][0]["content"] += "\n\nPlease return the result in JSON format."

                completion = client.chat.completions.create(**openrouter_kwargs)
                return completion.choices[0].message.content

            else:
                routed_model = model
                print(f"calling qwen model: {routed_model}")
                client = get_qwen_client()

                chat_completion_kwargs = {
                    "model": routed_model,
                    "messages": [
                        {"role": "system", "content": "你是一个遵循指令的、有用的助手。"},
                        {"role": "user", "content": prompt}
                    ],
                    "stream": True,
                    "temperature": temperature
                }

                if is_json_output:
                    chat_completion_kwargs["response_format"] = {"type": "json_object"}
                    if "json" not in prompt.lower():
                        chat_completion_kwargs["messages"][1]["content"] += "\n\n请以JSON格式返回结果。"

                stream = client.chat.completions.create(**chat_completion_kwargs)

                full_response = ""
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content

                return full_response

        except Exception as e:
            last_exception = e
            if _is_transient_error(e) and attempt < _MAX_RETRIES - 1:
                delay = _RETRY_BASE_DELAY * (2 ** attempt)
                print(f"LLM API 瞬态错误 (attempt {attempt + 1}/{_MAX_RETRIES}): {e}  — {delay}s 后重试")
                time.sleep(delay)
                continue
            # 非瞬态错误或已耗尽重试次数，立即退出
            break

    print(f"LLM API 调用失败: {last_exception}")
    return f"Error calling LLM API: {last_exception}"
