"""KiraAI 3.4 / 3.5 两代「流式 token 用量」形态兼容层。

背景
----
* 3.4 及以前：``LLMStreamChunk.usage`` 是 ``dict``（input_tokens / output_tokens /
  cached_tokens）；框架本身不消费它，只有插件读。
* **3.5.0 起**：改成 ``core.provider.TokenUsage``（frozen dataclass，同名字段），
  并且 ``BaseAgentExecutor`` 的原生流式路径会调用 ``usage.merge(chunk.usage)``，
  流结束后还会补发一个只带 usage 的快照 chunk。

因此：
  · **读**：必须同时接受 dict 与对象（旧代码 ``usage.get(...)`` 在 3.5.0 上直接
    AttributeError ⇒ 提速器整体回落非流式 / 台账记不到用量）。
  · **写**：新核心上必须产出 ``TokenUsage``，否则框架 ``merge`` 会炸
    （AttributeError: 'dict' object has no attribute 'input_tokens'）。
    旧核心仍产出 dict，保持逐字节等价。

本模块只做"取/造"，不改动框架对象，也不缓存任何状态。
"""
from __future__ import annotations

from typing import Any

try:  # 3.5.0+
    from core.provider.token_usage import TokenUsage as _TokenUsage
except Exception:  # 3.4 及以前没有这个模块
    _TokenUsage = None


def core_has_token_usage() -> bool:
    """当前核心是否提供 TokenUsage（3.5.0+）。"""
    return _TokenUsage is not None


def usage_values(usage: Any) -> tuple[Any, Any, Any]:
    """把任意一代的 usage 归一成 (input, output, cached)，只读。"""
    if usage is None:
        return None, None, None
    if isinstance(usage, dict):
        return (
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            usage.get("cached_tokens"),
        )
    return (
        getattr(usage, "input_tokens", None),
        getattr(usage, "output_tokens", None),
        getattr(usage, "cached_tokens", None),
    )


def make_usage(input_tokens: Any, output_tokens: Any, cached_tokens: Any) -> Any:
    """按当前核心的形态构造 usage（3.5.0+ → TokenUsage；旧核心 → dict）。"""
    if _TokenUsage is not None:
        return _TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
    }
