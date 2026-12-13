"""读侧回归：3.5.0 的 TokenUsage 必须能被 magpie 的流式接管**读**下来。

背景
----
3.5.0 把 ``LLMStreamChunk.usage`` 换成 ``core.provider.TokenUsage``（frozen dataclass）。
magpie 的两条流式接管（Anthropic / OpenAI）都会把核心流里的 usage 记进账本：

    if chunk.usage: final_usage = chunk.usage
    ...
    self.ledger.record_usage(final_usage.get("input_tokens"), ...)   # ← 3.5.0 上炸

后果不是"少记一笔"——它在**流结束后**抛 AttributeError，整次 LLM 调用被判失败。
本测试直接驱动 `_exec_openai_stream`，喂 3.5.0 形态的 chunk，锁住：
  R1 不抛异常；
  R2 账本记到了正确用量（input 含 cache_read、cached 正确）；
  R3 产出的所有 chunk 原样透传（内容零改动）。

Run: python3 tests/test_stream_usage_read_35.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.makedirs("/tmp/mag_read/data", exist_ok=True)
os.chdir("/tmp/mag_read")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

FW = os.environ.get("KIRA_FW") or os.environ.get("KIRAAI_ROOT")
if FW and os.path.isdir(os.path.join(FW, "core")):
    sys.path.insert(0, FW)

# 与框架一致：按 manifest 的 plugin_id 注册包（与克隆目录名无关）
_PID = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["plugin_id"]
if "plugins" not in sys.modules:
    import types

    pkg = types.ModuleType("plugins")
    pkg.__path__ = [str(ROOT.parent)]
    sys.modules["plugins"] = pkg
import types  # noqa: E402

_mod = types.ModuleType(f"plugins.{_PID}")
_mod.__path__ = [str(ROOT)]
sys.modules.setdefault(f"plugins.{_PID}", _mod)

import importlib  # noqa: E402

main_mod = importlib.import_module(f"plugins.{_PID}.main")
MagpieACPCachePlugin = main_mod.MagpieACPCachePlugin

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(("  PASS  " if cond else "  FAIL  ") + label + ((" — " + str(detail)) if detail else ""))


def make_usage(*values):
    try:
        from core.provider.token_usage import TokenUsage

        return TokenUsage(*values)
    except ImportError:
        return {"input_tokens": values[0], "output_tokens": values[1], "cached_tokens": values[2]}


class _Chunk:
    def __init__(self, text="", final=False, usage=None):
        self.delta_text = text
        self.delta_reasoning = ""
        self.tool_calls_delta = []
        self.is_final = final
        self.finish_reason = "stop" if final else ""
        self.usage = usage


class _FakeBus:
    def __init__(self):
        self.subs = {}

    def subscribe(self, ev, fn):
        self.subs.setdefault(ev, []).append(fn)

    def unsubscribe(self, ev, fn):
        if ev in self.subs and fn in self.subs[ev]:
            self.subs[ev].remove(fn)


async def main() -> int:
    from core.agent.message import OpenAIMessage
    from core.provider.llm_model import LLMRequest

    ctx = SimpleNamespace(event_bus=_FakeBus())
    cfg = {
        "section_general": {"enabled": True, "auto_detect": True},
        "section_thinking": {"thinking_effort": "low"},
        "section_ledger": {"enable_ledger": True, "max_cached_turns": 25},
        "section_compat": {"fix_anthropic_stream_usage": True},
    }
    plugin = MagpieACPCachePlugin(ctx, cfg)
    await plugin.initialize()

    try:
        captured_usage = []
        orig_record = plugin.ledger.record_usage

        def spy(inp, cached):
            captured_usage.append((inp, cached))
            return orig_record(inp, cached)

        plugin.ledger.record_usage = spy

        model_info = SimpleNamespace(
            model_name="agy-cli/gemini-4-hydrogen",
            provider_name="magpie（OpenAI）",
            provider_id="p_magpie",
            provider_config={"base_url": "http://127.0.0.1:3425", "api_key": "magpie"},
            model_config={"max_tokens": 4096, "timeout": 120, "section_advanced": {}},
        )

        from core.provider.openai_compatible import OpenAICompatibleLLMClient

        client = OpenAICompatibleLLMClient(model_info)

        emitted = [
            _Chunk("你"),
            _Chunk("好"),
            # 3.5.0 的形态：流结束后补一个只带 usage 的快照 chunk
            _Chunk(usage=make_usage(1200, 30, 900)),
            _Chunk(final=True),
        ]

        async def original(_self, _request, **_kw):
            for c in emitted:
                yield c

        req = LLMRequest(
            messages=[
                OpenAIMessage(role="system", content="Persona"),
                OpenAIMessage(role="user", content="hi"),
            ]
        )

        got = []

        async def run():
            async for chunk in plugin._exec_openai_stream(
                client, req, original, main_mod.CircuitBreaker("test"), (0, 0), {}
            ):
                got.append(chunk)

        error = None
        try:
            await run()
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"

        check("R1 读 3.5.0 形态的 usage 不抛异常", error is None, error)
        text = "".join(c.delta_text for c in got)
        check("R3 chunk 原样透传（内容零改动）", text == "你好" and len(got) == len(emitted),
              f"text={text!r} n={len(got)}")
        check("R2 账本记到了用量", bool(captured_usage), captured_usage)
        if captured_usage:
            check("R2 input=1200 / cached=900", captured_usage[-1] == (1200, 900), captured_usage[-1])
    finally:
        await plugin.terminate()

    ok = all(results)
    print(f"\nTOTAL {sum(results)}/{len(results)} passed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
