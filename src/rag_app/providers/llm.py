"""Chat model providers.

Pick one with a spec string, "<provider>:<model>", from RAG_LLM or the CLI:

    bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0   (default)
    ollama:qwen2.5:7b                                         (local, Project 2)
    openai:gpt-4.1-mini                                       (needs OPENAI_API_KEY)

Without RAG_LLM, the Bedrock model comes from RAG_CHAT_MODEL, so existing .env
files keep working. Ollama and OpenAI share one client: Ollama serves an
OpenAI-compatible API. Any other OpenAI-compatible vendor fits the same way.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_BEDROCK_MODEL = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
OLLAMA_URL = os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434/v1")


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = (
        None  # "end_turn"/"stop" = finished; "max_tokens"/"length" = cut off
    )


class ChatModel(Protocol):
    """`complete` returns the whole reply. Models that can also stream implement
    `stream`: text fragments as they arrive, then one Completion with the full text
    and token counts."""

    model: str

    async def complete(
        self, system: str, user: str, max_tokens: int = 1024
    ) -> Completion: ...


class BedrockChat:
    """Bedrock's Converse API: one request shape for every model family on Bedrock."""

    provider = "aws.bedrock"  # OTel gen_ai.provider.name

    def __init__(
        self,
        model: str = DEFAULT_BEDROCK_MODEL,
        client: Any = None,
        concurrency: int = 4,
    ) -> None:
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
            )
        self.model, self.client = model, client
        self._slots = asyncio.Semaphore(concurrency)

    def _call(self, system: str, user: str, max_tokens: int) -> Completion:
        resp = self.client.converse(
            modelId=self.model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
        )
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        usage = resp.get("usage", {})
        return Completion(
            text.strip(),
            usage.get("inputTokens"),
            usage.get("outputTokens"),
            resp.get("stopReason"),
        )

    async def complete(
        self, system: str, user: str, max_tokens: int = 1024
    ) -> Completion:
        async with self._slots:
            return await asyncio.to_thread(self._call, system, user, max_tokens)

    def _stream_into(self, system: str, user: str, max_tokens: int, put: Any) -> None:
        """Runs in a worker thread: boto3's event stream is blocking."""
        try:
            resp = self.client.converse_stream(
                modelId=self.model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
            )
            usage: dict[str, Any] = {}
            stop = None
            for event in resp["stream"]:
                if "contentBlockDelta" in event:
                    text = event["contentBlockDelta"]["delta"].get("text")
                    if text:
                        put(text)
                elif "messageStop" in event:
                    stop = event["messageStop"].get("stopReason")
                elif "metadata" in event:
                    usage = event["metadata"].get("usage", {})
            put(
                Completion(
                    "", usage.get("inputTokens"), usage.get("outputTokens"), stop
                )
            )
        except Exception as exc:  # noqa: BLE001 - re-raised in the event loop
            put(exc)

    async def stream(
        self, system: str, user: str, max_tokens: int = 1024
    ) -> AsyncIterator[str | Completion]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()

        def put(item: Any) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        async with self._slots:
            worker = asyncio.create_task(
                asyncio.to_thread(self._stream_into, system, user, max_tokens, put)
            )
            parts: list[str] = []
            while True:
                item = await queue.get()
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, Completion):
                    yield Completion(
                        "".join(parts).strip(),
                        item.input_tokens,
                        item.output_tokens,
                        item.stop_reason,
                    )
                    break
                parts.append(item)
                yield item
            await worker


class OpenAICompatibleChat:
    """Chat Completions API: OpenAI, Ollama, or any compatible server."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any = None,
        provider: str = "openai",
    ) -> None:
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model, self.client, self.provider = model, client, provider

    async def complete(
        self, system: str, user: str, max_tokens: int = 1024
    ) -> Completion:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0,
        )
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return Completion(
            (choice.message.content or "").strip(),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            choice.finish_reason,
        )

    async def stream(
        self, system: str, user: str, max_tokens: int = 1024
    ) -> AsyncIterator[str | Completion]:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        parts: list[str] = []
        finish, usage = None, None
        async for chunk in resp:
            if chunk.choices:
                text = chunk.choices[0].delta.content
                finish = chunk.choices[0].finish_reason or finish
                if text:
                    parts.append(text)
                    yield text
            usage = getattr(chunk, "usage", None) or usage
        yield Completion(
            "".join(parts).strip(),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            finish,
        )


def get_chat_model(spec: str | None = None) -> ChatModel:
    spec = (
        spec
        or os.environ.get("RAG_LLM")
        or f"bedrock:{os.environ.get('RAG_CHAT_MODEL', DEFAULT_BEDROCK_MODEL)}"
    )
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"Expected <provider>:<model>, got {spec!r}")
    if provider == "bedrock":
        return BedrockChat(model)
    if provider == "ollama":
        return OpenAICompatibleChat(
            model, base_url=OLLAMA_URL, api_key="ollama", provider="ollama"
        )
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("Set OPENAI_API_KEY to use openai: models")
        return OpenAICompatibleChat(model, api_key=key)
    raise ValueError(
        f"Unknown chat provider {provider!r}; expected bedrock, ollama or openai"
    )
