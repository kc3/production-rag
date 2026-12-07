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
    model: str

    async def complete(
        self, system: str, user: str, max_tokens: int = 1024
    ) -> Completion: ...


class BedrockChat:
    """Bedrock's Converse API: one request shape for every model family on Bedrock."""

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


class OpenAICompatibleChat:
    """Chat Completions API: OpenAI, Ollama, or any compatible server."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model, self.client = model, client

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
        return OpenAICompatibleChat(model, base_url=OLLAMA_URL, api_key="ollama")
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("Set OPENAI_API_KEY to use openai: models")
        return OpenAICompatibleChat(model, api_key=key)
    raise ValueError(
        f"Unknown chat provider {provider!r}; expected bedrock, ollama or openai"
    )
