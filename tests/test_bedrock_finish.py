"""Offline tests for the Bedrock finish-reason check used by the Ragas judge."""

import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "run_ragas", ROOT / "eval" / "run_ragas.py"
)
run_ragas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_ragas)


def _result(normalized):
    gen = ChatGeneration(
        message=AIMessage(
            content="{}",
            response_metadata={
                "finish_reason": {"end_turn": "end_turn", "max_tokens": "max_tokens"}[
                    normalized[0]
                ],
                "normalized_finish_reason": normalized[1],
            },
        ),
        generation_info={
            "finish_reason": {"end_turn": "end_turn", "max_tokens": "max_tokens"}[
                normalized[0]
            ],
            "normalized_finish_reason": normalized[1],
        },
    )
    return LLMResult(generations=[[gen]])


def test_end_turn_counts_as_finished():
    assert run_ragas.bedrock_is_finished(_result(("end_turn", "stop")))


def test_max_tokens_counts_as_unfinished():
    assert not run_ragas.bedrock_is_finished(_result(("max_tokens", "length")))


def test_unknown_reason_does_not_block():
    gen = ChatGeneration(message=AIMessage(content="{}"))
    assert run_ragas.bedrock_is_finished(LLMResult(generations=[[gen]]))
