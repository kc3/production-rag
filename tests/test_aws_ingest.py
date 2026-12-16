"""scripts/aws_ingest.py with fake AWS clients."""

import runpy
from pathlib import Path

import pytest

mod = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "scripts" / "aws_ingest.py")
)
STACK = {
    "cluster": "c",
    "task_definition": "t",
    "subnets": ["s1"],
    "security_group": "sg",
    "log_group": "/production-rag/app",
}


class NotFound(Exception):
    pass


class FakeLogs:
    """Pages as CloudWatch returns them: the last token repeats when there is no more."""

    class exceptions:
        ResourceNotFoundException = NotFound

    def __init__(self, pages):
        self.pages, self.calls = pages, 0

    def get_log_events(self, nextToken="0", **kwargs):
        assert kwargs["logStreamName"] == "ecs/api/abc"
        self.calls += 1
        if self.calls == 1:
            raise NotFound  # the stream appears only once the container starts
        i = int(nextToken)
        events = self.pages[i] if i < len(self.pages) else []
        return {
            "events": [{"message": m} for m in events],
            "nextForwardToken": str(min(i + 1, len(self.pages))),
        }


class FakeEcs:
    def __init__(self, tasks):
        self.tasks = iter(tasks)

    def describe_tasks(self, **kwargs):
        return {"tasks": [next(self.tasks)]}


def task(status, **api):
    return {
        "lastStatus": status,
        "stoppedReason": "because",
        "containers": [{"name": "migrate", "exitCode": 0}, {"name": "api", **api}],
    }


def follow(monkeypatch, tasks, pages):
    monkeypatch.setattr(mod["time"], "sleep", lambda s: None)
    return mod["follow"](FakeEcs(tasks), FakeLogs(pages), STACK, "arn:aws:ecs:x/c/abc")


def test_request_runs_all_steps_and_is_tagged():
    r = mod["run_task_request"](STACK, "Me me@example.com")
    [override] = r["overrides"]["containerOverrides"]
    assert override["name"] == "api" and override["command"][:2] == ["sh", "-c"]
    assert override["command"][2] == (
        "python -m rag_app.ingest.edgar && python -m rag_app.ingest.chunking"
        " && python -m rag_app.ingest.embed"
    )
    assert r["propagateTags"] == "TASK_DEFINITION"


def test_prints_each_line_once_and_returns_the_exit_code(monkeypatch, capsys):
    tasks = [task("PENDING"), task("RUNNING"), task("STOPPED", exitCode=3)]
    assert follow(monkeypatch, tasks, [["one", "two"], ["three"]]) == 3
    assert capsys.readouterr().out.split() == ["one", "two", "three"]


def test_a_task_that_never_started_is_a_failure(monkeypatch, capsys):
    assert follow(monkeypatch, [task("STOPPED")], []) == 1
    assert "because" in capsys.readouterr().out


def test_needs_a_contact(monkeypatch):
    monkeypatch.delenv("SEC_CONTACT", raising=False)
    with pytest.raises(SystemExit, match="SEC_CONTACT"):
        mod["main"]()
