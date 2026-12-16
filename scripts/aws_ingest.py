"""Run the ingest pipeline on AWS, as a one-off task next to the API.

    SEC_CONTACT="Your Name you@example.com" python scripts/aws_ingest.py

Downloads the filings to S3, chunks them and embeds the chunks, with the image and the
settings the API is running. The database is private, so this cannot run from a laptop.
Every step skips work that is already done, so it is safe to run again.
"""

import json
import os
import subprocess
import sys
import time
from typing import Any

STEPS = "edgar", "chunking", "embed"


def run_task_request(stack: dict[str, Any], contact: str) -> dict[str, Any]:
    command = " && ".join(f"python -m rag_app.ingest.{step}" for step in STEPS)
    return {
        "cluster": stack["cluster"],
        "taskDefinition": stack["task_definition"],
        "launchType": "FARGATE",
        "propagateTags": "TASK_DEFINITION",  # counts its cost towards the project
        "networkConfiguration": {
            "awsvpcConfiguration": {
                "subnets": stack["subnets"],
                "securityGroups": [stack["security_group"]],
                "assignPublicIp": "ENABLED",
            }
        },
        "overrides": {
            "containerOverrides": [
                {
                    "name": "api",
                    "command": ["sh", "-c", command],
                    "environment": [{"name": "SEC_CONTACT", "value": contact}],
                }
            ]
        },
    }


def terraform_output(name: str) -> Any:
    out = subprocess.run(
        ["terraform", "-chdir=infra", "output", "-json", name],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def follow(ecs: Any, logs: Any, stack: dict[str, Any], task_arn: str) -> int:
    """Print the task's log until it stops. Returns its exit code."""
    stream = {
        "logGroupName": stack["log_group"],
        "logStreamName": f"ecs/api/{task_arn.rsplit('/', 1)[-1]}",
        "startFromHead": True,
    }
    token: dict[str, str] = {}
    while True:
        task = ecs.describe_tasks(cluster=stack["cluster"], tasks=[task_arn])["tasks"][
            0
        ]
        stopped = task["lastStatus"] == "STOPPED"
        while True:
            try:
                page = logs.get_log_events(**stream, **token)
            except logs.exceptions.ResourceNotFoundException:
                break  # no output yet
            for event in page["events"]:
                print(event["message"], flush=True)
            if token.get("nextToken") == page["nextForwardToken"]:
                break  # caught up
            token = {"nextToken": page["nextForwardToken"]}
        if stopped:
            api = next(c for c in task["containers"] if c["name"] == "api")
            if "exitCode" not in api:
                print(f"The task never ran: {task.get('stoppedReason')}")
                return 1
            return api["exitCode"]
        time.sleep(5)


def main() -> int:
    contact = os.environ.get("SEC_CONTACT", "")
    if "@" not in contact:
        raise SystemExit(
            'Set SEC_CONTACT, e.g. SEC_CONTACT="Your Name you@example.com"'
        )
    if not terraform_output("awake"):
        raise SystemExit("The stack is asleep. Run `make wake` first.")
    stack = terraform_output("run_task")

    import boto3

    ecs, logs = boto3.client("ecs"), boto3.client("logs")
    response = ecs.run_task(**run_task_request(stack, contact))
    if response["failures"]:
        raise SystemExit(f"Could not start the task: {response['failures']}")
    task_arn = response["tasks"][0]["taskArn"]
    print(f"Started {task_arn.rsplit('/', 1)[-1]}; its log follows in a minute or so.")
    code = follow(ecs, logs, stack, task_arn)
    print("Ingest finished." if code == 0 else f"Ingest failed with exit code {code}.")
    return code


if __name__ == "__main__":
    sys.exit(main())
