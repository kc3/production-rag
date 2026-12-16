"""Record real answers to the demo page's example questions into site/examples.json.

    python scripts/record_examples.py                     # API on localhost:8000
    python scripts/record_examples.py https://host.example

The page shows these while the API is asleep. Run it again when the pipeline changes.
"""

import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "site" / "examples.json"
KEEP = ("text", "refused", "reason", "passages", "cited")


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
    examples = json.loads(EXAMPLES.read_text())
    for example in examples:
        request = urllib.request.Request(
            f"{base}/v1/ask",
            json.dumps({"question": example["question"]}).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            answer = json.load(response)
        example["answer"] = {k: answer[k] for k in KEEP}
        example["recorded_on"] = date.today().isoformat()
        print(f"{example['question']}\n  {answer['text']}\n")
    EXAMPLES.write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
