import sys

import pytest

# Stands in for devloop in the eval tests: it changes the repo as its options
# say, and saves a transcript like a real run. It imports devloop, which the
# evals let it do even when devloop is not installed.
FAKE_AGENT = """\
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from devloop.contracts import (
    AssistantMessage,
    LLMResponse,
    ModelReplied,
    RunFinished,
    RunStarted,
    StepStarted,
    Usage,
)
from devloop.transcript import TranscriptWriter

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("prompt")
parser.add_argument("--patch", type=Path, help="Apply this patch to the repo.")
parser.add_argument(
    "--append", nargs=2, action="append", default=[], metavar=("PATH", "TEXT")
)
parser.add_argument("--save-env", metavar="NAME", help="Write it to env.txt.")
parser.add_argument("--sleep", type=float, default=0)
parser.add_argument("--no-transcript", action="store_true")
parser.add_argument("--answer", default="Done.")
parser.add_argument("--steps", type=int, default=3)
parser.add_argument("--tokens", type=int, nargs=2, default=[1000, 200])
parser.add_argument("--exit-code", type=int, default=0)
args = parser.parse_args()

print(f"fake agent: {args.prompt}", flush=True)
if args.patch:
    subprocess.run(
        ["git", "apply", "--ignore-whitespace", str(args.patch)],
        cwd=args.repo,
        check=True,
    )
for path, text in args.append:
    with open(args.repo / path, "a", encoding="utf-8") as file:
        file.write(text)
if args.save_env:
    value = os.environ.get(args.save_env, "")
    (args.repo / "env.txt").write_text(value, encoding="utf-8")

writer = None
if not args.no_transcript:
    writer = TranscriptWriter(args.repo, meta={"task": args.prompt, "model": "fake"})
    writer(RunStarted(task=args.prompt))
    writer(StepStarted(step=1))
time.sleep(args.sleep)
if writer is not None:
    usage = Usage(input_tokens=args.tokens[0], output_tokens=args.tokens[1])
    message = AssistantMessage(content=args.answer)
    reply = LLMResponse(message=message, stop_reason="end_turn", usage=usage)
    writer(ModelReplied(step=1, response=reply))
    writer(
        RunFinished(
            status="completed", steps=args.steps, usage=usage, summary=args.answer
        )
    )
    writer.close()
sys.exit(args.exit_code)
"""


@pytest.fixture
def fake_agent(tmp_path):
    """Return a function that gives the --agent-cmd of a fake agent.

    Its arguments are the agent's options, like "--patch", path.
    """
    script = tmp_path / "fake_agent.py"
    script.write_text(FAKE_AGENT, encoding="utf-8")

    def command(*options):
        return [sys.executable, str(script), "{repo}", "{prompt}", *map(str, options)]

    return command
