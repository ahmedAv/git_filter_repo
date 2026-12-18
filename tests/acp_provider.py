"""Launch the real CLI with a file-scripted provider, including across provider restarts."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from shlex import quote
from types import SimpleNamespace

from fake import _Stream, reply


class ScriptStream(_Stream):
    def __init__(self, msg, stall):
        super().__init__(msg)
        self.stall = stall

    def __iter__(self):
        for block in self.msg.content:
            if block.type == "thinking":
                yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(
                    type="thinking_delta", thinking=block.thinking))
        yield from super().__iter__()
        if self.stall:
            (Path(os.environ["ACP_TEST_DIR"]) / "provider-blocked").write_text(str(os.getpid()), encoding="utf-8")
            time.sleep(60)


class ScriptModel:
    def __init__(self):
        self.root = Path(os.environ["ACP_TEST_DIR"])
        self.beta = SimpleNamespace(messages=self)

    def next(self, method, kwargs):
        path = self.root / "requests.jsonl"
        index = len(path.read_bytes().splitlines()) if path.exists() else 0
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"method": method, "pid": os.getpid(), **kwargs}) + "\n")
        step = json.loads((self.root / "script.json").read_text(encoding="utf-8"))[index]
        assert step.get("method", "stream") == method
        if "error" in step:
            raise RuntimeError(step["error"])
        blocks = step["blocks"]
        for b in blocks:
            if b.get("input", {}).get("command") == "TEST_LONG_SHELL":
                b["input"]["command"] = " ".join(quote(Path(p).as_posix()) for p in (sys.executable, self.root / "child.py"))
        return reply(*blocks, stop=step.get("stop", "end_turn"), model=kwargs["model"]), step.get("stall", False)

    def stream(self, **kw):
        return ScriptStream(*self.next("stream", kw))

    def create(self, **kw):
        return self.next("create", kw)[0]

    def count_tokens(self, **kw):
        return SimpleNamespace(input_tokens=42)


def factory(cfg):
    print("provider diagnostic", flush=True)
    os.write(1, b"raw provider diagnostic\n")
    subprocess.run([sys.executable, "-c", "print('child diagnostic')"], check=True)
    return ScriptModel()


def judge(state):
    with (Path(os.environ["ACP_TEST_DIR"]) / "judge.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(state) + "\n")
    return {"answers": {"verdict": {"choice": "allow", "confidence": 1.0}}}


def simulate_posix_jobs():
    """Replace only the process boundary so Windows can exercise POSIX job bookkeeping."""
    from mini import tools

    root = Path(os.environ["ACP_TEST_DIR"])
    pids = {"echo owner timeout": 41001, "echo owner background": 41002,
            "echo visitor timeout": 41003, "echo visitor stop": 41004}
    running = {}

    def spawn(args, cwd, shell=False, command=None):
        pid = pids.get(command, 41999)
        proc = SimpleNamespace(pid=pid, returncode=None)
        log = root / f"job-{pid}.log"
        log.write_text("", encoding="utf-8")

        def wait(timeout=None):
            if pid in (41001, 41003, 41004):
                raise subprocess.TimeoutExpired(command, timeout)
            if command.startswith("kill -- -"):
                running[int(command.removeprefix("kill -- -"))].returncode = -15
            proc.returncode = 0
            return 0

        proc.wait, proc.poll = wait, lambda: proc.returncode
        running[pid] = proc
        return proc, log

    def stop(proc, sig=None):
        with (root / "exited-jobs.txt").open("a", encoding="utf-8") as f:
            f.write(f"{proc.pid}\n")

    tools.WINDOWS = False
    tools.spawn, tools.reap, tools.stop = spawn, lambda *args: None, stop
    tools.group_running = lambda pid: False


if __name__ == "__main__":
    import acp_provider
    from mini import acp, cli

    if os.environ.get("ACP_TEST_POSIX_JOBS") == "1":
        simulate_posix_jobs()

    def run(args, output, argument_error):
        print("agent diagnostic", flush=True)
        os.write(1, b"raw agent diagnostic\n")
        serve(args, output, argument_error, acp_provider.factory, acp_provider.judge)

    serve = acp.serve
    acp.serve = run
    cli.main()
