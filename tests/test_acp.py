"""Use the SDK client over process pipes. Only provider calls and the editor's decisions are scripted."""
import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import pytest
from acp import RequestError, connect_to_agent, spawn_stdio_transport
from acp import schema as wire

from fake import text, tool
from mini.session import Session
from test_mini import assert_append_only


HERE = Path(__file__).parent
DEADLINE = 10


class TestEditorClient:
    __test__ = False

    def __init__(self, outcomes):
        self.updates, self.permissions = [], []
        self.outcomes = iter(outcomes)
        self.permission_pending = asyncio.Event()
        self.permission_cancelled = asyncio.Event()
        self.changed = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)
        self.changed.set()

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        assert [(o.option_id, o.kind) for o in options] == [("allow", "allow_once"), ("reject", "reject_once")]
        self.permissions.append(tool_call)
        choice = next(self.outcomes)
        self.permission_pending.set()
        if choice == "wait":
            await self.permission_cancelled.wait()
            return wire.RequestPermissionResponse(outcome=wire.DeniedOutcome(outcome="cancelled"))
        return wire.RequestPermissionResponse(outcome=wire.AllowedOutcome(option_id=choice))

    async def until(self, predicate):
        async with asyncio.timeout(DEADLINE):
            while not any(predicate(u) for u in self.updates):
                self.changed.clear()
                await self.changed.wait()


@asynccontextmanager
async def editor(root, *args, outcomes=(), notices=False, installed=False, posix_jobs=False):
    root = root.resolve()
    home = root / "home"
    home.mkdir(exist_ok=True)
    env = {"MINI_HOME": str(home), "ACP_TEST_DIR": str(root), "PYTHONUTF8": "1",
           "MINI_MODEL": "claude-opus-5-5", "MINI_NO_WEB": "1", "MINI_NO_TASK": "0", "MINI_COMPACT_AT": "200000"}
    if posix_jobs:
        env["ACP_TEST_POSIX_JOBS"] = "1"
    client = TestEditorClient(outcomes)
    raw = []
    requests = root / "requests.jsonl"
    before = requests.stat().st_size if requests.exists() else 0
    launcher = (str(Path(sys.executable).with_name("mini.exe" if os.name == "nt" else "mini")),) if installed else (
        sys.executable, str(HERE / "acp_provider.py"))
    async with spawn_stdio_transport(*launcher, "--acp", *args,
                                     cwd=root, env=env) as (stdout, stdin, process):
        protocol = asyncio.StreamReader()

        async def forward():
            try:
                while line := await stdout.readline():
                    raw.append(line)
                    protocol.feed_data(line)
            finally:
                protocol.feed_eof()

        reader = asyncio.create_task(forward())
        stderr = asyncio.create_task(process.stderr.read())
        agent = connect_to_agent(client, stdin, protocol)
        try:
            cap = wire.ClientCapabilities(session=wire.ClientSessionCapabilities(notices=wire.NoticeCapabilities())) if notices else None
            init = await asyncio.wait_for(agent.initialize(protocol_version=1, client_capabilities=cap), DEADLINE)
            assert init.protocol_version == 1 and init.agent_capabilities.load_session
            assert not init.agent_capabilities.mcp_capabilities.http
            yield agent, client
        finally:
            stdin.close()
            await asyncio.wait_for(process.wait(), DEADLINE)
            await reader
            await agent.close()
            diagnostics = await stderr
            assert process.returncode == 0, diagnostics.decode()
            if not installed:
                assert b"agent diagnostic" in diagnostics and b"raw agent diagnostic" in diagnostics
    assert raw and all(line.endswith(b"\n") and b"\r" not in line for line in raw)
    assert all(json.loads(line)["jsonrpc"] == "2.0" for line in raw)
    if requests.exists() and requests.stat().st_size > before:
        assert b"provider diagnostic" in diagnostics
        assert b"raw provider diagnostic" in diagnostics
        assert b"child diagnostic" in diagnostics


def script(root, *steps):
    (root / "script.json").write_text(json.dumps(steps), encoding="utf-8")


def step(*blocks, **kw):
    return {"blocks": blocks, **kw}


def read_requests(root):
    return [json.loads(s) for s in (root / "requests.jsonl").read_text(encoding="utf-8").splitlines()]


def verify_sessions(root, requests):
    """Prove both the request prefix and the tool pairing persisted on disk, including child sessions."""
    for path in sorted((root / "home").glob("sessions/*/*.jsonl")):
        events = Session(path).events()
        meta = events[0]
        assert meta["kind"] == "meta" and sum(e["kind"] == "meta" for e in events) == 1
        matching = [r for r in requests if r["tools"] == meta["tools"] and r["method"] == "stream"]
        assert matching
        segment = []
        for request in matching:
            # Compaction starts a new prefix. Every other request must extend its previous prefix.
            if request["messages"][0]["role"] == "assistant":
                if segment and segment[0]["messages"][0]["role"] != "assistant":
                    assert_append_only(segment)
                    assert any(e["kind"] == "compact" and e["messages"][0] == request["messages"][0] for e in events)
                    segment = []
            segment.append(request)
        assert_append_only(segment)
        messages = [m for e in events for m in (
            e["messages"] if e["kind"] == "msgs" else [e["message"]] if e["kind"] == "msg" else [])]
        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            ids = [b["id"] for b in message["content"] if b["type"] == "tool_use"]
            if ids:
                assert messages[i + 1]["role"] == "user"
                assert [b["tool_use_id"] for b in messages[i + 1]["content"] if b["type"] == "tool_result"] == ids


async def prompt(agent, sid, content):
    return (await asyncio.wait_for(agent.prompt(session_id=sid, prompt=[wire.TextContentBlock(text=content)]),
                                   DEADLINE)).stop_reason


def chunks(ui, kind="agent_message_chunk"):
    return [u.content.text for u in ui.updates if u.session_update == kind]


def final_call(ui, tid):
    return next(u for u in ui.updates if u.session_update == "tool_call_update" and u.tool_call_id == tid
                and u.status in ("completed", "failed"))


async def wait_for_pid(path):
    async with asyncio.timeout(DEADLINE):
        while True:
            if path.exists() and (pid := path.read_text()).isdigit():
                return int(pid)
            await asyncio.sleep(0.02)


def process_alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            assert ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER: the process has exited
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT: still running
        finally:
            kernel.CloseHandle(handle)
    if Path(f"/proc/{pid}/stat").is_file():  # a zombie is already stopped, including in Linux containers
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_acp_edit_permission_slash_commands_and_replay_across_restart(tmp_path):
    (tmp_path / "draft.txt").write_bytes(b"old\r\n")
    thought = {"type": "thinking", "thinking": "Working it out", "signature": "opaque"}
    script(tmp_path,
           step(thought, text("I can edit this."), tool("read", {"path": "draft.txt"}, "read"),
                tool("edit", {"path": "draft.txt", "old": "old\n", "new": "new\n"}, "edit"), stop="tool_use"),
           step(text("Edited.")),
           step(tool("bash", {"command": "echo granted > granted.txt"}, "allowed"),
                tool("bash", {"command": "echo denied > denied.txt"}, "denied"),
                tool("bash", {"command": "echo unknown > unknown.txt"}, "unknown"), stop="tool_use"),
           step(text("Permissions handled.")),
           step(text("Memory checked.")),
           step({"type": "compaction", "content": "Summary.", "signature": "summary-sig"}, method="create", stop="compaction"),
           step(text("Continued from the summary.")))

    async def journey():
        cwd = str(tmp_path)
        async with editor(tmp_path, "--permissions", "ask", outcomes=("allow", "reject", "fake-option")) as (agent, ui):
            new = await agent.new_session(cwd=cwd, mcp_servers=[])
            sid = new.session_id
            assert new.modes.current_mode_id == new.config_options[0].current_value == "ask"
            commands = next(u for u in ui.updates if u.session_update == "available_commands_update")
            assert {c.name for c in commands.available_commands} == {"goal", "compact", "autocompact", "effort", "context", "dream"}
            assert await prompt(agent, sid, "Please edit the draft.") == "end_turn"
            assert chunks(ui, "agent_thought_chunk") == ["Working it out"]
            assert chunks(ui) == ["I can edit this.", "Edited."]
            diff = next(c for c in final_call(ui, "edit").content if c.type == "diff")
            assert (Path(diff.path), diff.old_text, diff.new_text) == (tmp_path / "draft.txt", "old\r\n", "new\r\n")
            assert (tmp_path / "draft.txt").read_bytes() == b"new\r\n"
            usage = [u for u in ui.updates if u.session_update == "usage_update"][-1]
            assert usage.used == 1050 and usage.cost.currency == "USD" and usage.cost.amount > 0
            assert await prompt(agent, sid, "Try three commands.") == "end_turn"
            assert [p.tool_call_id for p in ui.permissions] == ["allowed", "denied", "unknown"]
            assert all(p.content and p.content[0].content.text.startswith("echo ") for p in ui.permissions)
            assert (tmp_path / "granted.txt").exists()
            assert not (tmp_path / "denied.txt").exists() and not (tmp_path / "unknown.txt").exists()
            assert [final_call(ui, tid).status for tid in ("allowed", "denied", "unknown")] == ["completed", "failed", "failed"]
            assert await prompt(agent, sid, "/effort low") == "end_turn"
            assert await prompt(agent, sid, "/context") == "end_turn"
            assert await prompt(agent, sid, "/dream") == "end_turn"
            assert await prompt(agent, sid, "/compact") == "end_turn"
            assert any("effort low" in chunk for chunk in chunks(ui))
            assert any("tokens" in chunk for chunk in chunks(ui))
            assert any("compacted" in chunk for chunk in chunks(ui))
            assert all(u.session_update not in ("notice", "plan_update", "subagent_update") for u in ui.updates)
        saved = next((tmp_path / "home").glob("sessions/*/*.jsonl"))
        prefix = saved.read_bytes()
        async with editor(tmp_path, "--permissions", "ask") as (agent, ui):
            with pytest.raises(RequestError):
                await agent.load_session(cwd=cwd, session_id=sid[:-1], mcp_servers=[])
            loaded = await agent.load_session(cwd=cwd, session_id=sid, mcp_servers=[])
            assert loaded.modes.current_mode_id == "ask"
            assert chunks(ui, "user_message_chunk") == ["Please edit the draft.", "Try three commands.",
                                                        "/effort low", "/context", "/dream", "/compact"]
            assert "Memory checked." in chunks(ui)
            assert final_call(ui, "edit").content[0].new_text == "new\r\n"
            assert final_call(ui, "denied").status == "failed"
            assert await prompt(agent, sid, "Continue.") == "end_turn"
        assert saved.read_bytes().startswith(prefix)

    asyncio.run(journey())
    requests = read_requests(tmp_path)
    assert "the user's editor" in requests[0]["system"][0]["text"]
    assert requests[1]["messages"][1]["content"][0] == thought
    assert requests[4]["output_config"] == {"effort": "low"}
    assert requests[-1]["messages"][0]["content"][0]["signature"] == "summary-sig"
    assert [b.get("is_error", False) for b in requests[3]["messages"][-1]["content"]] == [False, True, True]
    verify_sessions(tmp_path, requests)


@pytest.mark.parametrize("where", ["model", "bash", "subagent", "permission", "goal"])
def test_acp_cancel_while_work_is_blocked_then_continue(tmp_path, where):
    (tmp_path / "child.py").write_text(
        "import os, time\nfrom pathlib import Path\nPath('child.pid').write_text(str(os.getpid()))\ntime.sleep(60)\n",
        encoding="utf-8")
    if where == "bash":
        steps = [step(tool("bash", {"command": "TEST_LONG_SHELL"}, "running"),
                      tool("write", {"path": "skipped.txt", "content": "bad"}, "skipped"), stop="tool_use")]
    elif where == "permission":
        steps = [step(tool("bash", {"command": "echo bad > skipped.txt"}, "running"), stop="tool_use")]
    else:
        steps = [step(text("Beginning.")), step({"type": "thinking", "thinking": "blocked thinking",
                                                "signature": "s"}, stall=True)] if where == "goal" else [
            step({"type": "thinking", "thinking": "blocked thinking", "signature": "s"}, stall=True)]
        if where == "subagent":
            steps.insert(0, step(tool("task", {"prompt": "Do the delegated work."}, "running"), stop="tool_use"))
    script(tmp_path, *steps, step(text("Next prompt worked.")))

    async def journey():
        mode = "ask" if where == "permission" else "yes"
        async with editor(tmp_path, "--permissions", mode, outcomes=("wait",), notices=True) as (agent, ui):
            sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
            pending = asyncio.create_task(prompt(agent, sid, "/goal finish the work" if where == "goal" else "Start."))
            pid = None
            if where == "permission":
                await asyncio.wait_for(ui.permission_pending.wait(), DEADLINE)
            elif where == "bash":
                pid = await wait_for_pid(tmp_path / "child.pid")
            else:
                pid = await wait_for_pid(tmp_path / "provider-blocked")
                if where != "subagent":
                    await ui.until(lambda u: u.session_update == "agent_thought_chunk")
            if pid:
                assert process_alive(pid)
            with pytest.raises(RequestError):
                await prompt(agent, sid, "Concurrent prompt.")
            await agent.cancel(session_id=sid)
            ui.permission_cancelled.set()
            assert await asyncio.wait_for(pending, 4) == "cancelled"
            if pid:
                assert not process_alive(pid)
            if where in ("bash", "subagent", "permission"):
                assert final_call(ui, "running").status == "failed"
            if where == "bash":
                assert final_call(ui, "skipped").status == "failed"
            if where == "subagent":
                assert [u.tool_call_id for u in ui.updates if u.session_update == "tool_call"] == ["running"]
                assert chunks(ui, "agent_thought_chunk") == []
            assert not (tmp_path / "skipped.txt").exists()
            assert await prompt(agent, sid, "Try again.") == "end_turn"
            assert "Next prompt worked." in chunks(ui)
            if where == "goal":
                assert await prompt(agent, sid, "/goal status") == "end_turn"
                assert any("Goal [paused]" in chunk and "interrupted" in chunk for chunk in chunks(ui))

    asyncio.run(journey())
    requests = read_requests(tmp_path)
    if where in ("model", "subagent", "goal"):
        assert requests[-1]["pid"] != requests[-2]["pid"]
    verify_sessions(tmp_path, requests)


def test_acp_mode_policy_and_editor_mcp_are_used_without_changing_frozen_tools(tmp_path):
    name = "mcp__editor__shout"
    script(tmp_path,
           step(tool("bash", {"command": "echo shortcut > shortcut.txt"}, "yes"), stop="tool_use"),
           step(text("Auto ran.")),
           step(tool("bash", {"command": "echo allow"}, "prefix"),
                tool("bash", {"command": "echo judged > judged.txt"}, "judge"),
                tool("write", {"path": "mcp.json", "content": "{}"}, "gated"),
                tool("read", {"path": "fixture.key"}, "secret"),
                tool(name, {"text": "from the editor"}, "mcp"), stop="tool_use"),
           step(text("Judge mode ran.")),
           step(tool(name, {"text": "no longer available"}, "missing"), stop="tool_use"),
           step(text("Frozen tool stayed unavailable.")))
    server = wire.McpServerStdio(name="editor", command=sys.executable, args=[str(HERE / "echo_server.py")], env=[])

    async def journey():
        cwd = str(tmp_path)
        async with editor(tmp_path, "--permissions", "ask", "--allow", "echo allow", "--allow", "mcp__editor",
                          outcomes=("reject", "reject"), notices=True) as (agent, ui):
            sid = (await agent.new_session(cwd=cwd, mcp_servers=[server])).session_id
            config = await agent.set_config_option(config_id="mode", session_id=sid, value="yes")
            assert config.config_options[0].current_value == "yes"
            assert await prompt(agent, sid, "Auto run this.") == "end_turn"
            assert not ui.permissions and (tmp_path / "shortcut.txt").exists()
            await agent.set_session_mode(session_id=sid, mode_id="judge")
            assert await prompt(agent, sid, "Run this with the judge.") == "end_turn"
            assert [p.tool_call_id for p in ui.permissions] == ["gated", "secret"]
            denied = final_call(ui, "secret").content[0].content.text  # the editor's user rejected it, and is named
            assert denied.startswith("Denied this read") and denied.endswith("The user said no.")
            assert not (tmp_path / "mcp.json").exists()
            assert (tmp_path / "judged.txt").exists() and final_call(ui, "prefix").content[0].content.text == "allow"
            assert any("FROM THE EDITOR" in c.content.text for c in final_call(ui, "mcp").content)
            assert [u.current_mode_id for u in ui.updates if u.session_update == "current_mode_update"] == ["yes"]
            assert [u.config_options[0].current_value for u in ui.updates if u.session_update == "config_option_update"] == ["judge"]
            size = await agent.set_config_option(config_id="autocompact", session_id=sid, value="250000")
            assert size.config_options[1].current_value == "250000"  # over the run's MINI_COMPACT_AT of 200000
            assert "800000" in [o.value for o in size.config_options[1].options]  # Opus holds 872K
            assert await prompt(agent, sid, "/autocompact 1M") == "end_turn"  # more than it holds
            update = [u for u in ui.updates if u.session_update == "config_option_update"][-1]
            assert update.config_options[1].current_value == "872000"
            saved = json.loads((tmp_path / "home" / "models.json").read_text(encoding="utf-8"))
            assert saved["models"]["claude-opus-5-5"] == {"compact_at": 872000}
        async with editor(tmp_path, "--permissions", "ask", notices=True) as (agent, ui):
            await agent.load_session(cwd=cwd, session_id=sid, mcp_servers=[])
            assert any(u.session_update == "notice" and "Frozen tools unavailable" in u.title for u in ui.updates)
            assert await prompt(agent, sid, "Try the frozen tool.") == "end_turn"
            assert final_call(ui, "missing").status == "failed"
            assert "not available" in final_call(ui, "missing").content[0].content.text

    asyncio.run(journey())
    judgments = (tmp_path / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(judgments) == 1 and "echo judged > judged.txt" in judgments[0]
    requests = read_requests(tmp_path)
    assert any("permissions yes" in m["content"] for m in requests[0]["messages"] if m["role"] == "system")
    assert any("permissions judge" in m["content"] for m in requests[2]["messages"] if m["role"] == "system")
    assert all(name in [t["name"] for t in r["tools"]] for r in requests)
    verify_sessions(tmp_path, requests)


def test_acp_sessions_only_list_and_stop_their_own_jobs(tmp_path):
    script(tmp_path,
           step(tool("bash", {"command": "echo owner timeout", "timeout": 1}, "owner-timeout"),
                tool("bash", {"command": "echo owner background", "background": True}, "owner-background"),
                stop="tool_use"),
           step(text("Owner jobs started.")),
           step(tool("bash", {"command": "echo visitor"}, "visitor-list"),
                tool("bash", {"command": "kill -- -41001"}, "foreign-stop"),
                tool("bash", {"command": "echo visitor timeout", "timeout": 1}, "visitor-timeout"),
                tool("bash", {"command": "echo visitor stop", "timeout": 1}, "visitor-stop-start"),
                tool("bash", {"command": "kill -- -41004"}, "own-stop"), stop="tool_use"),
           step(text("Visitor jobs checked.")),
           step(tool("bash", {"command": "echo owner"}, "owner-list"), stop="tool_use"),
           step(text("Owner jobs checked.")))

    async def journey():
        cwd = str(tmp_path)
        async with editor(tmp_path, "--permissions", "ask", outcomes=("reject",), posix_jobs=True) as (agent, ui):
            owner = (await agent.new_session(cwd=cwd, mcp_servers=[])).session_id
            visitor = (await agent.new_session(cwd=cwd, mcp_servers=[])).session_id
            assert await prompt(agent, owner, "Start the owner jobs.") == "end_turn"
            assert await prompt(agent, visitor, "Check the visitor jobs.") == "end_turn"
            assert await prompt(agent, owner, "Check the owner jobs.") == "end_turn"

            owner_log = final_call(ui, "owner-list").content[0].content.text
            visitor_log = final_call(ui, "visitor-list").content[0].content.text
            assert (visitor_log, [p.tool_call_id for p in ui.permissions], final_call(ui, "foreign-stop").status) == (
                "[no output]", ["foreign-stop"], "failed")
            assert final_call(ui, "own-stop").status == "completed"
            assert "pid 41001" in owner_log and "job-41001.log" in owner_log
            assert "pid 41002" in owner_log and "job-41002.log" in owner_log
            assert "41003" not in owner_log and "41004" not in owner_log
        assert set((tmp_path / "exited-jobs.txt").read_text().splitlines()) == {"41001", "41003"}

    asyncio.run(journey())
    requests = read_requests(tmp_path)
    for first_prompt in ("Start the owner jobs.", "Check the visitor jobs."):
        matching = [r for r in requests if r["messages"][0]["content"] == first_prompt]
        assert len(matching) >= 2
        assert_append_only(matching)
    assert len(requests) == 6


def test_acp_goal_reviewer_gets_its_own_permission_tool_call(tmp_path):
    script(tmp_path,
           step(tool("goal_done", {"evidence": "ready for review"}, "goal-claim"), stop="tool_use"),
           step(text("Ready for review.")),
           step(tool("bash", {"command": "echo reviewed > reviewed.txt"}, "reviewer-bash"), stop="tool_use"),
           step(text("VERDICT: DONE")))

    async def journey():
        async with editor(tmp_path, "--permissions", "ask", outcomes=("allow",)) as (agent, ui):
            sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
            assert await prompt(agent, sid, "/goal check the work") == "end_turn"
            assert len(ui.permissions) == 1
            permission, = ui.permissions
            assert permission.tool_call_id not in {"goal-claim", "reviewer-bash"}
            assert "echo reviewed > reviewed.txt" in permission.content[0].content.text
            start = next(u for u in ui.updates if u.session_update == "tool_call" and u.tool_call_id == permission.tool_call_id)
            finish = final_call(ui, permission.tool_call_id)
            assert start.kind == "execute" and start.status == "pending" and finish.status == "completed"
            assert ui.updates.index(final_call(ui, "goal-claim")) < ui.updates.index(start) < ui.updates.index(finish)
            assert (tmp_path / "reviewed.txt").read_text().strip() == "reviewed"
            assert any("Goal [done]" in chunk for chunk in chunks(ui))

    asyncio.run(journey())
    verify_sessions(tmp_path, read_requests(tmp_path))


def test_acp_warning_and_note_fallbacks_are_live_only(tmp_path):
    diagnostic = "provider-only diagnostic fixture"
    script(tmp_path, step(error=diagnostic),
           step({"type": "compaction", "content": "Summary.", "signature": "summary-sig"}, method="create", stop="compaction"))

    async def journey():
        cwd = str(tmp_path)
        async with editor(tmp_path) as (agent, ui):
            sid = (await agent.new_session(cwd=cwd, mcp_servers=[])).session_id
            with pytest.raises(RequestError):
                await prompt(agent, sid, "Get a provider warning.")
            assert await prompt(agent, sid, "/compact") == "end_turn"
            assert await prompt(agent, sid, "/effort") == "end_turn"
            assert any(diagnostic in chunk for chunk in chunks(ui))
            assert "compacted\n" in chunks(ui)
        async with editor(tmp_path) as (agent, ui):
            await agent.load_session(cwd=cwd, session_id=sid, mcp_servers=[])
            assert chunks(ui, "user_message_chunk") == ["Get a provider warning.", "/compact", "/effort"]
            assert any(chunk.startswith("effort ") for chunk in chunks(ui))
            assert all(diagnostic not in chunk and chunk != "compacted\n" for chunk in chunks(ui))
        path, = (tmp_path / "home").glob("sessions/*/*.jsonl")
        records = Session(path).events()
        assert diagnostic not in path.read_text(encoding="utf-8")
        assert all(e.get("text") != "compacted\n" for e in records)

    asyncio.run(journey())
    verify_sessions(tmp_path, read_requests(tmp_path))


def sse(*events):
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def console_reply(api):
    if api == "messages":
        return (
            sse({"type": "message_start", "message": {"type": "message", "id": "m", "role": "assistant", "model": "fixture",
                 "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Console reply."}}),
            sse({"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                 "usage": {"output_tokens": 2}}, {"type": "message_stop"}))
    return (
        sse({"type": "response.output_text.delta", "delta": "Console reply."}),
        sse({"type": "response.completed", "response": {"id": "r", "model": "fixture", "status": "completed",
             "output": [{"type": "message", "id": "m", "role": "assistant",
                         "content": [{"type": "output_text", "text": "Console reply."}]}],
             "usage": {"input_tokens": 1, "output_tokens": 2}}}))


@pytest.mark.parametrize("api", ["messages", "responses"])
def test_installed_acp_launcher_streams_and_cancels_real_blocked_http_reads(tmp_path, api):
    """Run the installed entry point and real HTTP clients. The model endpoint is loopback-only."""
    async def journey():
        requests, arrivals, issued = [], [], {}
        blocked = asyncio.Queue()
        release_first_reply = asyncio.Event()
        disconnected = [asyncio.Event(), asyncio.Event()]
        first, final = console_reply(api)
        route = "/v1/messages" if api == "messages" else "/responses"

        async def provider(reader, writer):
            try:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("ascii").splitlines()
                assert head[0].startswith(f"POST {route} ")
                headers = dict(line.lower().split(":", 1) for line in head[1:] if ":" in line)
                requests.append(json.loads(await reader.readexactly(int(headers["content-length"]))))
                index = len(requests) - 1
                arrivals.append(time.perf_counter())
                if index != 3:
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n"
                                 + f"Content-Length: {len(first) + len(final)}\r\n\r\n".encode())
                    await writer.drain()
                if index in (2, 3):  # After headers with no SSE data, then before the first HTTP byte.
                    blocked.put_nowait(index)
                    with suppress(ConnectionResetError):  # Terminating the provider can close with a reset on Windows.
                        assert await reader.read() == b""
                    disconnected[index - 2].set()
                    return
                writer.write(first)
                await writer.drain()
                if index == 0:
                    await release_first_reply.wait()
                writer.write(final)
                await writer.drain()
            finally:
                writer.close()
                with suppress(ConnectionResetError):
                    await writer.wait_closed()

        server = await asyncio.start_server(provider, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        async with server, editor(tmp_path, "--model", "fixture", "--api", api, "--base-url", url,
                                  "--permissions", "ask", installed=True) as (agent, ui):
            sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
            issued[0] = time.perf_counter()
            active = asyncio.create_task(prompt(agent, sid, "First prompt."))
            try:
                await ui.until(lambda u: u.session_update == "agent_message_chunk" and u.content.text == "Console reply.")
                assert not active.done()
            finally:
                release_first_reply.set()
            assert await active == "end_turn"
            issued[1] = time.perf_counter()
            assert await prompt(agent, sid, "Warm prompt.") == "end_turn"
            for index in (2, 3):
                active = asyncio.create_task(prompt(agent, sid, f"Block {index}."))
                assert await asyncio.wait_for(blocked.get(), DEADLINE) == index
                await agent.cancel(session_id=sid)
                assert await asyncio.wait_for(active, 4) == "cancelled"
                await asyncio.wait_for(disconnected[index - 2].wait(), 1)
            assert await prompt(agent, sid, "Continue after cancellation.") == "end_turn"
            assert chunks(ui).count("Console reply.") == 3
        assert len(requests) == 5
        print(f"{api} console prompt to local HTTP arrival: first {arrivals[0] - issued[0]:.3f}s, "
              f"warm {arrivals[1] - issued[1]:.3f}s")
        trace = requests if api == "messages" else [
            {"system": r["instructions"], "tools": r["tools"], "messages": r["input"]} for r in requests]
        assert_append_only(trace)
        path, = (tmp_path / "home").glob("sessions/*/*.jsonl")
        events = Session(path).events()
        assert sum(e["kind"] == "meta" for e in events) == 1
        assert sum(e.get("message", {}).get("content") == [{"type": "text", "text": "(interrupted by the user)"}]
                   for e in events) == 2

    asyncio.run(journey())
