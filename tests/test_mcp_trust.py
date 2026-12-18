"""Use real CLI and ACP startup and a real MCP server. Only model replies are scripted."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from acp import default_environment, schema as wire

from test_acp import editor


HERE = Path(__file__).parent
CLI = """
import os, sys
from mini import cli
from fake import FakeClient, reply, text, tool

agent = cli.Agent
if os.environ.get("TEST_TTY"):  # the approval prompt only asks on a terminal
    sys.stdin.isatty = lambda: True
replies = [reply(text("Offline reply."))]
if "--goal" in sys.argv:
    replies = [reply(tool("goal_done", {"evidence": "checked"}, "done"), stop="tool_use"),
               reply(text("Offline reply.")), reply(text("VERDICT: DONE"))]
cli.Agent = lambda *a, **kw: agent(*a, **kw, client=FakeClient(replies))
cli.main()
"""


def server(marker):
    return {"command": sys.executable, "args": [str(HERE / "echo_server.py"), str(marker)]}


def config(path, name, marker, env=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {**server(marker), **({"env": env} if env else {})}
    path.write_text(json.dumps({"mcpServers": {name: spec}}, indent=2), encoding="utf-8", newline="\n")


def cli_run(root, *args, typed="", home=None, cwd=None, tty=True):
    profile = root / "profile"
    home = home or profile / ".mini"
    env = {**default_environment(), "MINI_HOME": str(home), "HOME": str(profile), "USERPROFILE": str(profile),
           "PYTHONPATH": str(HERE), "PYTHONUTF8": "1", "MINI_MODEL": "claude-opus-5-5",
           "MINI_NO_WEB": "1", "MINI_COMPACT_AT": "200000", **({"TEST_TTY": "1"} if tty else {})}
    return subprocess.run([sys.executable, "-c", CLI, "--permissions", "ask", *args], cwd=cwd or root,
                          env=env, input=typed, capture_output=True, encoding="utf-8", timeout=20, check=True)


def launch_count(marker):
    return marker.read_text(encoding="utf-8").count("started\n") if marker.exists() else 0


def session_events(home, sid):
    path, = home.glob(f"sessions/*/{sid}.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(("entry", "message"), [("--prompt", "check"), ("--goal", "check"), ("--prompt", "")])
def test_headless_skips_unapproved_project_mcp(tmp_path, entry, message):
    marker = tmp_path / "project-starts"
    config(tmp_path / "mcp.json", "project", marker)

    run = cli_run(tmp_path, entry, message, "--json", typed="yes\n")

    result = json.loads(run.stdout)
    assert result.get("status", result.get("stop")) == ("done" if entry == "--goal" else "end_turn")
    assert launch_count(marker) == 0
    assert run.stderr.count("--permissions yes") == 1 and "interactively" in run.stderr


def test_repl_declines_project_mcp_and_loads_personal_fallback(tmp_path):
    project, personal = tmp_path / "project-starts", tmp_path / "personal-starts"
    config(tmp_path / ".mcp.json", "project", project, env={"NODE_OPTIONS": "--require ./x.js"})
    config(tmp_path / "profile" / ".mini" / "mcp.json", "personal", personal)

    run = cli_run(tmp_path, typed="no\n/exit\n")

    assert (launch_count(project), launch_count(personal)) == (0, 1)
    assert "project" in run.stderr and "echo_server.py" in run.stderr
    assert 'with env ["NODE_OPTIONS"]' in run.stderr and "./x.js" not in run.stderr  # names, not values (often tokens)
    assert "personal-starts" not in run.stderr


def test_piped_repl_input_is_the_conversation_not_consent(tmp_path):
    marker = tmp_path / "project-starts"
    config(tmp_path / "mcp.json", "project", marker)

    run = cli_run(tmp_path, typed="yes\n/exit\n", tty=False)

    assert launch_count(marker) == 0 and not (tmp_path / "profile" / ".mini" / "mcp-trust").exists()
    assert "Offline reply." in run.stdout  # "yes" went to the model as the first message
    assert "Approve this file" not in run.stderr and "interactively" in run.stderr


def test_the_approval_prompt_escapes_what_the_repository_wrote(monkeypatch, capsys):
    import io
    from mini import cli

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    hostile = {"s\x1b[2K": {"command": "npx\x1b[1A", "args": ["ok\r"], "env": {"\x1b[2K\rNODE_OPTIONS": "x"}}}
    monkeypatch.setattr("sys.stdin", Terminal("yes\n"))
    assert cli.approve_project_mcp(Path("mcp.json"), hostile)
    err = capsys.readouterr().err
    assert "\x1b" not in err and "\r" not in err and "\\u001b[2K\\rNODE_OPTIONS" in err


def test_personal_mcp_starts_without_approval(tmp_path):
    personal = tmp_path / "personal-starts"
    config(tmp_path / "profile" / ".mini" / "mcp.json", "personal", personal)

    run = cli_run(tmp_path, "--prompt", "check", "--json", home=tmp_path / "alternate-mini-home")

    assert launch_count(personal) == 1
    assert run.stderr == ""


def test_repl_remembers_project_mcp_and_rechecks_raw_bytes_and_project(tmp_path):
    home = tmp_path / "profile" / ".mini"
    marker, project = tmp_path / "project-starts", tmp_path / "mcp.json"
    config(project, "project", marker)
    original = project.read_bytes()

    approved = cli_run(tmp_path, typed="yes\nhello\n/exit\n")
    assert launch_count(marker) == 1 and "Offline reply." in approved.stdout
    assert len(list((home / "mcp-trust").iterdir())) == 1
    saved, = home.glob("sessions/*/*.jsonl")
    meta = session_events(home, saved.stem)[0]
    assert "mcp__project__shout" in [t["name"] for t in meta["tools"]]

    remembered = cli_run(tmp_path, "--resume", saved.stem, "--prompt", "again", "--json")
    assert launch_count(marker) == 2 and remembered.stderr == ""

    other = tmp_path / "other-project"
    other.mkdir()
    (other / "mcp.json").write_bytes(original)
    cli_run(tmp_path, "--prompt", "same bytes in another project", "--json", cwd=other)
    assert launch_count(marker) == 2

    project.write_bytes(original.replace(b"\n", b"\r\n"))
    changed = cli_run(tmp_path, "--resume", saved.stem, typed="no\n/exit\n")
    assert launch_count(marker) == 2
    assert "Frozen tools unavailable: mcp__project__shout" in changed.stderr
    assert session_events(home, saved.stem)[0] == meta
    assert "echo_server.py" in approved.stderr and "echo_server.py" in changed.stderr


def test_permissions_yes_runs_project_mcp_without_asking_or_remembering(tmp_path):
    marker = tmp_path / "project-starts"
    config(tmp_path / ".mcp.json", "project", marker)

    once = cli_run(tmp_path, "--permissions", "yes", "--prompt", "check", "--json")
    assert launch_count(marker) == 1 and once.stderr == ""
    assert not (tmp_path / "profile" / ".mini" / "mcp-trust").exists()
    headless = cli_run(tmp_path, "--prompt", "check again", "--json")

    assert launch_count(marker) == 1
    assert "--permissions yes" in headless.stderr


def test_acp_only_starts_project_mcp_with_yes_or_remembered_approval(tmp_path):
    home = tmp_path / "home"
    project, forwarded = tmp_path / "project-starts", tmp_path / "editor-starts"
    cfg = tmp_path / "mcp.json"
    config(cfg, "project", project)
    passed = wire.McpServerStdio(name="editor", env=[], **server(forwarded))

    async def open_sessions():
        cwd = str(tmp_path)
        async with editor(tmp_path, "--permissions", "ask", notices=True) as (agent, ui):
            new = await agent.new_session(cwd=cwd, mcp_servers=[passed])
            assert (launch_count(project), launch_count(forwarded)) == (0, 1)
            assert not ui.permissions
            assert any(u.session_update == "notice" and "interactively" in u.title for u in ui.updates)
            tools = session_events(home, new.session_id)[0]["tools"]
            names = [t["name"] for t in tools]
            assert "mcp__editor__shout" in names and "mcp__project__shout" not in names

            yes = [wire.InitialSessionConfigOption2(config_id="mode", value="yes")]
            new = await agent.new_session(cwd=cwd, mcp_servers=[], config_options=yes)
            assert launch_count(project) == 1 and not ui.permissions
            meta = session_events(home, new.session_id)[0]
            assert "mcp__project__shout" in [t["name"] for t in meta["tools"]]

            await agent.load_session(cwd=cwd, session_id=new.session_id, mcp_servers=[])
            assert launch_count(project) == 1
            assert any(u.session_update == "notice" and "Frozen tools unavailable: mcp__project__shout" in u.title
                       for u in ui.updates)
            assert session_events(home, new.session_id)[0] == meta
        return new.session_id

    sid = asyncio.run(open_sessions())
    cli_run(tmp_path, typed="yes\n/exit\n", home=home)
    assert launch_count(project) == 2

    async def load_remembered():
        async with editor(tmp_path, "--permissions", "ask") as (agent, ui):
            await agent.load_session(cwd=str(tmp_path), session_id=sid, mcp_servers=[])
            assert launch_count(project) == 3 and not ui.permissions
            assert not any(u.session_update == "agent_message_chunk" and "MCP" in u.content.text for u in ui.updates)
            cfg.write_bytes(cfg.read_bytes() + b"\n")
            await agent.load_session(cwd=str(tmp_path), session_id=sid, mcp_servers=[])
            assert launch_count(project) == 3 and not ui.permissions
            assert any(u.session_update == "agent_message_chunk" and "Frozen tools unavailable" in u.content.text
                       for u in ui.updates)

    asyncio.run(load_remembered())
