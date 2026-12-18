"""Extensions: skills (a list in the system prompt) and MCP (stdio servers).

Skills need no tool: the model sees each skill's name and description, and
reads the SKILL.md with `read` when a task calls for it.

MCP servers are async; the harness is not. A background event loop owns the
connections, and calls cross over with run_coroutine_threadsafe.
"""
import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path

from . import session


def frontmatter(text: str) -> dict:
    """The YAML header of a SKILL.md (Agent Skills format): `key: value` lines, plus folded multi-line values."""
    m, fields, key = re.match(r"---\r?\n(.*?)\r?\n---", text, re.S), {}, None
    for line in m.group(1).splitlines() if m else []:
        if kv := re.match(r"^([\w-]+):\s*(.*)$", line):
            key, fields[kv[1]] = kv[1], kv[2].strip()
        elif key and line[:1] in (" ", "\t"):  # continuation of a `>` or `|` block, or a wrapped value
            fields[key] = (fields[key] if fields[key] not in (">", "|", ">-", "|-") else "") + " " + line.strip()
    return {k: v.strip().strip("\"'") for k, v in fields.items()}


def find_skills(cwd: str) -> list[dict]:
    """Agent Skills (SKILL.md + YAML header), in mini's folders and in the ones Claude Code and Codex use."""
    roots = [Path(cwd) / d / "skills" for d in ("", ".claude", ".agents")] + [Path.home() / ".mini" / "skills"]
    skills = []
    for root in roots:
        for f in sorted(root.glob("*/SKILL.md")):
            fields = frontmatter(f.read_text(encoding="utf-8", errors="replace")[:4000])
            skills.append({"name": fields.get("name", f.parent.name), "description": fields.get("description", ""),
                           "path": str(f)})
    return skills


def safe_name(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", s)


class MCPHub:
    """Starts approved stdio servers and exposes their tools as mcp__server__tool."""

    wait = None  # The editor can interrupt a wait from its cancel notification.

    def __init__(self, cwd: str, editor_servers=None, *, trust_project=False, approve_project=None):
        self.tools, self.schemas, self.errors = {}, [], []  # tools: api name -> (session, real name)
        root, personal = Path(cwd).resolve(), (Path.home() / ".mini").resolve() / "mcp.json"
        project = next((p for p in (root / "mcp.json", root / ".mcp.json") if p.exists()), personal)
        raw, servers = self.read_config(project)
        if project != personal and not trust_project:
            commands = {name: spec for name, spec in servers.items() if isinstance(spec, dict) and "command" in spec}
            if commands and not self.project_approved(project, raw, commands, approve_project):
                self.errors.append(f"{project}: project servers skipped. Run mini there once interactively to approve "
                                   "this file, or start with --permissions yes.")
                _, servers = self.read_config(personal)
        servers = {**servers, **(editor_servers or {})}  # The editor owns its forwarded server definitions.
        if not servers:
            return
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.stop, self.tasks = asyncio.Event(), []
        for name, spec in servers.items():
            if not isinstance(spec, dict) or "command" not in spec:  # remote servers: stdio bridge, e.g. mcp-remote
                self.errors.append(f"{name}: only stdio servers (\"command\") are supported; for a URL use "
                                   f"\"command\": \"npx\", \"args\": [\"-y\", \"mcp-remote\", \"<url>\"]")
                continue
            ready = concurrent.futures.Future()
            task = asyncio.run_coroutine_threadsafe(self._serve(name, spec, ready, cwd if editor_servers is not None else None),
                                                   self.loop)
            self.tasks.append(task)
            try:
                ready.result(30)
            except Exception as e:  # one broken server must not stop the harness
                ready.cancel()
                task.cancel()
                self.errors.append(f"{name}: {e!r}"[:200])

    def read_config(self, path):
        try:
            raw = path.read_bytes()
            servers = json.loads(raw).get("mcpServers", {})
            if not isinstance(servers, dict):
                raise ValueError('"mcpServers" must be an object')
            return raw, servers
        except FileNotFoundError:
            return b"", {}
        except (OSError, ValueError, AttributeError) as e:
            self.errors.append(f"{path}: not a valid MCP config ({e})")
            return b"", {}

    def project_approved(self, path, raw, commands, approve):
        # Review and launch the same snapshot. A concurrent edit can only affect the next open.
        key = hashlib.sha256(os.fsencode(os.path.normcase(path))).hexdigest()
        grant = session.HOME / "mcp-trust" / key
        digest = hashlib.sha256(raw).hexdigest().encode("ascii")
        with contextlib.suppress(OSError):
            if grant.read_bytes() == digest:
                return True
        if not approve or not approve(path, commands):
            return False
        try:
            grant.parent.mkdir(parents=True, exist_ok=True)
            grant.write_bytes(digest)
        except OSError as e:
            self.errors.append(f"Could not remember approval for {path} ({e})")
        return True

    def restrict(self, tools):
        # Resume keeps the prompt and tool list in meta, even when a server can no longer supply them.
        frozen = {t["name"]: t for t in tools if t["name"].startswith("mcp__")}
        self.tools = {t["name"]: self.tools[t["name"]] for t in self.schemas if frozen.get(t["name"]) == t}
        if missing := frozen.keys() - self.tools.keys():
            self.errors.append("Frozen tools unavailable: " + ", ".join(sorted(missing)))

    async def _serve(self, name, spec, ready, cwd):
        """Holds one server's connection open in a single task until close()."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        try:
            params = StdioServerParameters(command=spec["command"], args=spec.get("args", []), env=spec.get("env"), cwd=cwd)
            with open(Path(tempfile.gettempdir()) / "mini-mcp.log", "a") as log:
                async with stdio_client(params, errlog=log) as (read, write), ClientSession(read, write) as session:
                    await session.initialize()
                    listed = (await session.list_tools()).tools
                    if ready.done():  # startup already timed out; don't register late tools
                        return
                    for t in listed:
                        api = f"mcp__{safe_name(name)}__{safe_name(t.name)}"[:64]  # OpenAI's limit (Anthropic's: 128)
                        if api in self.tools:  # duplicate names would make every request fail
                            self.errors.append(f"{name}: skipped {t.name} (name clash with {api})")
                            continue
                        self.tools[api] = (session, t.name)
                        self.schemas.append({"name": api, "description": (t.description or "")[:1024],
                                             "input_schema": t.input_schema or {"type": "object"}})
                    ready.set_result(True)
                    await self.stop.wait()
        except BaseException as e:
            if not ready.done():
                ready.set_exception(e if isinstance(e, Exception) else RuntimeError(repr(e)))

    def call(self, api_name: str, args: dict) -> tuple[str, bool]:
        session, real = self.tools[api_name]
        fut = asyncio.run_coroutine_threadsafe(session.call_tool(real, args), self.loop)
        try:
            r = self.wait(fut, 300) if self.wait else fut.result(300)
        except BaseException:  # timeout or Ctrl-C: don't leave the call running
            fut.cancel()
            raise
        parts = [getattr(c, "text", None) or f"[{c.type} content]" for c in getattr(r, "content", [])]
        return "\n".join(parts) or "[no output]", bool(getattr(r, "is_error", False))

    def close(self):
        if hasattr(self, "loop") and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.stop.set)
            for t in self.tasks:
                with contextlib.suppress(Exception):
                    t.result(5)
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()
