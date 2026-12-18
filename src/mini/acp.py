"""ACP v1 maps an editor's requests onto the same synchronous loop as the CLI."""
import asyncio
import contextlib
import multiprocessing
import os
import secrets
import subprocess
import threading
import time
from concurrent.futures import CancelledError, TimeoutError
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from acp import PROTOCOL_VERSION, RequestError, run_agent
from acp import schema as wire

from .cli import autocompact, configure_model, session_command, set_permissions, tokens
from .ext import MCPHub, find_skills
from .loop import MAIN_MODEL, Agent, model_config, need_key
from .session import Session
from .tools import Approver, truncate


class Cancellation(threading.Event):
    """Translate a protocol notification into the same interrupt used by the terminal loop."""

    def check(self):
        if self.is_set():
            raise KeyboardInterrupt

    def check_each(self, items):
        for item in items:
            self.check()
            yield item

    def waiting(self, wait, timeout, expired, finished=None):
        end = time.monotonic() + timeout
        while True:
            self.check()
            try:
                return wait(max(0, min(0.05, end - time.monotonic())))
            except expired:
                if finished and finished():
                    return wait(0)
                if time.monotonic() >= end:
                    self.check()
                    raise

    def wait_process(self, proc, timeout):
        return self.waiting(proc.wait, timeout, subprocess.TimeoutExpired)

    def wait_future(self, future, timeout=float("inf")):
        return self.waiting(future.result, timeout, TimeoutError, future.done)


def provider_worker(pipe, factory, judge, cfg):
    """Only provider I/O lives here. Killing it cannot interrupt a transcript append or a tool."""
    client = factory(cfg)
    ui = SimpleNamespace(**{name: lambda *args, name=name: pipe.send((name, args))
                            for name in ("text", "thinking", "warn", "end_message")})
    with pipe:
        while True:
            try:
                method, args = pipe.recv()
            except EOFError:
                return
            try:
                if method == "stream_reply":
                    reply = Agent.stream_reply(client, ui, args)
                elif method == "judge_request":
                    reply = judge(**args)
                else:
                    reply = getattr(client.beta.messages, method)(**args)
                pipe.send(("reply", reply))
            except Exception as e:
                pipe.send(("error", f"{type(e).__name__}: {e}"))


class Provider:
    unpriced = False

    def __init__(self, cfg, cancel, factory, judge):
        self.args = factory, judge, cfg
        self.cancel = cancel
        self.beta = SimpleNamespace(messages=self)
        self.process = self.pipe = None

    def close(self):
        if self.process is not None:
            self.pipe.close()
            self.process.terminate()
            self.process.join()
            self.process.close()
            self.process = self.pipe = None

    def call(self, method, ui=None, **args):
        try:
            self.cancel.check()
            if self.process is None:
                ctx = multiprocessing.get_context("spawn")
                parent, child = ctx.Pipe()
                with child:
                    proc = ctx.Process(target=provider_worker, args=(child, *self.args), daemon=True)
                    try:
                        proc.start()
                    except BaseException:
                        parent.close()
                        raise
                self.process, self.pipe = proc, parent
            self.pipe.send((method, args))
            while not self.cancel.is_set():
                if not self.pipe.poll(0.05):
                    continue
                event, value = self.pipe.recv()
                if event == "reply":
                    return value
                if event == "error":
                    raise RuntimeError(value)
                getattr(ui, event)(*value)
            raise KeyboardInterrupt
        except (KeyboardInterrupt, OSError, EOFError):
            self.close()
            raise

    def create(self, **args):
        return self.call("create", **args)

    def count_tokens(self, **args):
        return self.call("count_tokens", **args)


class EditorAgent(Agent):
    def call(self, paused=()):
        return self.client.call("stream_reply", self.ui, **self.request_args(paused))

    def judge_request(self, state):
        return self.client.call("judge_request", state=state)

    def track(self, response):
        super().track(response)
        self.client.unpriced |= self.unpriced  # Child replies also count toward the editor's session total.


def text_content(text):
    return wire.ContentToolCallContent(content=wire.TextContentBlock(text=text))


def result_content(result):
    if isinstance(result, str):
        return [text_content(result)] if result else []
    return [text_content(b["text"]) if b["type"] == "text" else wire.ContentToolCallContent(
        content=wire.ImageContentBlock(data=b["source"]["data"], mime_type=b["source"]["media_type"]))
        for b in result if b["type"] in ("text", "image")]


TOOL_KINDS = {"read": "read", "write": "edit", "edit": "edit", "bash": "execute",
              "find": "search", "task": "think", "web_search": "search"}


def tool_start(use, cwd):
    name, args = use["name"], use.get("input") or {}
    kind = TOOL_KINDS.get(name, "other")
    detail = args.get("command") or args.get("path") or args.get("name")
    path = args.get("path")
    locations = None
    if isinstance(path, str):
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            locations = [wire.ToolCallLocation(path=str(Path(cwd, path).expanduser().resolve()))]
    return wire.ToolCallStart(tool_call_id=use["id"], title=f"{name} {detail}" if detail else name,
                              kind=kind, status="pending", raw_input=args, locations=locations)


class Quiet:
    def text(self, s): pass
    def thinking(self, s): pass
    def end_message(self): pass
    def note(self, s): pass
    def warn(self, s): pass
    def tool_call(self, use): pass
    def tool_result(self, out, err): pass
    def child(self): return self


class EditorUI(Quiet):
    def __init__(self, client, session, cwd, cancel, notices):
        self.client, self.session, self.cancel, self.notices = client, session, cancel, notices
        self.cwd = cwd
        self.loop = asyncio.get_running_loop()
        self.tool = self.diff = None

    async def update(self, update):
        await self.client.session_update(session_id=self.session.id, update=update)

    def send(self, update):
        # A disconnected editor cannot prevent us from recording the final tool results.
        with contextlib.suppress(ConnectionError, CancelledError):
            asyncio.run_coroutine_threadsafe(self.update(update), self.loop).result()

    def text(self, s):
        if s:
            self.send(wire.AgentMessageChunk(content=wire.TextContentBlock(text=s)))

    def thinking(self, s):
        if s:
            self.send(wire.AgentThoughtChunk(content=wire.TextContentBlock(text=s)))

    def say(self, s):
        s += "\n"
        self.session.append("acp_message", text=s)
        self.text(s)

    def note(self, s):
        if self.notices:
            self.send(wire.SessionUpdateNotice(severity="info", title=s))
        else:
            self.text(s + "\n")  # The fallback is live feedback too.

    def warn(self, s):
        if self.notices:
            self.send(wire.SessionUpdateNotice(severity="warning", title=s))
        else:
            self.text(s + "\n")

    def tool_call(self, use):
        # Permissions and results must refer to the ID announced before the tool runs.
        self.tool, self.diff = tool_start(use, self.cwd), None
        self.send(self.tool)
        if use["name"] in ("task", "ask_user", "goal_done") and not self.cancel.is_set():
            self.progress()

    def progress(self):
        if self.tool:
            self.send(wire.ToolCallProgress(tool_call_id=self.tool.tool_call_id, status="in_progress"))

    def changed(self, path, old, new):
        self.diff = wire.FileEditToolCallContent(path=str(path), old_text=old, new_text=new)

    def tool_result(self, out, err):
        # Replay needs the committed diff together with the tool's final status.
        diff = [self.diff] if self.diff else []
        if self.diff:
            self.session.append("acp_diff", tool=self.tool.tool_call_id, diff=self.diff.model_dump())
        self.send(wire.ToolCallProgress(tool_call_id=self.tool.tool_call_id, status="failed" if err else "completed",
                                        content=[*diff, *result_content(truncate(out) if isinstance(out, str) else out)]))
        self.tool = self.diff = None

    def child(self):
        return Quiet()

    def ask(self, kind, detail, reason):
        tool = self.tool
        standalone = tool is None
        content = [text_content(detail + reason)]
        if standalone:
            # The goal reviewer can ask after the lead's last tool call has already finished.
            tool = wire.ToolCallStart(tool_call_id=f"permission-{secrets.token_hex(8)}", title=f"Approval for {kind}",
                                      kind=TOOL_KINDS.get(kind, "other"), status="pending", content=content)
            self.send(tool)
        options = [wire.PermissionOption(option_id="allow", name="Allow once", kind="allow_once"),
                   wire.PermissionOption(option_id="reject", name="Reject", kind="reject_once")]
        target = wire.ToolCallUpdate(tool_call_id=tool.tool_call_id, status="pending", kind=tool.kind,
                                     title=f"Allow {kind}?", content=content, locations=tool.locations)
        future = asyncio.run_coroutine_threadsafe(self.client.request_permission(
            session_id=self.session.id, tool_call=target, options=options), self.loop)
        allowed, result = False, "Approval declined."
        try:
            outcome = self.cancel.wait_future(future).outcome
            self.cancel.check()
            allowed = isinstance(outcome, wire.AllowedOutcome) and outcome.option_id == "allow"
            return allowed
        except KeyboardInterrupt:
            result = "Approval cancelled."
            future.cancel()
            raise
        except Exception:  # e.g. a malformed or unknown outcome
            return False
        finally:
            if standalone:
                self.send(wire.ToolCallProgress(tool_call_id=tool.tool_call_id, status="completed" if allowed else "failed",
                                                content=[text_content("Allowed once." if allowed else result)]))


class EditorApprover(Approver):
    def __init__(self, ui, mode, allow):
        super().__init__(auto=mode == "yes", use_judge=mode == "judge", allow=allow)
        self.ui = ui
        self.selected = mode

    def attach(self, agent):
        self.agent, self.judge = agent, agent.judge

    def sync_mode(self):
        set_permissions(self.agent, self.selected)

    def ok(self, *args, **kwargs):
        self.sync_mode()
        allowed = super().ok(*args, **kwargs)
        self.ui.cancel.check()
        if allowed:
            self.ui.progress()
        return allowed

    def ask(self, kind, detail):
        return self.ui.ask(kind, detail, self.reason)


MODES = {"ask": "Ask", "judge": "Judge", "yes": "Yes"}
SESSION_COMMANDS = {
    "/goal": "Start, resume, clear or show a goal",
    "/compact": "Summarize the conversation now",
    "/autocompact": "Show or set when to summarize on this model: 250k, 1M or default",
    "/effort": "Show or change reasoning effort",
    "/context": "Show context and token usage",
    "/dream": "Review and tidy project memory",
}


SIZES = (100_000, 150_000, 200_000, 250_000, 400_000, 800_000)  # the Auto-compact menu, up to what the model holds


def settings(agent):
    mode, now = agent.approver.selected, agent.compact_at()
    sizes = sorted({n for n in SIZES if n <= agent.window - agent.cfg.get("max_output", 64_000)} | {now})
    return {
        "modes": wire.SessionModeState(current_mode_id=mode, available_modes=[
            wire.SessionMode(id=key, name=name) for key, name in MODES.items()]),
        "config_options": [wire.SessionConfigOptionSelect(id="mode", type="select", name="Permissions", category="mode",
            current_value=mode, options=[wire.SessionConfigSelectOption(value=key, name=name) for key, name in MODES.items()]),
            wire.SessionConfigOptionSelect(id="autocompact", type="select", name="Auto-compact", current_value=str(now),
            options=[wire.SessionConfigSelectOption(value=str(n), name=f"{n:,} tokens") for n in sizes])],
    }


def workspace(cwd):
    if not Path(cwd).is_absolute() or not Path(cwd).is_dir():
        raise RequestError.invalid_params({"cwd": "Expected an absolute working directory."})
    return str(Path(cwd).resolve())


class Editor:
    def __init__(self, args, factory=None, judge=Agent.judge_request):
        self.args, self.factory, self.judge = args, factory, judge
        self.sessions, self.busy = {}, {}
        self.notices = False

    def on_connect(self, conn):
        self.client = conn

    async def initialize(self, protocol_version, client_capabilities=None, **kwargs):
        session = client_capabilities and client_capabilities.session
        self.notices = session is not None and session.notices is not None
        return wire.InitializeResponse(protocol_version=PROTOCOL_VERSION,
                                       agent_info=wire.Implementation(name="mini", version=version("mini")),
                                       agent_capabilities=wire.AgentCapabilities(load_session=True))

    def build(self, cwd, session, servers, mode):
        meta = next((e for e in session.events() if e["kind"] == "meta"), {})
        default = self.args.model or MAIN_MODEL  # --model, else MINI_MODEL or models.json's "main"
        model = meta.get("model") or default
        configure_model(self.args, model)
        cfg = model_config(model)
        plan = lambda m: model_config(m).get("auth") == "chatgpt"
        if meta and plan(model) != plan(default):  # the editor shows no model: never bill the other
            on = lambda m: f"{m}, on your ChatGPT plan" if plan(m) else f"{m}, not on your ChatGPT plan"
            raise RuntimeError(f"This thread runs on {on(model)}, and mini is now set to {on(default)}. Start a new "
                               f"thread, or set mini back to {model} to continue this one.")
        need_key(model, self.factory)
        forwarded = {server.name: {"command": server.command, "args": server.args,
                     "env": {v.name: v.value for v in server.env}}
                     for server in servers or [] if isinstance(server, wire.McpServerStdio)}
        hub = MCPHub(cwd, editor_servers=forwarded, trust_project=mode == "yes")
        if meta:
            hub.restrict(meta["tools"])
        return model, cfg, hub

    async def open(self, cwd, session, servers, config_options):
        mode = self.args.permissions or ("judge" if os.environ.get("OPENROUTER_API_KEY") else "ask")
        for option in config_options or []:
            if option.config_id == "mode" and isinstance(option.value, str) and option.value in MODES:
                mode = option.value
        hub = None
        building = asyncio.create_task(asyncio.to_thread(self.build, cwd, session, servers, mode))
        try:
            try:
                model, cfg, hub = await asyncio.shield(building)
            except asyncio.CancelledError:
                _, _, hub = await building
                raise
            cancel = Cancellation()
            hub.wait = cancel.wait_future
            ui = EditorUI(self.client, session, cwd, cancel, self.notices)
            provider = Provider(cfg, cancel, self.factory or Agent.model_client, self.judge)
            agent = EditorAgent(cwd, session, ui, EditorApprover(ui, mode, self.args.allow), hub=hub,
                                skills=find_skills(cwd), model=model, effort=self.args.effort or "high",
                                client=provider, cancel=cancel)
            agent.local.job_owner = session.id
            agent.goal_defaults = {k: getattr(self.args, k) for k in ("verify", "max_turns", "budget")}
            agent.approver.attach(agent)
        except RuntimeError as e:
            if hub:
                await asyncio.to_thread(hub.close)
            raise RequestError.internal_error({"message": str(e)}) from e
        except BaseException:
            if hub:
                await asyncio.to_thread(hub.close)
            raise
        self.sessions[session.id] = agent
        return agent

    async def announce(self, agent):
        await agent.ui.update(wire.AvailableCommandsUpdate(available_commands=[
            wire.AvailableCommand(name=name[1:], description=desc) for name, desc in SESSION_COMMANDS.items()]))
        for error in agent.hub.errors:
            if self.notices:
                await agent.ui.update(wire.SessionUpdateNotice(severity="warning", title=f"MCP {error}"))
            else:
                await agent.ui.update(wire.AgentMessageChunk(content=wire.TextContentBlock(text=f"MCP {error}\n")))

    async def new_session(self, cwd, mcp_servers=None, config_options=None, **kwargs):
        cwd = workspace(cwd)
        agent = await self.open(cwd, Session.create(cwd), mcp_servers, config_options)
        await self.announce(agent)
        return wire.NewSessionResponse(session_id=agent.session.id, **settings(agent))

    async def load_session(self, cwd, session_id, mcp_servers=None, config_options=None, **kwargs):
        cwd = workspace(cwd)
        session = Session.find(cwd, session_id)
        if not session or session.id != session_id:
            raise RequestError.resource_not_found(session_id)
        if session_id in self.busy:
            raise RequestError.invalid_params({"sessionId": "Session is busy."})
        self.busy[session_id] = None
        try:
            if old := self.sessions.pop(session_id, None):
                await asyncio.to_thread(self.close_agent, old)
            agent = await self.open(cwd, session, mcp_servers, config_options)
            await replay(agent)
            await self.announce(agent)
            return wire.LoadSessionResponse(**settings(agent))
        finally:
            self.busy.pop(session_id)

    def get(self, session_id):
        if session_id not in self.sessions:
            raise RequestError.resource_not_found(session_id)
        return self.sessions[session_id]

    async def set_session_mode(self, session_id, mode_id, **kwargs):
        agent = self.get(session_id)
        self.select_mode(agent, mode_id)
        await agent.ui.update(wire.ConfigOptionUpdate(config_options=settings(agent)["config_options"]))
        return wire.SetSessionModeResponse()

    async def set_config_option(self, config_id, session_id, value, **kwargs):
        agent = self.get(session_id)
        if config_id == "autocompact":  # saved for the model, as /autocompact does
            try:
                autocompact(agent.model, tokens(str(value)), save=True)
            except ValueError:
                raise RequestError.invalid_params({"autocompact": value}) from None
        elif config_id == "mode":
            self.select_mode(agent, value)
            await agent.ui.update(wire.CurrentModeUpdate(current_mode_id=value))
        else:
            raise RequestError.invalid_params({"configId": config_id})
        return wire.SetSessionConfigOptionResponse(config_options=settings(agent)["config_options"])

    def select_mode(self, agent, value):
        if not isinstance(value, str) or value not in MODES:
            raise RequestError.invalid_params({"mode": value})
        agent.approver.selected = value

    async def prompt(self, session_id, prompt, **kwargs):
        agent = self.get(session_id)
        if session_id in self.busy:
            raise RequestError.invalid_params({"sessionId": "Session is busy."})
        parts = []
        for block in prompt:
            if block.type == "text":
                parts.append(block.text)
            elif block.type == "resource_link":
                parts.append(f"{block.name}: {block.uri}")
            else:
                raise RequestError.invalid_params({"prompt": "Only text and resource links are supported."})
        agent.cancel.clear()
        task = asyncio.create_task(asyncio.to_thread(run_prompt, agent, "\n".join(parts)))
        self.busy[session_id] = task
        try:
            try:
                stop = await asyncio.shield(task)
            except asyncio.CancelledError:
                agent.cancel.set()
                await task
                raise
            await usage(agent)
            if agent.cancel.is_set() or stop == "interrupted":
                stop = "cancelled"
            elif stop == "error":
                raise RequestError.internal_error({"message": "Model request failed. See session updates."})
            elif stop == "pause_turn":
                stop = "max_turn_requests"
            elif stop not in ("max_tokens", "max_turn_requests", "refusal"):
                stop = "end_turn"
            return wire.PromptResponse(stop_reason=stop)
        finally:
            self.busy.pop(session_id)

    async def cancel(self, session_id, **kwargs):
        if self.busy.get(session_id) is not None:
            self.get(session_id).cancel.set()

    @staticmethod
    def close_agent(agent):
        agent.client.close()
        agent.hub.close()

    async def close(self):
        for agent in self.sessions.values():
            agent.cancel.set()
        await asyncio.gather(*(asyncio.to_thread(self.close_agent, agent) for agent in self.sessions.values()))


def run_prompt(agent, text):
    agent.approver.sync_mode()
    cmd, _, rest = text.strip().partition(" ")
    try:
        if cmd in SESSION_COMMANDS:
            agent.session.append("acp_prompt", text=text)
            result = session_command(agent, cmd, rest.strip(), agent.ui.say, harness=True)
            if cmd == "/autocompact":  # the editor's Auto-compact menu shows the new value
                agent.ui.send(wire.ConfigOptionUpdate(config_options=settings(agent)["config_options"]))
            if isinstance(result, dict):
                if result["status"] == "paused":
                    note = result["note"]
                    return "max_turn_requests" if note.startswith("turn limit") else note
                return None
            return result
        agent.maybe_compact()
        return agent.turn(text)
    except KeyboardInterrupt:
        return "interrupted"


async def usage(agent):
    cfg = agent.cfg.get("prices")
    cost = wire.Cost(amount=agent.cost, currency="USD") if not agent.client.unpriced and cfg else None
    await agent.ui.update(wire.UsageUpdate(used=agent.last_context, size=agent.window, cost=cost))


async def replay(agent):
    events = agent.session.events()
    diffs = {e["tool"]: wire.FileEditToolCallContent(**e["diff"]) for e in events if e["kind"] == "acp_diff"}
    calls = set()
    for event in events:
        kind = event["kind"]
        if kind in ("acp_prompt", "acp_message"):
            chunk = wire.UserMessageChunk if kind == "acp_prompt" else wire.AgentMessageChunk
            await agent.ui.update(chunk(content=wire.TextContentBlock(text=event["text"])))
        messages = event["messages"] if kind == "msgs" else [event["message"]] if kind == "msg" else []
        for message in messages:
            if message["role"] == "system":
                continue
            body = message["content"]
            if isinstance(body, str):
                body = [{"type": "text", "text": body}]
            for block in body:
                t = block["type"]
                if t == "tool_use":
                    call = tool_start(block, agent.cwd)
                    calls.add(call.tool_call_id)
                    await agent.ui.update(call)
                elif t == "tool_result" and (tid := block["tool_use_id"]) in calls:
                    calls.remove(tid)
                    content = result_content(block.get("content", ""))
                    await agent.ui.update(wire.ToolCallProgress(tool_call_id=tid,
                        status="failed" if block.get("is_error") else "completed",
                        content=([diffs[tid]] if tid in diffs else []) + content))
                elif t == "thinking" and block.get("thinking"):
                    await agent.ui.update(wire.AgentThoughtChunk(content=wire.TextContentBlock(text=block["thinking"])))
                elif t == "text" and not event.get("by") and not (
                        message["role"] == "user" and any(b["type"] == "tool_result" for b in body)):
                    chunk = wire.UserMessageChunk if message["role"] == "user" else wire.AgentMessageChunk
                    await agent.ui.update(chunk(content=wire.TextContentBlock(text=block["text"])))
    await usage(agent)


class PipeOutput(asyncio.WriteTransport):
    def __init__(self, output):
        self.output = output

    def write(self, data):
        self.data = data

    def flush(self, data):
        self.output.write(data)
        self.output.flush()

    def close(self):
        self.output.close()

    def is_closing(self):
        return self.output.closed


class PipeWriter(asyncio.StreamWriter):
    """Use the SDK's public stream interface with a private binary output handle on both platforms."""
    def __init__(self, output):
        super().__init__(PipeOutput(output), asyncio.Protocol(), None, asyncio.get_running_loop())

    async def drain(self):
        await asyncio.to_thread(self.transport.flush, self.transport.data)


async def run_stdio(args, input_file, output, factory, judge):
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()

    def feed():
        with input_file, contextlib.suppress(RuntimeError):  # the loop may close before the client closes its pipe
            try:
                for line in input_file:
                    loop.call_soon_threadsafe(reader.feed_data, line)
            finally:
                loop.call_soon_threadsafe(reader.feed_eof)

    threading.Thread(target=feed, daemon=True).start()  # Windows cannot attach an ordinary stdin pipe to asyncio.
    writer = PipeWriter(output)
    agent = Editor(args, factory, judge)
    try:
        await run_agent(agent, input_stream=writer, output_stream=reader)
    finally:
        writer.close()
        await agent.close()


def serve(args, output, argument_error, factory=None, judge=Agent.judge_request):
    if args.prompt is not None or any((args.goal, args.cont, args.resume, args.json, args.models)):
        argument_error("--acp takes prompts and session IDs from the editor")
    # Keep ordinary input() calls and child processes away from the editor's stdin.
    input_file = os.fdopen(os.dup(0), "rb")
    with open(os.devnull, "rb") as empty:
        os.dup2(empty.fileno(), 0)
    asyncio.run(run_stdio(args, input_file, output, factory, judge))
