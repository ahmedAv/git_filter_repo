"""Talking to it: a readline REPL with twelve slash commands, or headless with -p."""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import anthropic

from . import chatgpt
from .ext import MCPHub, find_skills
from .loop import AUTOCOMPACT, MAIN_MODEL, MODELS, Agent, model_config, other
from .session import Session, list_sessions
from .tools import CONTROL, Approver, approval, printable

DIM, YEL, CYA, RED, OFF = "\033[2m", "\033[33m", "\033[36m", "\033[31m", "\033[0m"

HELP = """/new [model]         start a fresh session, on another model if given (see mini --models)
/effort [level]      show or change the effort for the next requests
/permissions [mode]  ask, judge or yes: who approves risky calls
/sessions · /resume [id]  list sessions here · resume the latest, or one by id prefix
/goal <objective>    work until done · /goal resume|clear|status
/dream               review memory/: merge duplicates, drop what's stale
/context            how full the context is, and what fills it
/autocompact [tokens]  when to summarize on this model: 250k, 1M or default (saved)
/compact · /exit     summarize the history now · quit (every message is already saved)"""


DREAM = ("Review the project memory: read memory/INDEX.md and every file it routes to. Merge duplicates, delete what "
         "is superseded or contradicted by the code (keep plans not built yet), tighten the wording, and keep INDEX.md "
         "accurate. Then list what you changed.")


class UI:
    def __init__(self, indent="", quiet=False, silent=False):
        """quiet hides streamed text and thinking (subagents); silent hides everything but warnings (--json)."""
        self.indent, self.quiet, self.silent, self.mode, self.fresh = indent, quiet or silent, silent, None, True

    def _out(self, mode, s, color=""):
        if self.quiet or not s:
            return
        if self.mode != mode:  # a new block starts on a fresh line; thinking is labeled
            sys.stdout.write(("" if self.fresh else "\n") + (f"{DIM}thinking: {OFF}" if mode == "think" else ""))
            s = s.lstrip("\n")
        sys.stdout.write(color + s + (OFF if color else ""))
        sys.stdout.flush()
        self.mode, self.fresh = mode, s.endswith("\n") if s else self.fresh

    def text(self, s):
        self._out("text", CONTROL.sub("", s))  # the model's text can't drive the terminal

    def thinking(self, s):
        self._out("think", CONTROL.sub("", s), DIM)

    def end_message(self):
        if self.mode and not self.fresh:
            sys.stdout.write("\n")
        self.mode, self.fresh = None, True

    def _say(self, s):
        if not self.silent:
            print(self.indent + s)

    def tool_call(self, use):
        name, args = use["name"], use["input"]
        brief = json.dumps(args)[:120] if name == "find" else (
            args.get("command") or args.get("path") or args.get("prompt") or json.dumps(args)[:120])
        self._say(f"{CYA}→ {name}{OFF} {printable(str(brief).splitlines()[0][:150]) if brief else ''}")

    def tool_result(self, out, err):
        out = out if isinstance(out, str) else out[0]["text"]
        self._say(f"  {RED if err else DIM}{printable((out.strip().splitlines() or [''])[0][:150])}{OFF}")

    def note(self, s):
        self._say(f"{DIM}· {s}{OFF}")

    def warn(self, s):
        print(f"{self.indent}{YEL}! {CONTROL.sub('', s)}{OFF}", file=sys.stderr)

    def child(self):
        return UI(self.indent + "    ", quiet=True, silent=self.silent)


def context_report(agent) -> str:
    """The total is what the API reported for the last request. For Claude the fixed parts are measured with the
    free token-counting endpoint (nothing goes to the model); elsewhere they're estimated at ~4 characters a token."""
    system, probe = [{"type": "text", "text": agent.system}], [{"role": "user", "content": "x"}]
    groups = [("local tools", [t for t in agent.tools if "type" not in t and not t["name"].startswith("mcp__")]),
              ("MCP tools", [t for t in agent.tools if t["name"].startswith("mcp__")]),
              ("web search", [t for t in agent.tools if "type" in t])]
    try:
        if agent.other:
            raise ValueError
        count = lambda **kw: agent.client.beta.messages.count_tokens(model=agent.model, messages=probe, **kw).input_tokens
        before, totals, tools = count(), [count(system=system)], []
        for _, group in groups:  # each part is measured as what it adds
            tools += group
            totals.append(count(system=system, tools=tools) if group else totals[-1])
        sizes = [b - a for a, b in zip([before] + totals, totals)]
        how = "measured"
    except Exception:  # another provider, or no network: estimate
        sizes = [len(agent.system) // 4] + [len(json.dumps(g)) // 4 if g else 0 for _, g in groups]
        how = "estimated"
    names = ["system prompt (instructions, AGENTS.md, memory, skills)"] + [f"{n} ({len(g)})" for n, g in groups]
    total = agent.last_context  # 0 before the first reply and right after compaction
    rows = [(s, n) for s, n in zip(sizes, names) if s] + ([(total - sum(sizes), f"conversation ({len(agent.messages)} "
                                                           "messages)")] if total else [])
    head = (f"{total:,} of {agent.window:,} tokens ({total / agent.window:.1%}) at the last request" if total
            else "No request since the session started or was compacted. Fixed parts:")
    return (f"{head} · compacts at {agent.compact_at():,}\n" + "\n".join(f"  {s:>9,}  {n}" for s, n in rows)
            + f"\n  ({how}; {agent.model} · session {agent.session.id})")


def print_goal(g, say=print):
    say("No goal." if not g else CONTROL.sub("", f"Goal [{g['status']}] {g['objective']}\n  {g['turns']} turns "
        f"({g['max_turns']} per run)" + (f" · {g['note']}" if g.get("note") else "")))


def configure_model(args, name):
    try:
        prices = [float(x) for x in args.prices.split(",")] if args.prices not in (None, "reported") else None
    except ValueError:
        sys.exit("--prices takes numbers: input,output[,cache read,cache write] in $ per million tokens.")
    if prices and not 2 <= len(prices) <= 4:
        sys.exit("--prices takes 2 to 4 numbers: input,output[,cache read,cache write].")
    given = {"base_url": args.base_url, "api": args.api, "key": args.key_env, "window": args.window, "prices": prices and {
        "input": prices[0], "output": prices[1], "cache_read": (prices + [prices[0]] * 2)[2], "cache_write": (prices + [prices[0]] * 2)[3]}
        or args.prices}
    if any(v is not None for v in given.values()):
        MODELS[name] = {**MODELS.get(name, {}), **{k: v for k, v in given.items() if v is not None}}
    if getattr(args, "autocompact", None) and (note := autocompact(name, args.autocompact, save=False)):
        print(note, file=sys.stderr)


def tokens(text):
    """250000, 250k or 1M: a threshold in tokens, 10,000 or more."""
    t = text.strip().lower().replace(",", "").replace("_", "")
    try:
        n = int(float(t[:-1] if t[-1:] in ("k", "m") else t) * {"k": 1_000, "m": 1_000_000}.get(t[-1:], 1))
    except (ValueError, OverflowError):
        n = 0
    if n < 10_000:
        raise ValueError(f"{text!r} isn't a number of tokens from 10k up, such as 250000, 250k or 1M")
    return n


def autocompact(model, n, save):
    """Summarize the model's conversations at n tokens for the rest of this run, and with save from now on: n goes in
    ~/.mini/models.json as its compact_at, or None takes that out. Returns a note if n was more than the model holds."""
    cfg, note = model_config(model), ""
    most = cfg["window"] - cfg.get("max_output", 64_000)  # the reply that crosses the line must still fit
    if n and n > most:
        n, note = most, (f"{model} holds {cfg['window']:,} tokens, up to {cfg.get('max_output', 64_000):,} of them "
                         f"its reply, so it compacts at {most:,}")
    AUTOCOMPACT.pop(model, None) if n is None else AUTOCOMPACT.update({model: n})
    if save:
        from .session import HOME  # looked up now, not at import: tests move it
        HOME.mkdir(parents=True, exist_ok=True)
        path = (HOME / "models.json").resolve()  # a link to a dotfiles copy stays a link
        mine = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        set_compact_at(mine.setdefault("models", {}), model, n)  # nothing else: a null there means "none"
        tmp = path.with_name(f"models.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(mine, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)  # a crash mid-write leaves the old file whole
        shipped = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))["models"]
        set_compact_at(MODELS, model, n or shipped.get(model, {}).get("compact_at"))  # for new sessions in this run
    return note


def set_compact_at(entries, model, n):
    """Set or take out one model's compact_at in a "models" table, the rest of its entry as it was."""
    entry = {k: v for k, v in entries.get(model, {}).items() if k != "compact_at"} | ({"compact_at": n} if n else {})
    entries.update({model: entry}) if entry else entries.pop(model, None)


def approve_project_mcp(path, servers):
    if not sys.stdin.isatty():  # piped input is the conversation, never consent; the hub says how to approve
        return False
    print(f"Start MCP servers from {json.dumps(str(path))}?", file=sys.stderr)
    for name, spec in servers.items():
        args = spec.get("args", [])
        argv = [spec["command"], *(args if isinstance(args, list) else [args])]
        env = spec.get("env") if isinstance(spec.get("env"), dict) else {}  # NODE_OPTIONS, LD_PRELOAD... can change what runs
        print(f"  {json.dumps(name)}: {json.dumps(argv)}" + (f" with env {json.dumps(list(env))}" if env else ""),
              file=sys.stderr)
    print("Approve this file and remember it? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        return input().strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return False


def main():
    p = argparse.ArgumentParser(prog="mini", description="A minimal agent harness.")
    p.add_argument("action", nargs="?", choices=["login", "logout"],
                   help="sign in to ChatGPT, so chatgpt/ models run on your ChatGPT plan; or sign out")
    p.add_argument("-p", "--prompt", help="run one prompt headless and print the answer")
    p.add_argument("--acp", action="store_true", help="serve the Agent Client Protocol on stdio")
    p.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the latest session")
    p.add_argument("-r", "--resume", help="resume a session by id prefix")
    p.add_argument("--model", help="main model (default from models.json)")
    p.add_argument("--effort", help="low, medium, high (default), xhigh or max (DeepSeek: low, high, max)")
    p.add_argument("--models", action="store_true", help="list the models you can use, then exit")
    p.add_argument("--base-url", help="the model's endpoint, for a model models.json doesn't know or to override it")
    p.add_argument("--api", choices=["messages", "responses", "chat"],
                   help="the endpoint's format: Anthropic Messages (default), OpenAI Responses, or Chat Completions")
    p.add_argument("--key-env", metavar="VAR", help="the environment variable that holds its key; leave it out for a server that needs none")
    p.add_argument("--window", type=int, help="its context window, in tokens")
    p.add_argument("--autocompact", type=tokens, metavar="TOKENS", help="summarize the conversation at this many "
                   "tokens, this run only: 250000, 250k or 1M (/autocompact saves it for the model)")
    p.add_argument("--prices", metavar="IN,OUT[,READ,WRITE]", help="$ per million tokens: input, output, cached input "
                   "read and written (default: input's); or \"reported\": what the provider bills, as OpenRouter reports it")
    p.add_argument("--permissions", choices=["ask", "judge", "yes"],
                   help="who approves risky calls: you, Jev (a decision model; needs OPENROUTER_API_KEY), or nobody. "
                        "Default: judge when that key is set, else ask; headless runs default to ask")
    p.add_argument("--allow", action="append", default=[], metavar="PREFIX",
                   help="pre-approve bash commands starting with these words, or MCP tools starting with PREFIX "
                        "(repeatable). Allowing a test runner lets the model run code it wrote")
    p.add_argument("--goal", help="headless: work until this objective is done")
    p.add_argument("--verify", help="with --goal: command that must pass before the goal counts as done")
    p.add_argument("--max-turns", type=int, default=25)
    p.add_argument("--budget", type=float, help="with --goal: stop after this many dollars")
    p.add_argument("--json", action="store_true", help="headless: print a JSON result line at the end")
    args = p.parse_args()
    for sig in (signal.SIGTERM, signal.SIGHUP) if os.name != "nt" else ():  # a kill or a closed terminal: exit the
        if signal.getsignal(sig) == signal.SIG_DFL:  # normal way, so atexit stops what bash left running; under
            signal.signal(sig, lambda n, _: sys.exit(128 + n))  # nohup, SIGHUP stays ignored
    if os.name == "nt":  # the classic Windows console shows color codes as text until asked to interpret them
        import ctypes
        k = ctypes.windll.kernel32
        for h in (k.GetStdHandle(-11), k.GetStdHandle(-12)):  # stdout, stderr
            mode = ctypes.c_uint32()
            if k.GetConsoleMode(h, ctypes.byref(mode)):
                k.SetConsoleMode(h, mode.value | 0x4)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    for s in (sys.stdout, sys.stderr):  # a pipe on Windows defaults to the locale's code page, which can't print →
        s.reconfigure(encoding="utf-8", errors="replace")
    if args.action:  # mini login, mini logout
        try:
            return getattr(chatgpt, args.action)()
        except (RuntimeError, anthropic.APIConnectionError, KeyboardInterrupt) as e:
            sys.exit(f"ChatGPT sign-in: {str(e) or 'cancelled'}")
    if args.acp:
        with os.fdopen(os.dup(1), "wb") as output:
            os.dup2(2, 1)  # Keep the wire private before importing the SDK or launching any children.
            from .acp import serve
            return serve(args, output, p.error)
    if args.models:  # listing Claude models needs an Anthropic key; the others are always listed, "gpt-*": any gpt-...
        claude = [m.id for m in anthropic.Anthropic().models.list()] if os.environ.get("ANTHROPIC_API_KEY") else []
        return print(*claude, *[m for m in MODELS if other(m)], sep="\n")

    cwd = os.getcwd()
    headless = args.prompt is not None or args.goal is not None
    ui = UI(silent=headless and args.json)
    # Jev by default when its key is there, but a headless run only uses it when asked: nobody watches it.
    mode = args.permissions or ("judge" if os.environ.get("OPENROUTER_API_KEY") and not headless else "ask")
    approver = Approver(auto=mode == "yes", interactive=not headless, allow=args.allow, use_judge=mode == "judge")
    hub, skills = None, find_skills(cwd)

    session = None
    if args.cont or args.resume:
        session = Session.find(cwd, args.resume)
        if not session:
            sys.exit("No session found.")
    meta = next((e for e in session.events() if e["kind"] == "meta"), {}) if session else {}
    if meta and args.model and args.model != meta["model"]:  # ignoring it could bill a key instead of a plan, or back
        sys.exit(f"That session runs on {meta['model']}, and a session keeps its model: leave out --model, or start a new one.")
    configure_model(args, meta.get("model") or args.model or MAIN_MODEL)

    def new(s, model=None):
        nonlocal hub
        opened = MCPHub(cwd, trust_project=approver.auto, approve_project=approve_project_mcp if not headless else None)
        try:
            if frozen := next((e for e in s.events() if e["kind"] == "meta"), None):
                opened.restrict(frozen["tools"])
            for e in opened.errors:
                ui.warn(f"MCP {e}")
            agent = Agent(cwd, s, ui, approver, hub=opened, skills=skills, model=model or args.model,
                          effort=args.effort or "high")
        except BaseException:
            opened.close()
            raise
        if hub:
            hub.close()
        hub = opened
        approver.judge = agent.judge
        if args.effort and agent.effort != args.effort:
            ui.warn(f"{agent.model} doesn't take effort {args.effort}; " + (
                f"using {agent.effort} ({', '.join(agent.efforts)})" if agent.efforts else "it takes no effort setting"))
        agent.goal_defaults = {"verify": args.verify, "max_turns": args.max_turns, "budget": args.budget}
        return agent

    try:
        agent = new(session or Session.create(cwd))
        if headless:
            if args.goal is not None:
                g = agent.set_goal(args.goal, args.verify, args.max_turns, args.budget)
                result = {"status": g["status"], "note": g["note"], "turns": g["turns"]}
            else:
                agent.maybe_compact()
                result = {"stop": agent.turn(args.prompt)}
            if args.json:
                print(json.dumps({**result, "session": agent.session.id,  # null: a model without prices answered
                                  "cost": None if agent.unpriced else round(agent.cost, 4),
                                  "answer": agent.final_text()}))
            stopped = result.get("stop") in ("error", "interrupted", "pause_turn", "max_tokens", "refusal")
            if stopped or result.get("status", "done") != "done":  # a script must see the run (or the goal) didn't finish
                sys.exit(1)
            return
        repl(agent, new)
    except RuntimeError as e:  # e.g. a missing API key
        sys.exit(str(e))
    finally:
        if hub:
            hub.close()


def repl(agent, new):
    try:
        import readline  # noqa: F401  (line editing and history)
    except ImportError:
        pass
    plan = f" · Using ChatGPT plan (manage usage: {chatgpt.USAGE})" if agent.cfg.get("auth") == "chatgpt" else ""
    print(f"{DIM}mini · {agent.model}{plan} · permissions {agent.approver.mode} · session {agent.session.id} · /help for commands{OFF}")
    while True:
        try:
            line = input(f"\n{CYA}›{OFF} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line == "/exit":
            return
        try:
            if not line:  # an empty Enter just asks again
                continue
            agent = command(agent, line, new)
        except KeyboardInterrupt:
            print(f"{YEL}! interrupted{OFF}")
        except Exception as e:  # keep the REPL alive; the session file is still valid
            print(f"{RED}! {type(e).__name__}: {e}{OFF}")


def set_permissions(agent, mode):
    if mode in ("ask", "judge", "yes") and mode != agent.approver.mode:
        agent.approver.auto, agent.approver.use_judge = mode == "yes", mode == "judge"
        agent.pending_system.append(approval(agent.approver))


def session_command(agent, cmd, rest, say=print, harness=False):
    if cmd == "/context":
        say(context_report(agent))
    elif cmd == "/effort":
        if rest and rest not in agent.efforts:
            say(f"{agent.model} has no effort {rest}")
        agent.effort = rest if rest in agent.efforts else agent.effort
        say(f"effort {agent.effort} · {agent.model} takes {', '.join(agent.efforts) or 'no effort setting'}")
    elif cmd == "/dream":
        agent.maybe_compact()
        return agent.turn(DREAM, harness=harness)
    elif cmd == "/compact":
        agent.compact()
    elif cmd == "/autocompact":
        try:
            note = rest and autocompact(agent.model, None if rest == "default" else tokens(rest), save=True)
        except ValueError as e:
            return say(str(e))
        say((f"{note}\n" if note else "") + f"auto-compact at {agent.compact_at():,} tokens on {agent.model}" + (
            ", its default" if rest == "default" else ", saved for this model" if rest else
            " · /autocompact 250k, 1M or default"))
    elif cmd == "/goal":
        if rest in ("", "status"):
            return print_goal(agent.goal, say)
        if rest == "clear":
            agent.clear_goal()
            return say("Goal cleared.")
        if rest == "resume" and (not agent.goal or agent.goal["status"] not in ("paused", "active")):
            return say("No paused goal.")
        g = agent.run_goal() if rest == "resume" else agent.set_goal(
            rest, agent.goal_defaults.get("verify"), agent.goal_defaults.get("max_turns", 25), agent.goal_defaults.get("budget"))
        print_goal(g, say)
        return g


def command(agent, line, new):
    cmd, _, rest = line.partition(" ")
    rest = rest.strip()
    cwd = os.getcwd()
    if cmd == "/help":
        print(HELP)
    elif cmd in ("/context", "/effort", "/dream", "/compact", "/autocompact", "/goal"):
        session_command(agent, cmd, rest)
    elif cmd == "/new":
        agent = new(Session.create(cwd), rest or None)
        print(f"{DIM}new session {agent.session.id}{OFF}")
    elif cmd == "/sessions":
        for sid, turns, _, title, updated in list_sessions(cwd):
            mark = "*" if sid == agent.session.id else " "  # the session you're in
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(updated))
            print(f"{mark} {sid}  {when}  {turns:>3} prompt{'' if turns == 1 else 's'}  {title}")
    elif cmd == "/resume":
        s = Session.find(cwd, rest or None)
        if not s:
            print("No session found.")
            return agent
        agent = new(s)
        print(f"{DIM}resumed {agent.session.id} on {agent.model} ({len(agent.messages)} messages){OFF}")
        if agent.goal:
            print_goal(agent.goal)
    elif cmd == "/permissions":
        set_permissions(agent, rest)
        print(f"permissions {agent.approver.mode} · ask, judge or yes")
    elif cmd.startswith("/"):
        print(f"Unknown command {cmd}. /help lists them.")
    else:
        agent.maybe_compact()
        agent.turn(line)
    return agent


if __name__ == "__main__":
    main()
