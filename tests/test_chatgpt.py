"""Sign in with ChatGPT, offline: OpenAI's sign-in server faked on loopback, and a browser that follows the authorize
URL straight back to mini's callback."""
import base64
import hashlib
import io
import json
import os
import re
import stat
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import pytest

from mini import chatgpt, cli, responses
from mini.loop import Agent
from mini.session import Session
from mini.tools import Approver

from fake import QuietUI
from test_mini import ws  # noqa: F401  (the fixture)
from test_responses import call, http, msg, sse  # noqa: F401  (http: the fixture)

REGISTERED = {"host_id": "urn:uuid:host-1", "client_id": "oaiapp_1", "subject": "user-1", "email": "pat@example.com"}


def jwt(**claims):
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{enc({'alg': 'RS256'})}.{enc(claims)}.signature"


def tokens(nonce, n=1, sub="user-1", scope=chatgpt.SCOPES):
    return {"access_token": f"at-{n}", "refresh_token": f"rt-{n}", "token_type": "Bearer", "expires_in": 3600,
            "scope": scope, "id_token": jwt(iss=chatgpt.ISSUER, aud="oaiapp_1", sub=sub, email="pat@example.com",
                                            nonce=nonce, exp=time.time() + 3600)}


@pytest.fixture
def auth(ws, monkeypatch):
    """OpenAI's sign-in server: records each request; `answer(path, form)` gives the status and body of a POST."""
    state = {"requests": [], "answer": None}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            data = b"" if body is None else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            state["requests"].append((self.path, None))
            self.reply(200, {"issuer": base, "revocation_endpoint": base + "/oauth/revoke"})

        def do_POST(self):
            form = dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode()))
            state["requests"].append((self.path, form))
            self.reply(*state["answer"](self.path, form))

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    base = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(chatgpt, "ISSUER", base)
    yield state
    server.shutdown()
    server.server_close()


def browser(seen, **back):
    """Records the authorize URL's parameters and sends the callback the browser would, from a thread: mini answers
    only once open_browser returns. `back` changes the callback's parameters (None leaves one out)."""
    def open_browser(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        seen.update(q, url=url)
        params = {k: v for k, v in {"code": "code-1", "state": q["state"], "client_id": "oaiapp_1", **back}.items()
                  if v is not None}
        callback = q["redirect_uri"] + "?" + urllib.parse.urlencode(params)
        threading.Thread(target=lambda: urllib.request.urlopen(callback, timeout=10).read(), daemon=True).start()
    return open_browser


def test_the_first_sign_in_registers_mini_and_saves_the_plan_tokens(auth, capsys):
    seen = {}
    auth["answer"] = lambda path, form: (200, tokens(seen["nonce"]))
    chatgpt.login(browser(seen))
    assert seen["client_id"] == "dynamic_agent_client" and seen["agent_name_hint"] == "mini" and "login_hint" not in seen
    assert seen["ext_agent_host_id"].startswith("urn:uuid:") and seen["scope"] == chatgpt.SCOPES
    assert seen["response_type"] == "code" and seen["resource"] == "https://api.openai.com/v1"
    assert re.fullmatch(r"http://127\.0\.0\.1:\d+/auth/callback", seen["redirect_uri"]) and "%20" in seen["url"]
    (path, form), = auth["requests"]
    assert path == "/api/accounts/oauth/token" and form["grant_type"] == "authorization_code"
    assert form["client_id"] == "oaiapp_1" and form["code"] == "code-1"  # the issued ID, never dynamic_agent_client
    assert form["redirect_uri"] == seen["redirect_uri"] and form["resource"] == seen["resource"]
    digest = hashlib.sha256(form["code_verifier"].encode()).digest()
    assert seen["code_challenge_method"] == "S256" and seen["code_challenge"] == base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    rec = chatgpt.load()
    assert {k: rec[k] for k in ("client_id", "subject", "email", "access_token", "refresh_token")} == {
        "client_id": "oaiapp_1", "subject": "user-1", "email": "pat@example.com", "access_token": "at-1", "refresh_token": "rt-1"}
    assert rec["host_id"] == seen["ext_agent_host_id"] and "chatgpt.tokens.use.direct" in rec["scopes"]
    assert 3500 < rec["expires_at"] - time.time() <= 3600
    if os.name != "nt":
        assert stat.S_IMODE(chatgpt.path().stat().st_mode) == 0o600
    err = capsys.readouterr().err
    assert "Continue with ChatGPT" in err and "You're using your ChatGPT plan" in err and chatgpt.USAGE in err


def test_a_returning_sign_in_reuses_the_registration_and_host(auth):
    chatgpt.save(REGISTERED)
    seen = {}
    auth["answer"] = lambda path, form: (200, tokens(seen["nonce"], n=2))
    chatgpt.login(browser(seen, client_id=None))  # a returning callback may leave the client ID out
    assert seen["client_id"] == "oaiapp_1" and "agent_name_hint" not in seen and seen["login_hint"] == "pat@example.com"
    assert seen["ext_agent_host_id"] == "urn:uuid:host-1" and auth["requests"][0][1]["client_id"] == "oaiapp_1"
    assert chatgpt.load() == {**chatgpt.load(), **REGISTERED, "access_token": "at-2", "refresh_token": "rt-2"}


@pytest.mark.parametrize("case", ["denied", "another attempt", "another client", "no plan scope", "wrong nonce",
                                  "another account"])
def test_a_sign_in_that_does_not_check_out_saves_no_tokens(auth, case):
    returning = case in ("another client", "another account")
    if returning:
        chatgpt.save(REGISTERED)
    seen, back = {}, {"denied": {"error": "access_denied", "code": None}, "another attempt": {"state": "stale"},
                      "another client": {"client_id": "oaiapp_9"}}.get(case, {})
    auth["answer"] = lambda path, form: (200, tokens("other" if case == "wrong nonce" else seen["nonce"],
                                                     sub="user-2" if case == "another account" else "user-1",
                                                     scope="openid profile email" if case == "no plan scope" else chatgpt.SCOPES))
    with pytest.raises(RuntimeError) as e:
        chatgpt.login(browser(seen, **back))
    rec = chatgpt.load()
    assert "refresh_token" not in rec and "access_token" not in rec
    exchanged = case in ("no plan scope", "wrong nonce", "another account")  # the rest stop before using a code
    assert len(auth["requests"]) == exchanged
    if case in ("no plan scope", "wrong nonce"):  # registered all the same: the next sign-in reuses it
        assert rec["client_id"] == "oaiapp_1"
    if case == "no plan scope":  # and asks again, since a returning sign-in shows no consent screen
        assert "OPENAI_API_KEY" in str(e.value) and "prompt" not in seen
        auth["answer"] = lambda path, form: (200, tokens(again["nonce"]))
        chatgpt.login(browser(again := {}, client_id=None))
        assert again["client_id"] == "oaiapp_1" and again["prompt"] == "consent" and chatgpt.load()["refresh_token"] == "rt-1"
    if returning:
        assert {k: rec[k] for k in REGISTERED} == REGISTERED


def test_a_refresh_rotates_the_token_once_when_two_minis_need_it(auth):
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 60})
    lock = chatgpt.path().with_suffix(".lock")
    lock.touch()
    os.utime(lock, (time.time() - 120,) * 2)  # left behind by a mini that died mid-refresh
    current = ["rt-1"]

    def answer(path, form):
        if form["refresh_token"] != current[0]:  # OpenAI's answer to a refresh token used twice
            return 400, {"error": "refresh_token_reused"}
        time.sleep(0.3)
        current[0] = "rt-2"
        return 200, {"access_token": "at-2", "refresh_token": "rt-2", "expires_in": 3600, "scope": chatgpt.SCOPES}
    auth["answer"] = answer
    got = []
    threads = [threading.Thread(target=lambda: got.append(chatgpt.token())) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == ["at-2", "at-2"] and len(auth["requests"]) == 1
    (path, form), = auth["requests"]
    assert form == {"grant_type": "refresh_token", "client_id": "oaiapp_1", "refresh_token": "rt-1",
                    "resource": "https://api.openai.com/v1"}  # no scope: the grant stays as it is
    assert chatgpt.load()["refresh_token"] == "rt-2" and not lock.exists()
    assert chatgpt.token() == "at-2" and len(auth["requests"]) == 1  # an hour left: no refresh


def test_an_ended_sign_in_asks_for_a_new_one_and_an_outage_keeps_it(auth):
    signed_in = {**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 60}
    chatgpt.save(signed_in)
    auth["answer"] = lambda path, form: (500, {"error": "server_error"})
    with pytest.raises(anthropic.APIConnectionError):  # the loop's retries take it from here
        chatgpt.token()
    assert chatgpt.load() == signed_in
    auth["answer"] = lambda path, form: (400, {"error": "invalid_grant", "error_description": "revoked"})
    with pytest.raises(RuntimeError, match="mini login"):
        chatgpt.token()
    assert chatgpt.load() == REGISTERED
    with pytest.raises(RuntimeError, match="mini login"):
        chatgpt.token()


def test_logout_revokes_the_session_and_keeps_the_registration(auth, capsys):
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    auth["answer"] = lambda path, form: (200, None)  # an empty 200 is success
    chatgpt.logout()
    assert auth["requests"] == [("/.well-known/openid-configuration", None), (
        "/oauth/revoke", {"token": "rt-1", "token_type_hint": "refresh_token", "client_id": "oaiapp_1"})]
    assert chatgpt.load() == REGISTERED and "Signed out of ChatGPT." in capsys.readouterr().err


def test_requests_on_the_plan_take_the_token_and_the_body_this_route_accepts(ws, http):
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    http["script"] = [sse(msg("hello"))]
    ui = QuietUI()
    agent = Agent(str(ws), Session.create(str(ws)), ui, Approver(auto=True), model="chatgpt/gpt-6.2-sol")
    agent.pending_system.append("A note from the harness.")
    assert agent.turn("hi") == "end_turn"
    (body,), (headers,) = http["bodies"], http["headers"]
    assert headers["Authorization"] == "Bearer at-1" and "max_output_tokens" not in body
    assert body["model"] == "gpt-6.2-sol" and body["store"] is False and body["stream"] is True
    roles = [i.get("role") for i in body["input"]]
    assert "system" not in roles and "developer" in roles  # this route refuses system items
    assert agent.unpriced and agent.cost == 0  # the plan, never the API's prices for the same model
    assert agent.compact_at() == 250_000 and any(t.get("type") == "web_search" for t in body["tools"])
    read = next(t for t in body["tools"] if t.get("name") == "read")
    assert read["strict"] is True and read["parameters"]["required"] == ["path", "offset", "limit"]
    assert read["parameters"]["properties"]["offset"]["type"] == ["integer", "null"]
    limit = b'{"error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "Usage limit reached"}}'
    http["script"] = [urllib.error.HTTPError("u", 429, "limit", {}, io.BytesIO(limit))]
    assert agent.turn("again") == "error" and len(http["bodies"]) == 2  # no waiting: the limit won't clear in minutes
    assert chatgpt.USAGE in ui.warnings[-1] and "Usage limit reached on your ChatGPT plan" in ui.warnings[-1]
    unavailable = responses.failed({"code": "subscription_sharing_usage_unavailable", "message": "try later"})
    assert isinstance(unavailable, anthropic.APIConnectionError)  # inside the stream: tried again


def test_a_chatgpt_model_needs_a_sign_in_before_anything_is_written(ws):
    with pytest.raises(RuntimeError, match="mini login"):
        Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(auto=True), model="chatgpt/gpt-6.2-sol")


def test_mini_login_and_logout_commands(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(chatgpt, "login", lambda: calls.append("login"))
    monkeypatch.setattr(chatgpt, "logout", lambda: calls.append("logout"))
    for action in ("login", "logout"):
        monkeypatch.setattr(sys, "argv", ["mini", action])
        cli.main()
    assert calls == ["login", "logout"]

    def refused():
        raise RuntimeError("ChatGPT sign-in ended: access_denied.")
    monkeypatch.setattr(chatgpt, "login", refused)
    monkeypatch.setattr(sys, "argv", ["mini", "login"])
    with pytest.raises(SystemExit, match="access_denied"):
        cli.main()


def test_the_sign_in_file_counts_as_a_secret(ws):
    from mini.tools import LocalTools
    assert LocalTools(ws, Approver(auto=True))._secret(chatgpt.path())  # Jev never approves reading it: you decide


def test_the_plan_token_goes_to_openai_alone(ws, http, monkeypatch):
    from mini.loop import MODELS
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    # ~/.mini/models.json merges per field: a family pointed at a proxy keeps the plan's sign-in
    monkeypatch.setitem(MODELS, "chatgpt/*", {**MODELS["chatgpt/*"], "base_url": "https://proxy.example/v1"})
    ui = QuietUI()
    agent = Agent(str(ws), Session.create(str(ws)), ui, Approver(auto=True), model="chatgpt/gpt-6.2-sol")
    assert agent.turn("hi") == "error" and not http["bodies"] and "api.openai.com" in ui.warnings[-1]


def test_other_providers_limits_and_errors_are_handled_as_before(ws, http):
    from test_responses import gpt
    quota = b'{"error": {"code": "usage_limit_exceeded", "message": "per minute"}}'
    agent, ui = gpt(ws, http, [urllib.error.HTTPError("u", 429, "limit", {}, io.BytesIO(quota)), sse(msg("hi"))])
    assert agent.turn("hi") == "end_turn" and len(http["bodies"]) == 2  # waited out: only a plan's limit isn't
    assert type(responses.failed({"code": "model_unavailable", "message": "m"})) is RuntimeError  # not tried again


def test_a_resumed_session_refuses_another_model_rather_than_ignoring_it(ws, http, monkeypatch):
    from test_responses import MODEL, gpt
    agent, ui = gpt(ws, http, [sse(msg("hi"))])
    assert agent.turn("hi") == "end_turn"
    monkeypatch.setattr(sys, "argv", ["mini", "-c", "--model", "chatgpt/gpt-6.2-sol", "-p", "go on"])
    with pytest.raises(SystemExit, match=f"runs on {MODEL}"):  # else it went on billing the key
        cli.main()
    assert len(http["bodies"]) == 1


def test_an_editor_moved_onto_the_plan_refuses_a_thread_that_runs_on_a_key(ws, http, monkeypatch):
    from types import SimpleNamespace
    from mini import acp
    from test_responses import MODEL, gpt
    agent, ui = gpt(ws, http, [sse(msg("hi"))])
    assert agent.turn("hi") == "end_turn"

    def build(model):
        args = SimpleNamespace(model=model, prices=None, base_url=None, api=None, key_env=None, window=None)
        return acp.Editor(args).build(str(ws), agent.session, [], "ask")
    with pytest.raises(RuntimeError, match=f"runs on {MODEL}, not on your ChatGPT plan"):  # the editor shows no model
        build("chatgpt/gpt-6.2-sol")
    model, _, hub = build("gpt-6.1-sol")  # another model on a key: the thread goes on on its own, as before
    hub.close()
    assert model == MODEL and len(http["bodies"]) == 1
    monkeypatch.setattr(acp, "MAIN_MODEL", "chatgpt/gpt-6.2-sol")  # set by MINI_MODEL or models.json, not --model
    with pytest.raises(RuntimeError, match="now set to chatgpt/gpt-6.2-sol, on your ChatGPT plan"):
        build(None)


def plan_sse(*items):
    """A stream as a ChatGPT plan sends it: each item as it finishes, and a final response without the list."""
    lines = sse()  # created, then completed with "output": []
    done = [f"data: {json.dumps({'type': 'response.output_item.done', 'output_index': i, 'item': it})}\n\n".encode()
            for i, it in reversed(list(enumerate(items)))]  # out of order, as parallel calls can finish
    return lines[:3] + done + lines[3:]


def test_a_plan_reply_is_read_from_its_items_as_they_finish(ws, http):
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    (ws / "notes.txt").write_text("alpha beta\n")
    http["script"] = [plan_sse(msg("Reading.", "commentary"), call("read", {"path": "notes.txt"})),
                      plan_sse(msg("beta alpha"))]
    agent = Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(auto=True), model="chatgpt/gpt-6.2-sol")
    assert agent.turn("reverse the words in notes.txt") == "end_turn" and agent.final_text() == "beta alpha"
    sent = http["bodies"][1]["input"]
    assert [i.get("type") for i in sent[-3:]] == ["message", "function_call", "function_call_output"]  # in order


def test_a_plan_model_takes_its_gpt_models_settings_but_not_its_prices(ws, http):
    from mini.loop import model_config
    luna, sol = model_config("chatgpt/gpt-6-luna"), model_config("chatgpt/gpt-6.2-sol")
    assert luna["efforts"] == model_config("gpt-6-luna")["efforts"] and "max" in luna["efforts"]
    assert sol["compact_at"] == model_config("gpt-6.2-sol")["compact_at"] == 250_000  # under OpenAI's 272K line
    assert "prices" not in luna and "prices_long" not in sol and luna["search"] == sol["search"] == 0
    assert luna["auth"] == "chatgpt" and "key" not in luna  # the plan's route, never the API key's
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    http["script"] = [sse(msg("hi"))]
    agent = Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(auto=True), model="chatgpt/gpt-6-luna",
                  effort="max")
    assert agent.turn("hi") == "end_turn" and http["bodies"][-1]["reasoning"]["effort"] == "max"


def test_a_plan_session_keeps_its_cache_key_and_a_subagent_has_its_own(ws, http, monkeypatch):
    from test_responses import gpt
    monkeypatch.setenv("MINI_NO_TASK", "0")
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    http["script"] = [sse(call("task", {"prompt": "look around"})), sse(msg("seen")), sse(msg("done")), sse(msg("summary"))]
    agent = Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(auto=True), model="chatgpt/gpt-6.2-sol")
    assert agent.turn("go") == "end_turn" and agent.summarize()
    keys = [b.get("prompt_cache_key") for b in http["bodies"]]
    sid = agent.session.id
    assert keys[0] == keys[2] == keys[3] == sid and keys[1].startswith(f"{sid}-sub-")  # the summary shares its start
    ids = [h.get("Session_id") for h in http["headers"]]  # the header the route keeps a session's cache by
    assert ids[0] == ids[2] == ids[3] != ids[1] and str(uuid.UUID(ids[0])) == ids[0]  # a UUID, as Freehand sends
    first, then = http["bodies"][0], http["bodies"][2]  # append-only: what the cache reuses is the unchanged start
    assert (first["instructions"], first["tools"]) == (then["instructions"], then["tools"])
    assert then["input"][:len(first["input"])] == first["input"]
    keyed, _ = gpt(ws, http, [sse(msg("hi"))])
    assert keyed.turn("hi") == "end_turn"  # an API key caches without either: nothing changes there
    assert "prompt_cache_key" not in http["bodies"][-1] and "Session_id" not in http["headers"][-1]
    keyed.cfg["body"] = None  # a models.json entry that clears its body: no fields, as before
    assert keyed.extra() == {}


def test_a_finished_item_without_its_place_is_never_put_in_a_guessed_one(ws, http):
    from test_responses import gpt
    stray = [f"data: {json.dumps({'type': 'response.output_item.done', 'item': msg('hi')})}\n\n".encode()]
    lines = sse(msg("hi"))
    agent, _ = gpt(ws, http, [lines[:3] + stray + lines[3:]])
    assert agent.turn("hi") == "end_turn" and agent.final_text() == "hi"  # the final response's list, as sent
    chatgpt.save({**REGISTERED, "access_token": "at-1", "refresh_token": "rt-1", "expires_at": time.time() + 3600})
    lines = plan_sse(msg("Reading.", "commentary"), call("read", {"path": "a.txt"}))  # the call at 1 finishes first
    http["script"] = [lines[:4] + stray + lines[4:], sse(msg("done"))]
    agent = Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(auto=True), model="chatgpt/gpt-6.2-sol")
    assert agent.turn("hi") == "error"  # loud, rather than the text in the call's place and the call dropped


def test_logout_before_mini_ever_ran_and_a_failed_save_leaves_no_tokens_behind(ws, capsys, monkeypatch):
    chatgpt.logout()  # no ~/.mini yet
    assert "Not signed in" in capsys.readouterr().err

    def refused(*args):
        raise PermissionError("another process has it open")
    monkeypatch.setattr(chatgpt.os, "replace", refused)
    with pytest.raises(PermissionError):
        chatgpt.save({**REGISTERED, "refresh_token": "rt-1"})
    assert not list(chatgpt.path().parent.glob("chatgpt.*.tmp"))
