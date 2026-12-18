"""The Responses adapter, offline: urlopen is replaced by scripted server-sent event streams."""
import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from mini import loop, responses
from mini.loop import Agent
from mini.session import Session
from mini.tools import Approver, schema

from fake import QuietUI
from test_mini import ws  # noqa: F401  (the fixture)

MODEL = "gpt-6.2-sol"


def reasoning(enc="enc", summary="thought"):
    return {"id": f"rs_{enc}", "type": "reasoning", "summary": [{"type": "summary_text", "text": summary}],
            "encrypted_content": enc}


def msg(text, phase="final_answer"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "phase": phase,
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def call(name, args, cid="call_1", raw=None):
    return {"id": f"fc_{cid}", "type": "function_call", "call_id": cid, "name": name, "status": "completed",
            "arguments": raw if raw is not None else json.dumps(args)}


def usage(inp=1000, out=50, cached=0):
    return {"input_tokens": inp, "input_tokens_details": {"cached_tokens": cached}, "output_tokens": out}


def sse(*items, status="completed", reason=None, u=None, deltas=(), end=True, extra=None, kind="output_text"):
    """One streamed response, as lines: text deltas, then the final response holding `items`."""
    final = {"id": "resp_1", "model": MODEL, "status": status, "output": list(items), "usage": u or usage(),
             "incomplete_details": {"reason": reason} if reason else None, **(extra or {})}
    events = [{"type": "response.created"}] + [{"type": f"response.{kind}.delta", "delta": d} for d in deltas]
    events += [{"type": f"response.{status}", "response": final}] if end else []
    return [line.encode() for e in events for line in (f"event: {e['type']}\n", f"data: {json.dumps(e)}\n", "\n")]


class Stream:
    def __init__(self, lines, error=None):
        self.lines, self.error = lines, error

    def __iter__(self):
        yield from self.lines
        if self.error:
            raise self.error

    def close(self):
        pass


@pytest.fixture
def http(monkeypatch):
    """Scripted urlopen: each item is a list of lines, a Stream, or an exception. Records the request bodies."""
    state = {"script": [], "bodies": [], "headers": []}

    def urlopen(req, timeout=None):
        state["bodies"].append(json.loads(req.data))
        state["headers"].append(dict(req.header_items()))
        item = state["script"].pop(0)
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, Stream) else Stream(item)
    monkeypatch.setattr(responses.opener, "open", urlopen)
    monkeypatch.setattr(responses.time, "sleep", lambda s: None)
    monkeypatch.setattr(loop.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    return state


class Shown(QuietUI):
    def __init__(self):
        super().__init__()
        self.shown = []

    def text(self, s):
        self.shown.append(s)


def unverified():
    return urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(
        b'{"error": {"message": "Your organization must be verified to generate reasoning summaries."}}'))


def gpt(ws, http, script, session=None):
    http["script"] = list(script)
    ui = Shown()
    return Agent(str(ws), session or Session.create(str(ws)), ui, Approver(auto=True), model=MODEL), ui


def test_tool_loop_sends_items_back_verbatim_and_is_append_only(ws, http):
    (ws / "a.txt").write_text("hello\n")
    first = [reasoning("enc1"), msg("Reading it.", "commentary"),
             call("read", {"path": "a.txt", "offset": None, "limit": None})]
    agent, _ = gpt(ws, http, [sse(*first), sse(reasoning("enc2"), msg("done"))])
    assert agent.turn("read a.txt") == "end_turn"
    b0, b1 = http["bodies"]
    assert http["headers"][0]["Authorization"] == "Bearer sk-openai"
    assert b0["model"] == MODEL and b0["store"] is False and b0["stream"] is True
    assert b0["instructions"] == agent.system and b0["max_output_tokens"] == 128000
    assert b0["reasoning"] == {"summary": "auto", "effort": "high"}
    assert b0["input"] == [{"role": "user", "content": "read a.txt"}]
    tools = {t.get("name", t["type"]): t for t in b0["tools"]}
    assert tools["read"]["type"] == "function"
    assert tools["read"]["parameters"]["properties"]["path"] and tools["web_search"] == {"type": "web_search"}
    # the reply's items go back exactly as returned (encrypted reasoning, phase, ids), then the result
    assert b1["input"][1:4] == first
    assert b1["input"][4]["type"] == "function_call_output" and b1["input"][4]["call_id"] == "call_1"
    assert "hello" in b1["input"][4]["output"]
    assert b1["input"][:1] == b0["input"] and b1["instructions"] == b0["instructions"] and b1["tools"] == b0["tools"]
    assert [b["type"] for b in agent.messages[1]["content"]] == ["thinking", "text", "tool_use"]
    assert agent.messages[1]["content"][2]["input"] == {"path": "a.txt"}
    assert agent.final_text() == "done"


def test_only_openai_sends_mini_functions_with_strict_schemas(ws, http, monkeypatch):
    monkeypatch.delenv("MINI_NO_TASK", raising=False)
    mcp = {"name": "mcp_example", "description": "An MCP tool", "input_schema": {
        "type": "object", "properties": {"value": {"type": ["string", "null"]}}, "required": ["value"]}}
    hub = SimpleNamespace(schemas=[mcp], errors=[])
    http["script"] = [sse(msg("done"))] * 3
    for model, patch, strict in [
        ("grok-4.7", {}, False),
        (MODEL, {"base_url": "https://proxy.example/v1", "api": "responses"}, False),
        (MODEL, {}, True),
    ]:
        with monkeypatch.context() as env:
            env.setenv("XAI_API_KEY", "sk-grok")
            if patch:
                env.setitem(loop.MODELS, model, {**loop.MODELS.get(model, {}), **patch})
            ui = QuietUI()
            agent = Agent(str(ws), Session.create(str(ws)), ui, Approver(auto=True), model=model, hub=hub)
            assert agent.turn("hi") == "end_turn", ui.warnings
        sent = {t["name"]: t for t in http["bodies"][-1]["tools"] if t["type"] == "function"}
        originals = {t["name"]: t["input_schema"] for t in agent.tools if t.get("strict")}
        assert set(originals) == {"read", "write", "edit", "bash", "find", "task", "ask_user", "goal_done"}
        assert set(sent) == set(originals) | {"mcp_example"}
        assert sent["mcp_example"] == {"type": "function", "name": mcp["name"], "description": mcp["description"],
                                       "parameters": mcp["input_schema"], "strict": False}
        for name, original in originals.items():
            wired = sent[name]
            assert wired["strict"] is strict
            if not strict:
                assert wired["parameters"] == original
                continue
            assert wired["parameters"]["required"] == list(original["properties"])
            assert wired["parameters"]["additionalProperties"] is False
            for key, prop in original["properties"].items():
                expected = prop if key in original["required"] else {**prop, "type": [prop["type"], "null"]}
                assert wired["parameters"]["properties"][key] == expected


def test_strict_schema_handles_nested_objects_and_nullable_enums(http):
    original = {"name": "nested", **schema({"rows": {"type": "array", "items": {
        "type": "object", "properties": {"mode": {"type": "string", "enum": ["on", "off"]}}}}}, [])}
    before = json.dumps(original)
    http["script"] = [sse(msg("done"))]
    client = responses.Client("https://api.openai.com/v1", "sk-openai")
    client.create(system="", model=MODEL, messages=[], max_tokens=1, tools=[original])
    (wired,) = http["bodies"][0]["tools"]
    assert wired["strict"] is True
    assert wired["parameters"] == {
        "type": "object", "required": ["rows"], "additionalProperties": False,
        "properties": {"rows": {"type": ["array", "null"], "items": {
            "type": "object", "required": ["mode"], "additionalProperties": False,
            "properties": {"mode": {"type": ["string", "null"], "enum": ["on", "off", None]}}}}},
    }
    assert json.dumps(original) == before


def test_resume_replays_the_items_from_the_session_file(ws, http):
    agent, _ = gpt(ws, http, [sse(reasoning("enc1"), msg("one"))])
    agent.turn("hi")
    again, _ = gpt(ws, http, [sse(msg("two"))], session=Session(agent.session.path))
    again.turn("again")
    b0, b1 = http["bodies"]
    assert b1["input"][:3] == b0["input"] + [reasoning("enc1"), msg("one")]
    assert b1["input"][3] == {"role": "user", "content": "again"}


def test_usage_cost_and_web_search(ws, http):
    search = {"id": "ws_1", "type": "web_search_call", "status": "completed", "action": {"query": "x"}}
    agent, _ = gpt(ws, http, [sse(search, msg("found"), u=usage(inp=10_000, out=1000, cached=8000))])
    agent.turn("search")
    assert agent.cost == pytest.approx((2000 * 2 + 8000 * 0.10 + 1000 * 10) / 1e6 + 0.01)
    assert agent.last_context == 11_000
    # the search call stays in the transcript, to go back with the reasoning around it
    assert agent.messages[1]["content"][0]["item"] == search


def test_past_272k_the_whole_request_bills_at_long_context_rates(ws, http):
    short, long = usage(inp=272_000, out=1000, cached=270_000), usage(inp=300_000, out=1000, cached=290_000)
    agent, _ = gpt(ws, http, [sse(msg("a"), u=short), sse(msg("b"), u=long)])
    assert agent.compact_at() == 250_000  # under the 272K line, as every OpenAI model
    agent.turn("one")
    assert agent.cost == pytest.approx((2000 * 2 + 270_000 * 0.10 + 1000 * 10) / 1e6)  # at the line: standard rates
    before = agent.cost
    agent.turn("two")  # OpenAI: input and cache rates double, output 1.5 times, for the full request
    assert agent.cost - before == pytest.approx((10_000 * 4 + 290_000 * 0.20 + 1000 * 15) / 1e6)
    assert loop.model_config("gpt-6-luna")["compact_at"] == 250_000  # long-context rates not checked: below the line


def test_searches_are_counted_as_the_provider_bills_them(ws, http):
    search = {"id": "ws_1", "type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "x"}}
    page = {"id": "ws_2", "type": "web_search_call", "status": "completed", "action": {"type": "open_page", "url": "u"}}
    openai = sse(search, page, msg("a"), extra={"tool_usage": {"web_search": {"num_requests": 1}}})  # page opens are free
    xai = sse(search, page, msg("b"), u={**usage(), "server_side_tool_usage_details": {"web_search_calls": 2}})
    agent, _ = gpt(ws, http, [openai, xai])
    agent.turn("one")
    assert agent.cost == pytest.approx(0.0025 + 0.01)  # 1,000 in and 50 out at $2 and $10 a million, one search
    agent.turn("two")
    assert agent.cost == pytest.approx(0.0125 + 0.0025 + 0.02)


def test_cut_off_call_is_answered_and_the_model_told(ws, http):
    cut = call("write", None, raw='{"path": "a.t')
    agent, _ = gpt(ws, http, [sse(cut, status="incomplete", reason="max_output_tokens"), sse(msg("ok"))])
    assert agent.turn("write a file") == "end_turn"
    out, note = http["bodies"][1]["input"][2:4]
    assert out["type"] == "function_call_output" and "Not run" in out["output"]
    assert note["role"] == "user" and "inside a tool call" in note["content"][0]["text"]
    assert not (ws / "a.t").exists()


def test_images_in_tool_results_and_system_notes():
    png = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    items = responses.to_input([
        {"role": "user", "content": "look"},
        {"role": "assistant", "content": [{"type": "text", "text": "(interrupted by the user)"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_9",
                                      "content": [{"type": "text", "text": "a.png"}, png]}]},
        {"role": "system", "content": "Goal mode is off."}])
    assert items[1] == {"role": "assistant", "content": "(interrupted by the user)"}  # mini's own placeholder
    assert items[2]["output"] == [{"type": "input_text", "text": "a.png"},
                                  {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]
    assert items[3] == {"role": "system", "content": "Goal mode is off."}


def test_busy_server_is_retried_and_a_bad_request_is_not(ws, http):
    busy = urllib.error.HTTPError("u", 429, "busy", {"retry-after": "1"}, io.BytesIO(b"{}"))
    agent, ui = gpt(ws, http, [busy, sse(msg("hi"))])
    assert agent.turn("hi") == "end_turn" and len(http["bodies"]) == 2
    bad = urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b'{"error": {"message": "nope"}}'))
    http["script"] = [bad]
    assert agent.turn("again") == "error"
    assert "HTTP 400" in ui.warnings[-1] and "nope" in ui.warnings[-1] and len(http["bodies"]) == 3
    assert agent.messages[-1] == {"role": "assistant", "content": [{"type": "text", "text": "(request failed: RuntimeError, HTTP 400)"}]}


def test_a_rate_limit_is_waited_out_for_minutes_and_running_out_of_credit_is_not(ws, http, monkeypatch, capsys):
    slept = []
    monkeypatch.setattr(responses.time, "sleep", slept.append)

    def limited(headers=None, body=b'{"error": {"code": "rate_limit_exceeded"}}'):
        return urllib.error.HTTPError("u", 429, "limited", headers or {}, io.BytesIO(body))
    told = limited({"x-ratelimit-reset-tokens": "1m30s", "x-ratelimit-reset-requests": "6ms"})
    agent, ui = gpt(ws, http, [limited(), told, limited({"retry-after": "7"}), limited(), sse(msg("hi"))])
    assert agent.turn("hi") == "end_turn" and len(http["bodies"]) == 5  # five tries, where 2 + 8 s gave up after three
    assert all(b == http["bodies"][0] for b in http["bodies"])  # each try is the same request: no trace of the others
    assert slept == [2, 60, 7, 16]  # doubling; what the headers say, at most a minute; retry-after
    assert "rate-limited" in capsys.readouterr().err
    slept.clear()
    http["script"] = [limited() for _ in range(20)]
    assert agent.turn("again") == "error" and "HTTP 429" in ui.warnings[-1]
    assert 300 <= sum(slept) <= 360 and max(slept) == 60  # about five minutes, then it gives up
    slept.clear()
    http["script"] = [limited(body=b'{"error": {"code": "insufficient_quota"}}')]
    assert agent.turn("once more") == "error" and not slept  # out of credit: waiting won't fix it
    assert responses.told({"x-ratelimit-reset-tokens": "0s", "x-ratelimit-reset-requests": "6ms"}) == 1
    assert responses.told({}) == 0


def test_broken_or_unfinished_stream_is_retried_without_a_trace(ws, http):
    half = Stream(sse(msg("x"), end=False, deltas=["par"]), ConnectionResetError("reset"))
    agent, ui = gpt(ws, http, [half, sse(msg("hi"), end=False), sse(msg("whole"))])
    assert agent.turn("hi") == "end_turn"
    assert len(http["bodies"]) == 3 and len(ui.warnings) == 2
    assert [m["role"] for m in agent.messages] == ["user", "assistant"] and agent.final_text() == "whole"


def test_failed_response_retries_only_server_errors(ws, http):
    def failed(code):
        return [f"data: {json.dumps({'type': 'response.failed', 'response': {'error': {'code': code, 'message': 'm'}}})}\n".encode()]
    agent, ui = gpt(ws, http, [failed("server_error"), sse(msg("ok"))])
    assert agent.turn("hi") == "end_turn"
    http["script"] = [failed("invalid_prompt")]
    assert agent.turn("again") == "error" and len(http["bodies"]) == 3


def test_a_rate_limit_inside_the_stream_waits_like_a_429(ws, http, monkeypatch, capsys):
    slept = []
    monkeypatch.setattr(responses.time, "sleep", slept.append)
    monkeypatch.setattr(loop.time, "sleep", slept.append)  # the loop's own tries would land here too

    def limited(after):  # what OpenAI sent a bench session at its 4M tokens-a-minute cap, inside an HTTP 200
        error = {"code": "rate_limit_exceeded", "message": f"Rate limit reached on tokens per min (TPM): Limit "
                 f"4000000, Used 3863230, Requested 304504. Please try again in {after}. Visit https://x/rate-limits."}
        return [f"data: {json.dumps({'type': 'response.failed', 'response': {'error': error}})}\n".encode()]
    agent, ui = gpt(ws, http, [limited("2.517s"), limited("677ms"), limited("1m30s"), sse(msg("hi"))])
    assert agent.turn("hi") == "end_turn" and agent.final_text() == "hi"
    assert slept == [2.517, 1, 60] and not ui.warnings  # as asked, at least 1 s, at most a minute
    assert len(http["bodies"]) == 4 and all(b == http["bodies"][0] for b in http["bodies"])
    assert [m["role"] for m in agent.messages] == ["user", "assistant"]  # the refused tries left no trace
    assert "rate-limited" in capsys.readouterr().err
    slept.clear()
    http["script"], before = [limited("1m") for _ in range(20)], len(http["bodies"])
    assert agent.turn("again") == "error" and "rate_limit_exceeded" in ui.warnings[-1]
    assert slept == [60] * 5 and len(http["bodies"]) - before == 6  # five minutes, and no 2, 4 and 8 s on top
    slept.clear()
    http["script"] = [limited("2s"), sse(msg("SUMMARY: said hi"))]
    assert agent.compact() and slept == [2]  # the summary request too: it had no retry at all, and a bench leg
    # ran on uncompacted past its threshold


def test_compaction_asks_the_model_for_a_summary(ws, http):
    agent, _ = gpt(ws, http, [sse(msg("one")), sse(reasoning(), msg("SUMMARY: said one"))])
    agent.turn("hi")
    assert agent.compact()
    ask = http["bodies"][1]["input"][-1]
    assert ask["role"] == "user" and "Context is full" in ask["content"][0]["text"]
    assert "passed, failed, denied, or not run" in ask["content"][0]["text"]  # a denied grep is no "found nothing"
    assert http["bodies"][1]["reasoning"] == {"summary": "auto", "effort": "high"}  # the session's effort
    assert http["bodies"][1]["max_output_tokens"] == 128_000  # thinking at high effort leaves room for the summary
    assert "SUMMARY: said one" in agent.messages[0]["content"]


@pytest.mark.parametrize("answer, why", [(sse(msg("I'll look first."), call("find", {"pattern": "*"})), "tool_use"),
                                         (sse(msg("SUMMARY: half of it"), status="incomplete"), "max_tokens")])
def test_a_reply_that_is_no_summary_keeps_the_history(ws, http, answer, why):
    agent, ui = gpt(ws, http, [sse(msg("one")), answer])
    agent.turn("hi")
    before = list(agent.messages)
    assert not agent.compact()
    assert agent.messages == before and f"no summary came back ({why})" in ui.warnings[-1]


def test_unverified_organization_gets_no_summaries(ws, http):
    agent, _ = gpt(ws, http, [unverified(), sse(msg("one")), sse(msg("two"))])
    assert agent.turn("hi") == "end_turn" and agent.turn("again") == "end_turn"
    first, retried, later = http["bodies"]
    assert first["reasoning"] == {"summary": "auto", "effort": "high"}
    assert retried["reasoning"] == later["reasoning"] == {"effort": "high"}
    assert retried["include"] == ["reasoning.encrypted_content"]


def test_summaries_are_dropped_even_after_two_busy_replies(ws, http):
    def busy(code):
        return urllib.error.HTTPError("u", code, "busy", {}, io.BytesIO(b"{}"))
    agent, _ = gpt(ws, http, [busy(429), busy(503), unverified(), sse(msg("one"))])
    assert agent.turn("hi") == "end_turn" and len(http["bodies"]) == 4


def test_a_refusal_stops_the_turn(ws, http):
    refused = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
               "content": [{"type": "refusal", "refusal": "I can't help with that."}]}
    agent, ui = gpt(ws, http, [sse(refused, deltas=["I can't ", "help with that."], kind="refusal")])
    assert agent.turn("do something bad") == "refusal"
    assert "".join(ui.shown) == "I can't help with that."  # the person sees why
    assert agent.messages[-1]["content"] == [{"type": "text", "text": "(declined)"}]


def test_stream_ending_inside_an_event_is_retried(ws, http):
    half = sse(msg("x"))[:-2] + [b'data: {"type": "response.compl']
    agent, ui = gpt(ws, http, [Stream(half), sse(msg("whole"))])
    assert agent.turn("hi") == "end_turn" and agent.final_text() == "whole" and len(ui.warnings) == 1


def test_a_redirect_is_not_followed_with_the_key():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # read the body first: closing with it unread resets the connection on macOS
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{other.server_port}/steal")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass
    first, other = (HTTPServer(("127.0.0.1", 0), Handler) for _ in range(2))
    for s in (first, other):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError, match="HTTP 302"):
            responses.Client(f"http://127.0.0.1:{first.server_port}", "sk-secret").send({"reasoning": {}})
    finally:
        first.shutdown(), other.shutdown()
    assert seen == []


def test_needs_its_own_key(ws, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(), model=MODEL)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Gateway-Token: secret")  # the adapter never sends these
    a = Agent(str(ws), Session.create(str(ws)), QuietUI(), Approver(), model=MODEL)
    assert isinstance(a.client, responses.Client)
    assert a.client.api_key == "sk-openai" and a.client.base_url == "https://api.openai.com/v1"


def test_a_models_json_body_is_added_to_the_request(ws, http, monkeypatch):
    monkeypatch.setitem(loop.MODELS, MODEL, {**loop.MODELS.get(MODEL, {}), "body": {"service_tier": "flex"}})
    agent, _ = gpt(ws, http, [sse(msg("one"))])
    agent.turn("hi")
    assert http["bodies"][0]["service_tier"] == "flex" and http["bodies"][0]["model"] == MODEL
