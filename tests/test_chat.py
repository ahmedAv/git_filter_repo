"""The Chat Completions adapter, offline: urlopen is replaced by scripted server-sent event streams."""
import io
import json
import urllib.error

import pytest

from mini import chat, loop, responses
from mini.loop import Agent
from mini.session import Session
from mini.tools import Approver

from test_mini import ws  # noqa: F401  (the fixture)
from test_responses import Shown, Stream, http  # noqa: F401  (the fixture)

LOCAL = {"base_url": "http://localhost:11434/v1", "api": "chat"}  # no key, prices, efforts or search: a local server
SIG = {"google": {"thought_signature": "sig=="}}


def chunks(*deltas, finish="stop", usage=None, done=True, model="m"):
    """One streamed reply: each delta in its own chunk, the finish reason, the usage chunk, [DONE]."""
    evs = [{"model": model, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    evs += [{"model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}] if finish else []
    evs += [{"model": model, "choices": [], "usage": usage}] if usage else []
    return [f"data: {json.dumps(e)}\n\n".encode() for e in evs] + ([b"data: [DONE]\n\n"] if done else [])


def run(ws, http, monkeypatch, script, name="local", cfg=LOCAL, session=None):
    monkeypatch.setitem(loop.MODELS, name, cfg)
    http["script"] = list(script)
    ui = Shown()
    return Agent(str(ws), session or Session.create(str(ws)), ui, Approver(auto=True), model=name), ui


def call_deltas():
    """A tool call streamed in pieces, the way OpenAI-style servers send it, with Gemini's signature on it."""
    return [{"role": "assistant", "reasoning_content": "I should "}, {"reasoning_content": "read it."},
            {"content": "Reading."},
            {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "extra_content": SIG,
                             "function": {"name": "read", "arguments": ""}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": '}}]},
            {"tool_calls": [{"index": 0, "type": "function", "function": {"arguments": '"a.txt"}'}}]}]


def test_tool_loop_sends_the_reply_back_whole_and_is_append_only(ws, http, monkeypatch):
    (ws / "a.txt").write_text("hello\n")
    usage = {"prompt_tokens": 900, "completion_tokens": 40}
    agent, ui = run(ws, http, monkeypatch, [chunks(*call_deltas(), finish="tool_calls", usage=usage),
                                            chunks({"content": "done"}, usage=usage)])
    assert agent.turn("read a.txt") == "end_turn"
    b0, b1 = http["bodies"]
    assert "Authorization" not in http["headers"][0]  # no key named: none sent, not the Anthropic one
    assert b0["model"] == "local" and b0["stream"] is True and b0["stream_options"] == {"include_usage": True}
    assert b0["max_tokens"] == 32_000 and "reasoning_effort" not in b0  # a quarter of the 128K default window
    assert b0["messages"][:2] == [{"role": "system", "content": agent.system}, {"role": "user", "content": "read a.txt"}]
    names = [t["function"]["name"] for t in b0["tools"]]
    assert "read" in names and "web_search" not in names and all(t["type"] == "function" for t in b0["tools"])
    # the reply goes back whole, as it came: reasoning, text, the call with its signature, no stream index
    sent = b1["messages"][2]
    assert sent == {"role": "assistant", "reasoning_content": "I should read it.", "content": "Reading.",
                    "tool_calls": [{"id": "call_1", "type": "function", "extra_content": SIG,
                                    "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}]}
    assert b1["messages"][3]["role"] == "tool" and b1["messages"][3]["tool_call_id"] == "call_1"
    assert "hello" in b1["messages"][3]["content"]
    assert b1["messages"][:2] == b0["messages"][:2] and b1["tools"] == b0["tools"]
    assert [b["type"] for b in agent.messages[1]["content"]] == ["thinking", "text", "tool_use"]
    assert agent.messages[1]["content"][2]["input"] == {"path": "a.txt"}
    assert agent.final_text() == "done" and "Reading." in ui.shown
    assert agent.unpriced and agent.cost == 0 and agent.last_context == 940  # no prices: cost unknown, not $0


def test_resume_replays_the_reply_from_the_session_file(ws, http, monkeypatch):
    agent, _ = run(ws, http, monkeypatch, [chunks({"role": "assistant", "content": "one"})])
    agent.turn("hi")
    again, _ = run(ws, http, monkeypatch, [chunks({"content": "two"})], session=Session(agent.session.path))
    again.turn("again")
    b0, b1 = http["bodies"]
    assert b1["messages"][:3] == b0["messages"] + [{"role": "assistant", "content": "one"}]
    assert b1["messages"][3] == {"role": "user", "content": "again"}


def test_notes_are_user_text_and_images_follow_the_tool_results():
    png = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    msgs = [{"role": "user", "content": "look"}, {"role": "system", "content": "Approval changed."},
            {"role": "assistant", "content": [{"type": "text", "text": "(interrupted by the user)"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1",
                                          "content": [{"type": "text", "text": "an image"}, png]},
                                         {"type": "text", "text": "cut off"}]}]
    out = chat.to_messages("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"}  # the only system message: templates refuse later ones
    assert out[1] == {"role": "user", "content": "look\n\nApproval changed."}  # one user message, not two in a row
    assert out[2] == {"role": "assistant", "content": "(interrupted by the user)"}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "an image"}
    assert out[4] == {"role": "user", "content": [{"type": "text", "text": "cut off"},
                                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}


def test_prices_cached_tokens_effort_and_key(ws, http, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    cfg = {"base_url": "https://example.test/v1beta/openai", "api": "chat", "key": "GEMINI_API_KEY",
           "efforts": ["low", "medium", "high"], "prices": {"input": 1, "output": 4, "cache_read": 0.25, "cache_write": 1}}
    usage = {"prompt_tokens": 10_000, "completion_tokens": 1000, "total_tokens": 11_500,  # Google: thinking only in total
             "prompt_tokens_details": {"cached_tokens": 8000}}
    agent, _ = run(ws, http, monkeypatch, [chunks({"content": "x"}, usage=usage)], name="gemini-x", cfg=cfg)
    agent.turn("hi")
    assert http["headers"][0]["Authorization"] == "Bearer g-key" and http["bodies"][0]["reasoning_effort"] == "high"
    assert not agent.unpriced and agent.cost == pytest.approx((2000 * 1 + 8000 * 0.25 + 1500 * 4) / 1e6)
    assert agent.last_context == 11_500
    counted = chat.to_message({"content": "x"}, "stop", {**usage, "completion_tokens": 1500}, "m")  # others: inside it
    assert counted.usage.output_tokens == 1500


def test_a_reported_cost_prices_each_reply(ws, http, monkeypatch):
    cfg = {**LOCAL, "prices": "reported"}  # OpenRouter's families: its price depends on where it routed the request
    agent, _ = run(ws, http, monkeypatch, [chunks({"content": "x"}, usage={"prompt_tokens": 9, "completion_tokens": 1,
                                                                             "cost": 0.004}),
                                           chunks({"content": "y"}, usage={"prompt_tokens": 9, "completion_tokens": 1,
                                                                           "cost": 0.0025})], cfg=cfg)
    agent.turn("hi")
    agent.turn("again")
    assert agent.cost == pytest.approx(0.0065) and not agent.unpriced
    b0, b1 = http["bodies"]
    assert b1["messages"][:2] == b0["messages"]  # append-only: pricing changes nothing that is sent
    agent.set_goal("x", budget=1)  # a budget can trip, so it is allowed
    silent, _ = run(ws, http, monkeypatch, [chunks({"content": "z"}, usage={"prompt_tokens": 9, "completion_tokens": 1})],
                    cfg=cfg)
    silent.turn("hi")
    assert silent.unpriced and silent.cost == 0  # "reported" but nothing was: unknown, not $0


def test_the_output_cap_takes_the_newer_name_when_asked(ws, http, monkeypatch):
    refused = urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(
        b'{"error": {"message": "Unsupported parameter: \'max_tokens\'. Use \'max_completion_tokens\' instead."}}'))
    agent, _ = run(ws, http, monkeypatch, [refused, chunks({"content": "ok"})])
    assert agent.turn("hi") == "end_turn"
    assert "max_tokens" not in http["bodies"][1] and http["bodies"][1]["max_completion_tokens"] == 32_000


def test_a_cut_off_stream_is_retried_and_done_alone_ends_a_reply(ws, http, monkeypatch):
    cut = chunks({"content": "par"}, finish=None, done=False)  # no finish reason, no [DONE]: it broke
    agent, _ = run(ws, http, monkeypatch, [cut, chunks({"content": "whole"}, finish=None)])  # [DONE] only: complete
    assert agent.turn("hi") == "end_turn" and agent.final_text() == "whole" and len(http["bodies"]) == 2
    assert len(agent.messages) == 2  # the broken attempt left nothing in the transcript


def test_a_rate_limit_mid_stream_is_waited_out_and_sent_again(ws, http, monkeypatch):
    slept = []
    monkeypatch.setattr(responses.time, "sleep", slept.append)
    err = [b'data: {"error": {"code": "rate_limit_exceeded", "message": "Please try again in 3s."}}\n\n']
    part = chunks({"content": "par"}, finish=None, done=False)[:1] + err  # a partial reply, then the limit
    agent, _ = run(ws, http, monkeypatch, [part, chunks({"content": "whole"})])
    assert agent.turn("hi") == "end_turn" and agent.final_text() == "whole" and slept == [3]
    assert len(http["bodies"]) == 2 and http["bodies"][0] == http["bodies"][1]


def test_an_error_mid_stream_stops_the_turn_cleanly(ws, http, monkeypatch):
    err = [b'data: {"error": {"code": "invalid_request", "message": "bad tool schema"}}\n\n']
    agent, _ = run(ws, http, monkeypatch, [err])
    assert agent.turn("hi") == "error" and agent.messages[-1]["role"] == "assistant"


def test_a_cut_off_reply_and_an_empty_one(ws, http, monkeypatch):
    agent, _ = run(ws, http, monkeypatch, [chunks({"content": "long"}, finish="length"), chunks({"content": "rest"}),
                                           chunks({"role": "assistant"}), chunks({"content": "ok"})])
    assert agent.turn("hi") == "end_turn" and agent.final_text() == "rest"  # asked to go on after the cut
    assert agent.turn("again") == "end_turn" and agent.final_text() == "ok"  # an empty reply: asked to go on too
    empty, nudge = agent.messages[-3:-1]
    assert empty["content"][0]["text"].startswith("(no content") and nudge == {"role": "user", "content": loop.SILENT}


def test_a_models_json_body_goes_with_every_request_and_cache_writes_are_priced(ws, http, monkeypatch):
    pin = {"order": ["amazon-bedrock"], "allow_fallbacks": False}  # OpenRouter: one host, no fallback to another
    cfg = {**LOCAL, "body": {"provider": pin, "max_tokens": 512},  # a field mini sets too: the entry's wins
           "prices": {"input": 1, "output": 4, "cache_read": 0.1, "cache_write": 1.25}}
    usage = {"prompt_tokens": 15_058, "completion_tokens": 20,  # as OpenRouter reported it from Bedrock, 2026-12-03
             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 15_054}}
    agent, _ = run(ws, http, monkeypatch, [chunks({"content": "one"}, usage=usage), chunks({"content": "SUMMARY: one"})],
                   cfg=cfg)
    agent.turn("hi")
    assert agent.cost == pytest.approx((4 * 1 + 15_054 * 1.25 + 20 * 4) / 1e6) and agent.last_context == 15_078
    assert agent.summarize()
    assert [(b["provider"], b["max_tokens"]) for b in http["bodies"]] == [(pin, 512)] * 2


def test_a_reasoning_only_reply_is_sent_back_whole_with_a_nudge(ws, http, monkeypatch):
    agent, _ = run(ws, http, monkeypatch, [chunks({"role": "assistant", "reasoning_content": "Planning the tests."}),
                                           chunks({"content": "Report: done."})])
    assert agent.turn("add tests and report") == "end_turn" and agent.final_text() == "Report: done."
    b0, b1 = http["bodies"]
    assert b1["messages"][:2] == b0["messages"]  # append-only
    assert b1["messages"][2:] == [{"role": "assistant", "reasoning_content": "Planning the tests.", "content": ""},  # as it came
                                  {"role": "user", "content": loop.SILENT}]
