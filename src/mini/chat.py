"""OpenAI's Chat Completions format, the one most providers and local servers speak (Gemini, Mistral, Groq, Ollama,
vLLM, llama.cpp, LM Studio), behind the same part of the Anthropic client as responses.py.

The transcript stays in Anthropic's format. A reply is one assistant message, streamed in pieces; it is put back
together and kept whole under "item" on the reply's first block, and the next request sends it back as it came:
tool calls with whatever the provider added to them (Gemini's thought signatures), reasoning fields included.
Everything else is translated: tool results become "tool" messages, the harness's notes user text, since many local
chat templates refuse a system message after the first one.
"""
import copy
import http.client
import json
import secrets
from types import SimpleNamespace

import anthropic
from anthropic.types.beta import BetaMessage

from . import responses

STOP = {"length": "max_tokens", "content_filter": "refusal"}  # finish_reason -> the loop's stop reason
GROWS = {"content", "reasoning_content", "reasoning", "arguments", "refusal", "text"}  # streamed in pieces


def parts(blocks) -> list[dict]:
    return [{"type": "text", "text": b["text"]} if b["type"] == "text" else
            {"type": "image_url", "image_url": {"url": f"data:{b['source']['media_type']};base64,{b['source']['data']}"}}
            for b in blocks if b["type"] in ("text", "image")]


def to_messages(system, messages) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if m["role"] == "assistant":
            item = next((b["item"] for b in c if "item" in b), None) if isinstance(c, list) else None
            out.append(item or {"role": "assistant", "content": c if isinstance(c, str) else  # mini's own placeholder
                                "\n".join(b["text"] for b in c if b["type"] == "text")})
            continue
        if isinstance(c, list):
            for b in c:
                if b["type"] == "tool_result":  # a tool message holds text only: images go in a user message after
                    r = b.get("content", "")
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": r if isinstance(r, str)
                                else "\n".join(x["text"] for x in r if x["type"] == "text")})
                    c = c + [x for x in ([] if isinstance(r, str) else r) if x["type"] == "image"]
        body = [{"type": "text", "text": c}] if isinstance(c, str) else parts(c)
        if body and out[-1]["role"] == "user":  # one user message, not two in a row: some templates insist
            out[-1]["content"] = out[-1]["content"] + body
        elif body:
            out.append({"role": "user", "content": body})
    for m in out:  # plain text as a string: some servers take nothing else
        if m["role"] == "user" and all(x["type"] == "text" for x in m["content"]):
            m["content"] = "\n\n".join(x["text"] for x in m["content"])
    return out


def to_body(kw) -> dict:
    system = kw["system"] if isinstance(kw["system"], str) else "\n\n".join(b["text"] for b in kw["system"])
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t["input_schema"]}}
             for t in kw.get("tools", []) if "input_schema" in t]  # no server tools: providers name search differently
    return {"model": kw["model"], "messages": to_messages(system, kw["messages"]), "max_tokens": kw["max_tokens"],
            **({"tools": tools} if tools else {}), "stream": True, "stream_options": {"include_usage": True},
            **({"reasoning_effort": kw["output_config"]["effort"]} if "output_config" in kw else {}),
            **kw.get("extra_body", {})}  # models.json's "body", as the Anthropic SDK sends it


def merge(into: dict, delta: dict) -> dict:
    """Add one streamed delta: text grows, a list's items with an index merge by it, anything else is kept as first
    sent (ids, names, a thought signature)."""
    for k, v in delta.items():
        old = into.get(k)
        if v is None:
            continue
        if isinstance(v, str) and isinstance(old, str) and k in GROWS:
            into[k] = old + v
        elif isinstance(v, dict) and isinstance(old, dict):
            merge(old, v)
        elif isinstance(v, list) and isinstance(old, list):
            for x in v:
                same = next((o for o in old if isinstance(x, dict) and "index" in x and o.get("index") == x["index"]), None)
                merge(same, x) if same is not None else old.append(copy.deepcopy(x))
        elif old is None:
            into[k] = copy.deepcopy(v)
    return into


def to_message(msg, finish, usage, model) -> BetaMessage:
    calls = msg.get("tool_calls") or []
    for c in calls:  # the index only orders the stream; a request's tool call has none
        c.pop("index", None)
        c.setdefault("type", "function")
        c.setdefault("id", f"call_{secrets.token_hex(6)}")  # its result must name it
    msg = {**msg, "role": "assistant", **({} if msg.get("content") or calls else {"content": ""})}
    blocks = []
    if isinstance(msg.get("reasoning_content") or msg.get("reasoning"), str):
        blocks.append({"type": "thinking", "signature": "", "thinking": msg.get("reasoning_content") or msg["reasoning"]})
    if msg.get("content") or msg.get("refusal"):
        blocks.append({"type": "text", "text": msg.get("content") or msg["refusal"]})
    for c in calls:
        try:
            args = json.loads(c.get("function", {}).get("arguments") or "{}")
        except ValueError:  # cut off mid-call: the loop answers it with an error
            args = {}
        blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                       "input": args if isinstance(args, dict) else {}})
    if blocks:
        blocks[0]["item"] = msg
    stop = STOP.get(finish) or ("refusal" if msg.get("refusal") else "tool_use" if calls else "end_turn")
    details = usage.get("prompt_tokens_details") or {}
    read = details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
    wrote = details.get("cache_write_tokens") or 0  # OpenRouter; prompt_tokens counts both, as OpenAI counts reads
    out = usage.get("completion_tokens") or 0  # Google leaves thinking out of it and counts it only in the total
    out += max(0, (usage.get("total_tokens") or 0) - (usage.get("prompt_tokens") or 0) - out)
    u = {"input_tokens": (usage.get("prompt_tokens") or 0) - read - wrote, "output_tokens": out,
         "cache_read_input_tokens": read, "cache_creation_input_tokens": wrote, "server_tool_use": {"web_search_requests": 0},
         "cost": usage.get("cost")}  # what the reply was billed, where the provider says (OpenRouter)
    return BetaMessage.construct(id="", type="message", role="assistant", model=model, content=blocks,
                                 stop_reason=stop, stop_sequence=None, usage=u)


class Stream(responses.Stream):
    def __enter__(self):
        self.body = to_body(self.kw)
        self.r = self.client.send(self.body)
        self.msg, self.finish, self.usage, self.model, self.done = {}, None, None, self.kw["model"], False
        return self

    def events(self):  # the rate-limit waits are responses.Stream's __iter__
        try:
            for line in self.r:
                data = line[5:].strip() if line.startswith(b"data:") else b""
                self.done = self.done or data == b"[DONE]"
                if not data or data == b"[DONE]":
                    continue
                ev = json.loads(data)
                if ev.get("error"):
                    raise responses.failed(ev["error"] if isinstance(ev["error"], dict) else {"message": ev["error"]})
                self.usage, self.model = ev.get("usage") or self.usage, ev.get("model") or self.model
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    merge(self.msg, d)
                    self.finish = ch.get("finish_reason") or self.finish
                    if isinstance(d.get("content"), str) and d["content"]:
                        yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta",
                                                                                                text=d["content"]))
                    elif isinstance(d.get("reasoning_content") or d.get("reasoning"), str):
                        yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(
                            type="thinking_delta", thinking=d.get("reasoning_content") or d["reasoning"]))
                yield SimpleNamespace(type="chunk")
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise anthropic.APIConnectionError(message=f"the stream broke: {e}", request=None) from e

    def get_final_message(self):
        finish = self.finish or (self.done and "stop")  # some servers end with [DONE] alone
        if not finish:  # neither: the stream was cut off
            return None
        usage = self.usage or {"prompt_tokens": len(json.dumps(self.body["messages"])) // 4,  # not reported: estimate
                               "completion_tokens": len(json.dumps(self.msg)) // 4}  # so compaction still happens
        return to_message(self.msg, finish, usage, self.model)


class Client(responses.Client):
    path, stream_class = "/chat/completions", Stream

    def send(self, body):
        try:
            return super().send(body)
        except RuntimeError as e:  # OpenAI's reasoning models take only the newer name for the output cap
            if "max_completion_tokens" not in str(e) or "max_tokens" not in body:
                raise
            body["max_completion_tokens"] = body.pop("max_tokens")
            return super().send(body)
