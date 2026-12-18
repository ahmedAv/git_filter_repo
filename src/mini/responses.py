"""OpenAI's Responses API behind the part of the Anthropic client the loop uses, for GPT models, Grok and others.

The transcript stays in Anthropic's format. Each item the API returns becomes one block that also keeps the item
itself under "item", and the next request sends that item back exactly as returned: encrypted reasoning, the
message's phase, ids. That is how OpenAI's guide says to keep reasoning without stored responses (store: false).
Blocks mini wrote itself (placeholders, summaries) and user turns are translated.
"""
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import anthropic
from anthropic.types.beta import BetaMessage

STOP = {"max_output_tokens": "max_tokens", "content_filter": "refusal"}  # why an incomplete response ended


def parts(blocks) -> list[dict]:
    """Text and images as input content."""
    return [{"type": "input_text", "text": b["text"]} if b["type"] == "text" else
            {"type": "input_image", "image_url": f"data:{b['source']['media_type']};base64,{b['source']['data']}"}
            for b in blocks if b["type"] in ("text", "image")]


def to_input(messages) -> list[dict]:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):  # the user's words, a harness note (role system), a summary
            out.append({"role": m["role"], "content": c})
        elif m["role"] == "assistant":
            out += [b["item"] if "item" in b else {"role": "assistant", "content": b["text"]}
                    for b in c if "item" in b or b["type"] == "text"]  # no item: mini's own placeholder
        else:
            for b in c:
                if b["type"] == "tool_result":
                    r = b.get("content", "")
                    out.append({"type": "function_call_output", "call_id": b["tool_use_id"],
                                "output": r if isinstance(r, str) else parts(r)})
            if rest := parts(c):  # text after the results, such as a note on a cut-off reply
                out.append({"role": m["role"], "content": rest})
    return out


def strict_schema(schema, nullable=False) -> dict:
    schema = dict(schema)
    kind = schema["type"]
    kinds = [kind] if isinstance(kind, str) else kind
    if "object" in kinds:
        props, required = schema.get("properties", {}), schema.get("required", [])
        schema["properties"] = {name: strict_schema(prop, name not in required) for name, prop in props.items()}
        schema["required"], schema["additionalProperties"] = list(props), False
    if "array" in kinds:
        schema["items"] = strict_schema(schema["items"])
    if nullable:
        if "null" not in kinds:
            schema["type"] = [*kinds, "null"]
        if "enum" in schema and None not in schema["enum"]:
            schema["enum"] = [*schema["enum"], None]
    return schema


def to_tool(t, strict_tools=False) -> dict:
    if t.get("type", "").startswith("web_search"):
        return {"type": "web_search"}
    strict = strict_tools and t.get("strict") is True
    params = t["input_schema"]
    return {"type": "function", "name": t["name"], "description": t.get("description", ""),
            "parameters": strict_schema(params) if strict else params, "strict": strict}


def to_body(kw, summaries=True, strict_tools=False) -> dict:
    system = kw["system"] if isinstance(kw["system"], str) else "\n\n".join(b["text"] for b in kw["system"])
    reasoning = {**({"summary": "auto"} if summaries else {}),
                 **({"effort": kw["output_config"]["effort"]} if "output_config" in kw else {})}
    return {"model": kw["model"], "instructions": system, "input": to_input(kw["messages"]),
            "tools": [to_tool(t, strict_tools) for t in kw.get("tools", [])], "max_output_tokens": kw["max_tokens"],
            "reasoning": reasoning, "include": ["reasoning.encrypted_content"], "store": False, "stream": True,
            **kw.get("extra_body", {})}  # models.json's "body", as the Anthropic SDK sends it


def to_message(r, model, strict_names=()) -> BetaMessage:
    blocks = []
    for it in r.get("output") or []:
        if it.get("type") == "message":
            text = "".join(p.get("text") or p.get("refusal") or "" for p in it.get("content") or [])
            blocks.append({"type": "text", "text": text, "item": it})
        elif it.get("type") == "function_call":
            try:
                args = json.loads(it.get("arguments") or "{}")
            except ValueError:  # cut off mid-call: the loop answers it with an error
                args = {}
            if not isinstance(args, dict):
                args = {}
            if it["name"] in strict_names:
                args = {k: v for k, v in args.items() if v is not None}
            blocks.append({"type": "tool_use", "id": it["call_id"], "name": it["name"], "item": it, "input": args})
        else:  # reasoning, a web search, anything else: opaque to mini, kept to send back
            blocks.append({"type": "thinking", "signature": "", "item": it,
                           "thinking": "\n\n".join(s.get("text", "") for s in it.get("summary") or [])})
    refused = any(p.get("type") == "refusal" for b in blocks if b["type"] == "text" for p in b["item"].get("content") or [])
    if r.get("status") == "incomplete":  # an unknown reason is still unfinished: never a summary or a final answer
        stop = STOP.get((r.get("incomplete_details") or {}).get("reason"), "max_tokens")
    else:
        stop = "refusal" if refused else "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    u = r.get("usage") or {}
    billed = ((r.get("tool_usage") or {}).get("web_search") or {}).get(  # OpenAI: searches, not page opens
        "num_requests", (u.get("server_side_tool_usage_details") or {}).get("web_search_calls"))  # xAI
    cached = u.get("input_tokens_details") or {}
    read, wrote = cached.get("cached_tokens") or 0, cached.get("cache_write_tokens") or 0
    usage = {"input_tokens": (u.get("input_tokens") or 0) - read - wrote,  # OpenAI counts cached tokens in input
             "output_tokens": u.get("output_tokens") or 0, "cache_read_input_tokens": read,
             "cache_creation_input_tokens": wrote, "server_tool_use": {"web_search_requests": billed if billed is not None
                 else sum(b["item"].get("type") == "web_search_call" for b in blocks)}, "cost": u.get("cost")}  # OpenRouter
    # construct, not validate: the blocks carry the extra "item", and usage lacks Claude-only fields
    return BetaMessage.construct(id=r.get("id", ""), type="message", role="assistant", model=r.get("model") or model,
                                 content=blocks, stop_reason=stop, stop_sequence=None, usage=usage)


UNAVAILABLE = ("subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable")  # ChatGPT plans: retry


class Limited(Exception):
    """A rate limit that came inside a 200 stream, as OpenAI's does at its tokens-a-minute cap."""


def failed(error) -> Exception:
    """A response that failed mid-stream: a busy or failing server is worth another try, anything else isn't."""
    code, msg = str(error.get("code") or error.get("type") or ""), f"{error.get('code')}: {error.get('message')}"
    if "rate_limit" in code:
        return Limited(msg)
    if any(w in code for w in ("server", "rate", "overload", "timeout")) or code in UNAVAILABLE:
        return anthropic.APIConnectionError(message=msg, request=None)
    return RuntimeError(msg)


class Stream:
    response = SimpleNamespace(request=None)  # what the loop's error for a cut-off stream needs

    def __init__(self, client, kw):
        self.client, self.kw, self.final = client, kw, None

    def __enter__(self):
        body = to_body(self.kw, self.client.summaries, self.client.strict_tools)
        self.strict_names = {t["name"] for t in (body.get("tools") or [])
                             if t.get("type") == "function" and t.get("strict") is True}
        self.r = self.client.send(body)
        return self

    def __exit__(self, *exc):
        self.r.close()
        return False

    def __iter__(self):
        """A rate limit inside the stream gets the five minutes an HTTP 429 gets, as long as its message asks ("try
        again in 2.517s"), then the same request goes again: the loop's 2, 4 and 8 s ended one of four sessions that
        held one OpenAI key at its cap. After five minutes it gives up, without the loop's tries on top."""
        waited = 0.0
        while True:
            try:
                yield from self.events()
                return
            except Limited as e:
                if waited >= 300:
                    raise RuntimeError(str(e)) from None
                said = re.search(r"try again in ((?:[\d.]+(?:ms|h|m|s))+)", str(e))
                wait = min(max(seconds(said[1]), 1), 60) if said else 5
                print(f"! rate-limited by {self.client.base_url}; waiting {wait:.0f}s", file=sys.stderr, flush=True)
                time.sleep(wait)
                waited += wait
                self.r.close()
                self.__enter__()  # sends it again

    def events(self):
        """Server-sent events, mapped to the two deltas the loop shows. Every event is yielded, so the loop knows
        the stream started even when a reply has no text."""
        self.items = []  # each finished item as it came: a ChatGPT plan's final response leaves the list out
        try:
            for line in self.r:
                data = line[5:].strip() if line.startswith(b"data:") else b""
                if not data or data == b"[DONE]":
                    continue
                ev = json.loads(data)
                t = ev.get("type", "")
                if t in ("response.output_text.delta", "response.refusal.delta"):  # a refusal is shown as it comes
                    yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=ev["delta"]))
                elif t == "response.reasoning_summary_text.delta":
                    yield SimpleNamespace(type="content_block_delta",
                                          delta=SimpleNamespace(type="thinking_delta", thinking=ev["delta"]))
                elif t in ("response.failed", "error"):
                    raise failed((ev.get("response") or {}).get("error") or ev.get("error") or ev)
                else:
                    if t == "response.output_item.done":
                        self.items.append(ev)
                    if t in ("response.completed", "response.incomplete"):
                        self.final = ev["response"]
                    yield SimpleNamespace(type=t)
        except (OSError, http.client.HTTPException, ValueError) as e:  # broke, or ended inside an event: try again
            raise anthropic.APIConnectionError(message=f"the stream broke: {e}", request=None) from e

    def get_final_message(self):
        if self.final and not self.final.get("output"):
            self.final["output"] = [e["item"] for e in sorted(self.items, key=lambda e: e["output_index"])]
        return self.final and to_message(self.final, self.kw["model"], self.strict_names)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # never follow one: the key would go along to whatever host it names
        return None


opener = urllib.request.build_opener(NoRedirect)


class Client:
    """Stands in for anthropic.Anthropic: the loop calls client.beta.messages.stream() and .create()."""
    path, stream_class = "/responses", Stream

    def __init__(self, base_url, api_key=None):  # no key: a local server that needs none
        self.base_url, self.api_key = base_url.rstrip("/"), api_key
        self.strict_tools = self.base_url == "https://api.openai.com/v1"
        self.summaries = True  # reasoning summaries; OpenAI refuses them to an organization it hasn't verified
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **kw):
        return self.stream_class(self, kw)

    def create(self, **kw):
        with self.stream(**kw) as s:
            for _ in s:
                pass
            msg = s.get_final_message()
        if not msg:
            raise anthropic.APIConnectionError(message="the stream ended before the response was complete", request=None)
        return msg

    def headers(self, body) -> dict:  # what a route needs besides the key
        return {}

    def send(self, body):
        """Like the Anthropic SDK, try twice more when the server is failing, 2 and 8 s apart, then give up. A rate
        limit gets five minutes, since a per-minute limit clears within the minute (8 sessions on one OpenAI key
        passed its 4M tokens a minute in 2 minutes, and 2 + 8 s ended 3 of the 4 mini ones). Out of credit is a 429
        too, and so is a ChatGPT plan's usage limit: waiting fixes neither."""
        tries, waited = 0, 0.0
        while True:
            req = urllib.request.Request(self.base_url + self.path, json.dumps(body).encode(), {
                "Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
                **self.headers(body)})
            try:
                return opener.open(req, timeout=600)
            except urllib.error.HTTPError as e:  # before OSError: it is one
                detail = e.read().decode(errors="replace")[:2000]
                if e.code == 400 and "summar" in detail.lower() and body.get("reasoning", {}).pop("summary", None):
                    self.summaries = False  # this request and the rest go without; the reasoning itself still returns
                    return self.send(body)  # with the retries it had: the summary can be dropped only once
                limited = e.code == 429 and not any(w in detail for w in ("insufficient_quota", "subscription_sharing_usage_limit_exceeded"))
                if not (limited and waited < 300 or e.code >= 500 and tries < 2):
                    raise RuntimeError(f"HTTP {e.code} from {self.base_url}: {detail}") from None
                wait = min(told(e.headers) or (2 ** (tries + 1) if limited else (2, 8)[tries]), 60)
                if limited:
                    print(f"! rate-limited by {self.base_url}; waiting {wait:.0f}s", file=sys.stderr, flush=True)
            except (OSError, http.client.HTTPException) as e:
                if tries >= 2:
                    raise anthropic.APIConnectionError(message=f"{type(e).__name__}: {e}", request=None) from e
                wait = (2, 8)[tries]
            tries, waited = tries + 1, waited + wait
            time.sleep(wait)


def told(headers) -> float:
    """Seconds the server asks us to wait: retry-after, else OpenAI's x-ratelimit-reset-* ("1m30s", "6ms"); at
    least 1, so a reset a few milliseconds away doesn't send the retry at once. 0: it didn't say."""
    after = headers.get("retry-after") or ""
    if after.replace(".", "", 1).isdigit():
        return max(float(after), 1)
    resets = [seconds(headers.get(h)) for h in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests")]
    return max(max(resets), 1) if max(resets) else 0


def seconds(text) -> float:
    """OpenAI's durations: "1m30s", "6ms", "2.517s"."""
    unit = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * unit[u] for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text or ""))
