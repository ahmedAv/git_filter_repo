"""OpenAI-compatible Chat Completions adapter for the Anthropic client.

The transcript remains in Anthropic's format. Assistant responses are reconstructed
from streamed chunks and preserved under the first content block's ``item`` field.
"""

from __future__ import annotations

import copy
import http.client
import json
import secrets
from types import SimpleNamespace
from typing import Any

import anthropic
from anthropic.types.beta import BetaMessage

from . import responses


STOP_REASONS = {"length": "max_tokens", "content_filter": "refusal"}
STREAMED_STRING_FIELDS = {
    "content",
    "reasoning_content",
    "reasoning",
    "arguments",
    "refusal",
    "text",
}


def _text_from_blocks(blocks: list[dict[str, Any]]) -> str:
    """Extract text blocks without assuming every block contains a text field."""
    return "\n".join(
        block["text"]
        for block in blocks
        if block.get("type") == "text" and isinstance(block.get("text"), str)
    )


def parts(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic text/image blocks to Chat Completions content parts."""
    converted = []

    for block in blocks:
        block_type = block.get("type")

        if block_type == "text":
            converted.append({"type": "text", "text": block["text"]})
        elif block_type == "image":
            source = block["source"]
            converted.append({
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{source['media_type']};base64,"
                        f"{source['data']}"
                    )
                },
            })

    return converted


def to_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate Anthropic messages into OpenAI Chat Completions messages."""
    output: list[dict[str, Any]] = [{"role": "system", "content": system}]

    for message in messages:
        content = message["content"]
        role = message["role"]

        if role == "assistant":
            original_item = None
            if isinstance(content, list):
                original_item = next(
                    (block["item"] for block in content if "item" in block),
                    None,
                )

            if original_item is not None:
                output.append(original_item)
            else:
                assistant_content = (
                    content if isinstance(content, str) else _text_from_blocks(content)
                )
                output.append({
                    "role": "assistant",
                    "content": assistant_content,
                })
            continue

        if isinstance(content, str):
            body = [{"type": "text", "text": content}]
        else:
            body = []
            image_blocks = []

            for block in content:
                if block.get("type") != "tool_result":
                    body.extend(parts([block]))
                    continue

                result_content = block.get("content", "")
                if isinstance(result_content, str):
                    tool_text = result_content
                else:
                    tool_text = _text_from_blocks(result_content)
                    image_blocks.extend(
                        part
                        for part in parts(result_content)
                        if part["type"] == "image_url"
                    )

                output.append({
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": tool_text,
                })

            # Tool-result images are sent as user content after tool messages.
            body.extend(image_blocks)

        if body:
            if output[-1]["role"] == "user":
                previous = output[-1]["content"]
                if isinstance(previous, str):
                    previous = [{"type": "text", "text": previous}]
                output[-1]["content"] = previous + body
            else:
                output.append({"role": "user", "content": body})

    # Some compatible servers accept plain strings more reliably than text-part arrays.
    for message in output:
        content = message.get("content")
        if (
            message["role"] == "user"
            and isinstance(content, list)
            and all(part.get("type") == "text" for part in content)
        ):
            message["content"] = "\n\n".join(part["text"] for part in content)

    return output


def to_body(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Build the Chat Completions request body."""
    system = kwargs["system"]
    if not isinstance(system, str):
        system = "\n\n".join(block["text"] for block in system)

    tools = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        }
        for tool in kwargs.get("tools", [])
        if "input_schema" in tool
    ]

    body = {
        "model": kwargs["model"],
        "messages": to_messages(system, kwargs["messages"]),
        "max_tokens": kwargs["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    if tools:
        body["tools"] = tools

    output_config = kwargs.get("output_config")
    if output_config and "effort" in output_config:
        body["reasoning_effort"] = output_config["effort"]

    # Provider-specific model configuration takes precedence, as before.
    body.update(kwargs.get("extra_body", {}))
    return body


def merge(into: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge a streamed delta into the accumulated response.

    Strings in STREAMED_STRING_FIELDS are concatenated. Indexed list entries
    are merged by index; other values retain their first received value.
    """
    for key, value in delta.items():
        if value is None:
            continue

        old_value = into.get(key)

        if (
            isinstance(value, str)
            and isinstance(old_value, str)
            and key in STREAMED_STRING_FIELDS
        ):
            into[key] = old_value + value
        elif isinstance(value, dict):
            if isinstance(old_value, dict):
                merge(old_value, value)
            elif old_value is None:
                into[key] = copy.deepcopy(value)
        elif isinstance(value, list):
            if old_value is None:
                into[key] = copy.deepcopy(value)
            elif isinstance(old_value, list):
                # Build the index once, avoiding a repeated linear scan per item.
                indexed = {
                    item["index"]: item
                    for item in old_value
                    if isinstance(item, dict) and "index" in item
                }

                for item in value:
                    if isinstance(item, dict) and "index" in item:
                        existing = indexed.get(item["index"])
                        if existing is not None:
                            merge(existing, item)
                        else:
                            cloned = copy.deepcopy(item)
                            old_value.append(cloned)
                            indexed[item["index"]] = cloned
                    else:
                        old_value.append(copy.deepcopy(item))
        elif old_value is None:
            into[key] = copy.deepcopy(value)

    return into


def to_message(
    message: dict[str, Any],
    finish: str | None,
    usage: dict[str, Any],
    model: str,
) -> BetaMessage:
    """Convert the accumulated Chat Completions response to an Anthropic message."""
    # Do not mutate the accumulated stream state while constructing the result.
    message = copy.deepcopy(message)
    calls = message.get("tool_calls") or []

    for call in calls:
        call.pop("index", None)
        call.setdefault("type", "function")
        call.setdefault("id", f"call_{secrets.token_hex(6)}")

    message["role"] = "assistant"
    if not message.get("content") and not calls:
        message.setdefault("content", "")

    blocks = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str):
        blocks.append({
            "type": "thinking",
            "signature": "",
            "thinking": reasoning,
        })

    text_content = message.get("content") or message.get("refusal")
    if text_content:
        blocks.append({"type": "text", "text": text_content})

    for call in calls:
        function = call.get("function") or {}
        raw_arguments = function.get("arguments") or "{}"

        try:
            arguments = json.loads(raw_arguments)
        except (TypeError, json.JSONDecodeError):
            # A truncated tool call is returned with empty input; the harness
            # can then report the invalid/incomplete call.
            arguments = {}

        blocks.append({
            "type": "tool_use",
            "id": call["id"],
            "name": function["name"],
            "input": arguments if isinstance(arguments, dict) else {},
        })

    if blocks:
        blocks[0]["item"] = message

    stop_reason = STOP_REASONS.get(finish) or (
        "refusal"
        if message.get("refusal")
        else "tool_use"
        if calls
        else "end_turn"
    )

    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = (
        prompt_details.get("cached_tokens")
        or usage.get("prompt_cache_hit_tokens")
        or 0
    )
    cache_write_tokens = prompt_details.get("cache_write_tokens") or 0

    prompt_tokens = usage.get("prompt_tokens") or 0
    output_tokens = usage.get("completion_tokens") or 0
    # Some providers include reasoning tokens in total_tokens but not completion_tokens.
    output_tokens += max(
        0,
        (usage.get("total_tokens") or 0) - prompt_tokens - output_tokens,
    )

    anthropic_usage = {
        "input_tokens": max(0, prompt_tokens - cached_tokens - cache_write_tokens),
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cached_tokens,
        "cache_creation_input_tokens": cache_write_tokens,
        "server_tool_use": {"web_search_requests": 0},
        "cost": usage.get("cost"),
    }

    return BetaMessage.construct(
        id="",
        type="message",
        role="assistant",
        model=model,
        content=blocks,
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=anthropic_usage,
    )


class Stream(responses.Stream):
    def __enter__(self):
        self.body = to_body(self.kw)
        self.r = self.client.send(self.body)
        self.msg = {}
        self.finish = None
        self.usage = None
        self.model = self.kw["model"]
        self.done = False
        return self

    def events(self):
        """Yield Anthropic-compatible stream events from SSE chunks."""
        try:
            for line in self.r:
                if not line.startswith(b"data:"):
                    continue

                data = line[5:].strip()
                if not data:
                    continue
                if data == b"[DONE]":
                    self.done = True
                    continue

                event = json.loads(data)
                if event.get("error"):
                    error = event["error"]
                    raise responses.failed(
                        error if isinstance(error, dict) else {"message": error}
                    )

                self.usage = event.get("usage") or self.usage
                self.model = event.get("model") or self.model

                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    merge(self.msg, delta)
                    self.finish = choice.get("finish_reason") or self.finish

                    content_delta = delta.get("content")
                    reasoning_delta = (
                        delta.get("reasoning_content") or delta.get("reasoning")
                    )

                    if isinstance(content_delta, str) and content_delta:
                        yield SimpleNamespace(
                            type="content_block_delta",
                            delta=SimpleNamespace(
                                type="text_delta",
                                text=content_delta,
                            ),
                        )
                    elif isinstance(reasoning_delta, str) and reasoning_delta:
                        yield SimpleNamespace(
                            type="content_block_delta",
                            delta=SimpleNamespace(
                                type="thinking_delta",
                                thinking=reasoning_delta,
                            ),
                        )

                yield SimpleNamespace(type="chunk")

        except (OSError, http.client.HTTPException, ValueError) as error:
            raise anthropic.APIConnectionError(
                message=f"the stream broke: {error}",
                request=None,
            ) from error

    def get_final_message(self):
        finish = self.finish or ("stop" if self.done else None)
        if not finish:
            return None

        usage = self.usage
        if not usage:
            # Fallback estimates keep downstream context-compaction logic working.
            usage = {
                "prompt_tokens": len(json.dumps(self.body["messages"])) // 4,
                "completion_tokens": len(json.dumps(self.msg)) // 4,
            }

        return to_message(self.msg, finish, usage, self.model)


class Client(responses.Client):
    path = "/chat/completions"
    stream_class = Stream

    def send(self, body):
        try:
            return super().send(body)
        except RuntimeError as error:
            # Some reasoning models require max_completion_tokens instead.
            if (
                "max_completion_tokens" not in str(error)
                or "max_tokens" not in body
            ):
                raise

            retry_body = dict(body)
            retry_body["max_completion_tokens"] = retry_body.pop("max_tokens")
            return super().send(retry_body)
