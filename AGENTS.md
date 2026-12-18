# AGENTS.md

mini is a minimal agent harness for any model that speaks Anthropic's Messages API (Claude, and others such as DeepSeek through their Anthropic-compatible endpoints) OpenAI's Responses API (GPT, Grok) or Chat Completions (Gemini, OpenRouter, most local servers), the last two through translation layers in `responses.py` and `chat.py`. GPT also runs on the user's ChatGPT plan, signed in through `chatgpt.py`. It has a tool loop, five local tools, append-only sessions, compaction, skills, MCP over stdio, subagents and `/goal`, and runs in a terminal or, through `acp.py`, in an editor over the Agent Client Protocol. It exists to be read. Keep it small.

## Rules for changing it

- **The transcript is append-only.** Never edit, reorder or delete a message once it is in `Agent.messages` or the session file. The system prompt and tool list are frozen when a session starts and replayed from the session's `meta` event on resume. Anything that changes mid-session is appended as a `{"role": "system"}` message (via `Agent.pending_system`). The API rejects replayed thinking blocks after a history edit, so a violation here is a real bug.
- **Every `tool_use` gets a `tool_result`** in the very next user message, in one message for parallel calls, with `is_error: true` for failures, denials and interrupts.
- **Append the model's blocks as returned** (`block.to_dict(exclude_none=True)`), never just the text. On a Responses model each block carries the API's own item under `"item"` (on Chat Completions, the reply's first block carries the whole assistant message), and `responses.py` and `chat.py` send it back unchanged; never rebuild it from the blocks. The one exception is `clean()` in `loop.py`, which drops a declined model's unpaired calls and thinking from before a `fallback` block, as Anthropic's fallback guide requires.
- **Size budget**. Aim for a core around 1,400 lines of code, excluding blanks, comments and docstrings. The core is `loop.py`, `tools.py`, `session.py`, `context.py` and `ext.py`; the README counts it, with the rest beside it. The front ends (`cli.py`, `acp.py`) and the adapters (`responses.py`, `chat.py`, `chatgpt.py`) are counted separately. Keep the adapters focused on translation, and `chatgpt.py` on signing in. A fourth model API format is out of scope unless the owner asks. Safety fixes come before the budget. Flag changes that would grow the core beyond the budget.
- **Dependencies** are limited to `anthropic`, `mcp`, and `agent-client-protocol`.
- Plain Python 3.12, standard library first. Comments explain why, not what.

## Layout

| File | What it owns |
|---|---|
| `src/mini/loop.py` | `Agent`: model calls, tool dispatch, subagents, compaction, `/goal`, the judge, providers, cost |
| `src/mini/tools.py` | read, write, edit, bash, find, and the approval gate |
| `src/mini/session.py` | JSONL session files, resume, listing |
| `src/mini/context.py` | the frozen system prompt (base prompt, AGENTS.md, memory index, skills) |
| `src/mini/responses.py` | OpenAI's Responses API behind the Anthropic client's interface: requests, streamed replies, usage, retries |
| `src/mini/chat.py` | Chat Completions behind the same interface, reusing `responses.py`'s client: messages, merged stream deltas, usage |
| `src/mini/chatgpt.py` | Sign in with ChatGPT: browser sign-in, the saved and refreshed tokens, sign-out, and the Responses client for `chatgpt/` models |
| `src/mini/acp.py` | ACP v1 over stdio, editor sessions and updates, permission requests, cancellation |
| `src/mini/models.json` | default models; provider families (`claude-*`, `gpt-*`, `grok-*`, `deepseek-*`; OpenRouter's by vendor, such as `z-ai/*`; local Ollama names, such as `qwen3*`) and models with their prices, windows, compaction thresholds and any request fields of the provider's own (`body`) |
| `src/mini/ext.py` | skill discovery and the MCP stdio hub |
| `src/mini/cli.py` | REPL, slash commands, headless mode |
| `tests/` | offline tests with scripted model replies, a real MCP stdio server, and an ACP SDK client over process pipes |
| `smoke-test/` | five live end-to-end tasks with pass/fail checks (`run.py`; one line per run in `results.jsonl`) |
| `benchmarks/` | published results against other harnesses, one folder per benchmark and model; data only, generated outside this repo and not read by the code, so never edit it by hand |

## Checks

```
uv run pytest -q
```

Quick live check (needs `ANTHROPIC_API_KEY`, or another model's key with its `--model`: `DEEPSEEK_API_KEY` and `deepseek-flash`, `OPENAI_API_KEY` and `gpt-6.2-sol`, `XAI_API_KEY` and `grok-4.7`; for Chat Completions, `OPENROUTER_API_KEY` with `--model google/gemini-4-hydrogen --base-url https://openrouter.ai/api/v1 --api chat --key-env OPENROUTER_API_KEY`; spends a few cents):

```
cd /some/scratch/dir && uv run --project /path/to/mini-harness mini --model claude-haiku-5-5 -p "list the files here"
```

After a change to the loop, the tools or the prompt, also run the smoke test: five real tasks, about 2 minutes and $0.60 on the default Claude model (`--harness mini-deepseek`: about 2 cents). `--model` runs it on another model (`gpt-6.2-sol`: about $0.22, `grok-4.7`: $0.30 to $0.36), and `--mini-args` passes more flags, such as a model's `--base-url`, `--api` and `--key-env`. Every task should pass; read the new lines in `smoke-test/results.jsonl`.

```
uv run python smoke-test/run.py --harness mini
```

Tests must pass before every commit. A change to the loop needs a test that asserts the append-only invariant (`assert_append_only` in `tests/test_mini.py`).
