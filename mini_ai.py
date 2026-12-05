#!/usr/bin/env python3
"""mini-ai: a tiny command-line AI assistant powered by OpenRouter free models.

Commands:
    ask        Ask the AI a question.
    chat       Hold a multi-turn conversation in your terminal.
    translate  Translate text between Chinese and English.
    summarize  Summarize text (pass it as an argument or pipe it in).

Settings can come from an optional JSON config file instead of being typed on
every run. The file holds the same settings as the flags — "model",
"max_tokens" and the chat history budget "max_history_tokens" — and lives at
$XDG_CONFIG_HOME/mini-ai/config.json (default ~/.config/mini-ai/config.json)
unless --config says otherwise:

    {"model": "google/gemma-4-31b-it:free", "max_history_tokens": 60000}

Flags override the file, which overrides the built-in defaults. Run
`python3 mini_ai.py --show-config` to see what is in effect.

The API key is read from the OPENROUTER_API_KEY environment variable and
is never stored in this code or in the config file. Get a free key at
https://openrouter.ai/keys

Examples:
    export OPENROUTER_API_KEY="sk-or-v1-..."
    python3 mini_ai.py ask "What is the capital of France?"
    python3 mini_ai.py chat
    python3 mini_ai.py translate "你好，世界"
    python3 mini_ai.py translate "Hello, world" --to zh
    echo "Long text..." | python3 mini_ai.py summarize
    python3 mini_ai.py ask "Explain black holes" --model google/gemma-4-31b-it:free
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_URL = "https://github.com/grrgrrg999/mini-ai"

# Free model (no charge on OpenRouter). Override with --model or the config file.
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer in the same language as the user "
    "unless they ask for another language."
)
CONFIG_KEYS = ("model", "max_tokens", "max_history_tokens")
CHAT_HELP = "/reset forget the conversation so far, /exit or /quit to leave, /help this list"

# Chat history is trimmed to roughly this many tokens before every request, so
# a long conversation cannot grow past the model's context window. 24k leaves
# room for the reply in a 32k-context model; raise it for larger windows.
HISTORY_TOKEN_BUDGET = 24_000

# Phrases OpenRouter/upstream providers use when the context window is exceeded.
CONTEXT_ERROR_HINTS = (
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "prompt is too long",
    "input is too long",
)


class ContextTooLarge(Exception):
    """The request was longer than the model's context window."""


def fail(message: str) -> None:
    """Print an error and exit with the same status as a bad argument."""
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def get_api_key() -> str:
    """Read the OpenRouter API key from the environment."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        print(
            "error: OPENROUTER_API_KEY is not set.\n"
            "Get a free key at https://openrouter.ai/keys then run:\n"
            "  export OPENROUTER_API_KEY=\"sk-or-v1-...\"",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return key


def default_config_path() -> pathlib.Path:
    """$XDG_CONFIG_HOME/mini-ai/config.json, else ~/.config/mini-ai/config.json."""
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = pathlib.Path(base).expanduser() if base else pathlib.Path.home() / ".config"
    return root / "mini-ai" / "config.json"


def load_config(path: pathlib.Path) -> dict:
    """Read the optional config file; a missing file means no overrides."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        fail(f"cannot read config file {path}: {exc}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        fail(f"config file {path} is not valid JSON: {exc}")
    if not isinstance(data, dict):
        fail(f"config file {path} must contain a JSON object")

    model = data.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        fail(f'config file {path}: "model" must be a non-empty string')
    for key in ("max_tokens", "max_history_tokens"):
        value = data.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            fail(f'config file {path}: "{key}" must be a positive integer')
    for key in data:
        if key not in CONFIG_KEYS:
            print(f"warning: ignoring unknown key {key!r} in {path}", file=sys.stderr)

    config = {}
    if model is not None:
        config["model"] = model.strip()
    for key in ("max_tokens", "max_history_tokens"):
        if data.get(key) is not None:
            config[key] = data[key]
    return config


def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 ASCII characters or ~1 CJK character per token."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return ascii_chars // 4 + (len(text) - ascii_chars)


def trim_history(messages: list[dict], budget: int = HISTORY_TOKEN_BUDGET) -> int:
    """Drop the oldest turns until the history fits the budget.

    The system prompt and the newest turn are always kept. Returns how many
    messages were dropped.
    """
    total = sum(estimate_tokens(message["content"]) for message in messages)
    dropped = 0
    while len(messages) > 2 and total > budget:
        total -= estimate_tokens(messages[1]["content"])
        del messages[1]  # oldest user message
        dropped += 1
        if len(messages) > 2 and messages[1]["role"] == "assistant":
            total -= estimate_tokens(messages[1]["content"])
            del messages[1]  # its reply
            dropped += 1
    return dropped


def chat(messages: list[dict], model: str, max_tokens: int) -> str:
    """Send one chat-completions request to OpenRouter and return the reply."""
    body = json.dumps(
        {"model": model, "messages": messages, "max_tokens": max_tokens}
    ).encode("utf-8")
    req = urllib.request.Request(API_URL, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {get_api_key()}")
    req.add_header("Content-Type", "application/json")
    req.add_header("HTTP-Referer", APP_URL)
    req.add_header("X-Title", "mini-ai")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read().decode("utf-8", errors="replace"))
            detail = (detail.get("error") or {}).get("message", "") or str(detail)
        except Exception:
            pass
        if exc.code in (400, 413, 422) and any(
            hint in detail.lower() for hint in CONTEXT_ERROR_HINTS
        ):
            raise ContextTooLarge(detail) from None
        if exc.code == 401:
            print(
                "error: OpenRouter rejected the API key (401). "
                "Check OPENROUTER_API_KEY.",
                file=sys.stderr,
            )
        elif exc.code == 429:
            print(
                "error: rate limited (429). Wait a bit, or try another free "
                "model with --model, e.g. baidu/ernie-5.5-flash-preview:free.",
                file=sys.stderr,
            )
        else:
            print(f"error: OpenRouter returned HTTP {exc.code}. {detail}", file=sys.stderr)
        raise SystemExit(1)
    except urllib.error.URLError as exc:
        print(f"error: network problem reaching OpenRouter: {exc}", file=sys.stderr)
        raise SystemExit(1)
    try:
        return payload["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        print(f"error: unexpected reply from OpenRouter: {payload}", file=sys.stderr)
        raise SystemExit(1)


def is_chinese(text: str) -> bool:
    """True if the text contains any CJK character."""
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def chat_turn(
    messages: list[dict], model: str, max_tokens: int, budget: int
) -> tuple[str, int]:
    """Send the conversation; if the model's real context window is smaller
    than our budget, drop the older turns and retry once.

    Returns the reply and the history budget to use for the rest of the
    session: the model's own limit was measured, so later turns are trimmed up
    front instead of being rejected again.
    """
    try:
        return chat(messages, model, max_tokens), budget
    except ContextTooLarge:
        if len(messages) <= 2:
            raise
        del messages[1:-1]  # keep the system prompt and the current turn
        reply = chat(messages, model, max_tokens)
        effective = sum(estimate_tokens(message["content"]) for message in messages)
        print(
            "(model's context is smaller than expected; dropped the older turns "
            f"and keeping history under ~{effective} tokens from now on)",
            file=sys.stderr,
        )
        return reply, effective


def cmd_ask(args: argparse.Namespace) -> None:
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": args.question},
    ]
    print(chat(messages, args.model, args.max_tokens))


def cmd_chat(args: argparse.Namespace) -> None:
    """Interactive conversation; the message history is kept for the session."""
    messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    budget = args.max_history_tokens
    interactive = sys.stdin.isatty()
    if interactive:
        print("mini-ai chat — /help for commands, /exit to quit.", file=sys.stderr)
    while True:
        try:
            line = input("you> ") if interactive else sys.stdin.readline()
        except (EOFError, KeyboardInterrupt):
            if interactive:
                print(file=sys.stderr)
            break
        if not interactive and not line:  # EOF on a pipe
            break
        line = line.strip()
        if not line:
            continue

        if line.startswith("/"):
            name = line[1:].strip().lower()
            if name in ("exit", "quit"):
                break
            if name == "reset":
                del messages[1:]  # keep the system prompt only
                print("(history cleared)", file=sys.stderr)
            elif name == "help":
                print(CHAT_HELP, file=sys.stderr)
            else:
                print(f"unknown command /{name} — try /help", file=sys.stderr)
            continue

        messages.append({"role": "user", "content": line})
        dropped = trim_history(messages, budget)
        if dropped:
            print(
                f"(trimmed {dropped} old messages so the chat fits the context)",
                file=sys.stderr,
            )
        try:
            reply, budget = chat_turn(messages, args.model, args.max_tokens, budget)
        except ContextTooLarge:
            messages.pop()  # a failed turn is not part of the history
            if not interactive:
                raise
            print(
                "error: this turn is too long for the model's context window. "
                "Shorten it, or /reset and start over.",
                file=sys.stderr,
            )
            continue
        except SystemExit:
            messages.pop()  # a failed turn is not part of the history
            if not interactive:
                raise
            print("(turn failed; conversation unchanged)", file=sys.stderr)
            continue
        messages.append({"role": "assistant", "content": reply})
        print(f"ai> {reply}")


def cmd_translate(args: argparse.Namespace) -> None:
    text = args.text
    target = args.to
    if target == "auto":
        target = "en" if is_chinese(text) else "zh"
    if target == "en":
        instruction = (
            "Translate the following Chinese text into natural, fluent English. "
            "Return only the translation, no explanation."
        )
    else:
        instruction = (
            "Translate the following English text into natural, fluent "
            "Simplified Chinese. Return only the translation, no explanation."
        )
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": text},
    ]
    print(chat(messages, args.model, args.max_tokens))


def cmd_summarize(args: argparse.Namespace) -> None:
    text = args.text
    if not text:
        if sys.stdin.isatty():
            print(
                "error: nothing to summarize. Pass text as an argument or "
                "pipe it in, e.g. echo \"...\" | python3 mini_ai.py summarize",
                file=sys.stderr,
            )
            raise SystemExit(2)
        text = sys.stdin.read()
    if not text.strip():
        print("error: nothing to summarize (empty input).", file=sys.stderr)
        raise SystemExit(2)
    messages = [
        {
            "role": "system",
            "content": "Summarize the following text concisely in a few "
            "bullet points. Reply in the same language as the text.",
        },
        {"role": "user", "content": text},
    ]
    print(chat(messages, args.model, args.max_tokens))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mini_ai.py",
        description="A tiny command-line AI assistant (OpenRouter free models). "
        "Options must come before the command.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"OpenRouter model id (default: from config file, else {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=f"Max reply length in tokens (default: from config file, else {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--max-history-tokens",
        type=int,
        default=None,
        help="Chat history budget in tokens before the oldest turns are dropped "
        f"(default: from config file, else {HISTORY_TOKEN_BUDGET})",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Config file to read (default: $XDG_CONFIG_HOME/mini-ai/config.json).",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the settings in effect and exit (no API call).",
    )
    sub = parser.add_subparsers(dest="command", metavar="command")

    p_ask = sub.add_parser("ask", help="Ask the AI a question.")
    p_ask.add_argument("question", help="The question to ask.")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Hold a multi-turn conversation.")
    p_chat.set_defaults(func=cmd_chat)

    p_tr = sub.add_parser("translate", help="Translate Chinese <-> English.")
    p_tr.add_argument("text", help="Text to translate.")
    p_tr.add_argument(
        "--to",
        choices=["auto", "en", "zh"],
        default="auto",
        help="Target language: auto (default), en, or zh.",
    )
    p_tr.set_defaults(func=cmd_translate)

    p_sum = sub.add_parser("summarize", help="Summarize text.")
    p_sum.add_argument(
        "text",
        nargs="?",
        default="",
        help="Text to summarize (or pipe it in via stdin).",
    )
    p_sum.set_defaults(func=cmd_summarize)

    args = parser.parse_args(argv)

    config_path = (
        pathlib.Path(args.config).expanduser() if args.config else default_config_path()
    )
    if args.config and not config_path.exists():
        fail(f"config file {config_path} does not exist")
    file_config = load_config(config_path)

    model = (
        args.model if args.model is not None else file_config.get("model", DEFAULT_MODEL)
    )
    max_tokens = (
        args.max_tokens
        if args.max_tokens is not None
        else file_config.get("max_tokens", DEFAULT_MAX_TOKENS)
    )
    max_history_tokens = (
        args.max_history_tokens
        if args.max_history_tokens is not None
        else file_config.get("max_history_tokens", HISTORY_TOKEN_BUDGET)
    )
    if max_tokens <= 0:
        parser.error("--max-tokens must be a positive integer")
    if max_history_tokens <= 0:
        parser.error("--max-history-tokens must be a positive integer")

    if args.show_config:
        state = "loaded" if config_path.exists() else "not found"
        print(f"config file: {config_path} ({state})")
        print(f"model: {model}")
        print(f"max_tokens: {max_tokens}")
        print(f"max_history_tokens: {max_history_tokens}")
        return

    if not args.command:
        parser.error(
            "no command given: choose ask, chat, translate or summarize "
            "(--show-config prints the settings)"
        )
    args.model = model
    args.max_tokens = max_tokens
    args.max_history_tokens = max_history_tokens
    try:
        args.func(args)
    except ContextTooLarge as exc:
        detail = f": {exc}" if str(exc) else ""
        fail(f"input is longer than the model's context window{detail}")


if __name__ == "__main__":
    main()
