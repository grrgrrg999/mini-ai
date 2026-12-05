#!/usr/bin/env python3
"""mini-ai: a tiny command-line AI assistant powered by OpenRouter free models.

Commands:
    ask        Ask the AI a question.
    translate  Translate text between Chinese and English.
    summarize  Summarize text (pass it as an argument or pipe it in).

The API key is read from the OPENROUTER_API_KEY environment variable and
is never stored in this code. Get a free key at https://openrouter.ai/keys

Examples:
    export OPENROUTER_API_KEY="sk-or-v1-..."
    python3 mini_ai.py ask "What is the capital of France?"
    python3 mini_ai.py translate "你好，世界"
    python3 mini_ai.py translate "Hello, world" --to zh
    echo "Long text..." | python3 mini_ai.py summarize
    python3 mini_ai.py ask "Explain black holes" --model google/gemma-4-31b-it:free
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_URL = "https://github.com/grrgrrg999/mini-ai"

# Free model (no charge on OpenRouter). Override with --model.
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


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


def cmd_ask(args: argparse.Namespace) -> None:
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer in the same "
            "language as the user unless they ask for another language.",
        },
        {"role": "user", "content": args.question},
    ]
    print(chat(messages, args.model, args.max_tokens))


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
        description="A tiny command-line AI assistant (OpenRouter free models).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenRouter model id (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Max reply length in tokens (default: 1024)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask the AI a question.")
    p_ask.add_argument("question", help="The question to ask.")
    p_ask.set_defaults(func=cmd_ask)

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
    args.func(args)


if __name__ == "__main__":
    main()
