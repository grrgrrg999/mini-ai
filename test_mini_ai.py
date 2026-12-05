#!/usr/bin/env python3
"""Tests for mini_ai.py.

They never touch OpenRouter: every request goes to a local stub server that
records the payloads it receives and can pretend to be a model with a smaller
context window. Run with:

    python3 -m unittest
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import mini_ai

CONTEXT_ERROR = (
    "This endpoint's maximum context length is 8192 tokens. "
    "However, you requested about 90000 tokens."
)
SYSTEM_TOKENS = mini_ai.estimate_tokens(mini_ai.DEFAULT_SYSTEM_PROMPT)


def total_tokens(messages: list[dict]) -> int:
    return sum(mini_ai.estimate_tokens(message["content"]) for message in messages)


class _StubHandler(BaseHTTPRequestHandler):
    """Answers like OpenRouter, driven by state the test sets on the server."""

    def do_POST(self) -> None:
        stub = self.server.stub  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length).decode("utf-8"))
        stub.requests.append(request)

        if stub.error is not None:
            status, message = stub.error
            self._reply(status, {"error": {"message": message}})
            return

        messages = request["messages"]
        too_long = total_tokens(messages) > stub.limit_tokens
        rejected = any(text in messages[-1]["content"] for text in stub.reject_contents)
        if too_long or rejected:
            self._reply(400, {"error": {"message": CONTEXT_ERROR}})
        else:
            self._reply(
                200,
                {"choices": [{"message": {"role": "assistant", "content": stub.reply}}]},
            )

    def _reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


class StubOpenRouter:
    """A local HTTP server that records requests and replies like a chat API."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        # Requests whose estimated size is above this are rejected as too long.
        self.limit_tokens = 10**9
        # Requests whose last message contains one of these are rejected too.
        self.reject_contents: tuple[str, ...] = ()
        # Set to (status, message) to make every request fail that way.
        self.error: tuple[int, str] | None = None
        self.reply = "ok"
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        self._server.stub = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/v1/chat/completions"

    def start(self) -> "StubOpenRouter":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def reset(self) -> None:
        self.requests.clear()
        self.limit_tokens = 10**9
        self.reject_contents = ()
        self.error = None
        self.reply = "ok"


class StubTestCase(unittest.TestCase):
    """Shares one stub server and points the client at it."""

    stub: StubOpenRouter

    @classmethod
    def setUpClass(cls) -> None:
        cls.stub = StubOpenRouter().start()
        cls._api_patch = mock.patch.object(mini_ai, "API_URL", cls.stub.url)
        cls._api_patch.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._api_patch.stop()
        cls.stub.stop()

    def setUp(self) -> None:
        self.stub.reset()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # An empty config location, so a real ~/.config file cannot interfere.
        env = mock.patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-key",
                "XDG_CONFIG_HOME": os.path.join(tmp.name, "xdg"),
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def run_main(self, args: list[str], stdin_text: str = "", interactive: bool = False):
        """Run the CLI with fake stdin/stdout and return (stdout, stderr, code)."""

        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        out, err = io.StringIO(), io.StringIO()
        stdin = _FakeTTY(stdin_text) if interactive else io.StringIO(stdin_text)
        code = 0
        with mock.patch("sys.stdin", stdin), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            try:
                mini_ai.main(args)
            except SystemExit as exc:
                code = exc.code or 0
        return out.getvalue(), err.getvalue(), code

    def run_chat(self, stdin_text: str, *args: str, interactive: bool = False):
        return self.run_main([*args, "chat"], stdin_text, interactive=interactive)

    def request_sizes(self) -> list[int]:
        return [len(request["messages"]) for request in self.stub.requests]


class TestEstimateTokens(unittest.TestCase):
    def test_empty_text_has_no_tokens(self) -> None:
        self.assertEqual(mini_ai.estimate_tokens(""), 0)

    def test_four_ascii_characters_per_token(self) -> None:
        self.assertEqual(mini_ai.estimate_tokens("abcd" * 100), 100)

    def test_partial_ascii_word_rounds_down(self) -> None:
        self.assertEqual(mini_ai.estimate_tokens("abc"), 0)

    def test_each_cjk_character_counts_as_a_token(self) -> None:
        self.assertEqual(mini_ai.estimate_tokens("你好世界"), 4)

    def test_mixed_text_adds_both_estimates(self) -> None:
        self.assertEqual(mini_ai.estimate_tokens("你好abcd"), 3)

    def test_non_ascii_symbols_count_like_cjk(self) -> None:
        self.assertEqual(mini_ai.estimate_tokens("😀😀"), 2)


class TestTrimHistory(unittest.TestCase):
    """Retention rules: oldest exchanges go first, system and current turn stay."""

    def build(self, pairs: int, user_chars: int = 4000) -> list[dict]:
        messages = [{"role": "system", "content": "sys"}]
        for index in range(pairs):
            messages.append(
                {"role": "user", "content": f"turn{index} " + "x" * user_chars}
            )
            messages.append({"role": "assistant", "content": "ok"})
        messages.append({"role": "user", "content": "current " + "x" * user_chars})
        return messages

    def test_under_budget_is_untouched(self) -> None:
        messages = self.build(2)
        before = list(messages)
        self.assertEqual(mini_ai.trim_history(messages, budget=total_tokens(messages)), 0)
        self.assertEqual(messages, before)

    def test_result_fits_the_budget(self) -> None:
        messages = self.build(5)
        mini_ai.trim_history(messages, budget=2000)
        self.assertLessEqual(total_tokens(messages), 2000)

    def test_system_prompt_and_current_turn_are_kept(self) -> None:
        messages = self.build(5)
        current = messages[-1]["content"]
        mini_ai.trim_history(messages, budget=1)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], "sys")
        self.assertEqual(messages[-1]["content"], current)

    def test_oldest_turns_go_first(self) -> None:
        messages = self.build(5)
        original_users = [m["content"] for m in messages if m["role"] == "user"]
        current = messages[-1]["content"]
        mini_ai.trim_history(messages, budget=3000)
        kept = [m["content"] for m in messages if m["role"] == "user"]
        self.assertEqual(kept[-1], current)
        # What survives is a clean suffix of the turns: no holes in the middle.
        self.assertEqual(kept, original_users[-len(kept):])
        self.assertLess(len(kept), len(original_users))

    def test_whole_exchanges_are_dropped(self) -> None:
        messages = self.build(5)
        dropped = mini_ai.trim_history(messages, budget=2000)
        self.assertGreater(dropped, 0)
        self.assertEqual(dropped % 2, 0)
        self.assertEqual(
            [m["role"] for m in messages],
            ["system"] + ["user", "assistant"] * ((len(messages) - 2) // 2) + ["user"],
        )

    def test_an_exchange_is_kept_when_it_still_fits(self) -> None:
        messages = self.build(5)
        exchange = total_tokens(messages[1:3])
        budget = exchange * 2 + total_tokens(messages[-1:]) + 1
        mini_ai.trim_history(messages, budget=budget)
        self.assertGreater(len(messages), 3)  # more than system + current turn
        self.assertLessEqual(total_tokens(messages), budget)

    def test_history_of_one_turn_is_never_trimmed(self) -> None:
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        self.assertEqual(mini_ai.trim_history(messages, budget=1), 0)
        self.assertEqual(len(messages), 2)


class TestSettingsPrecedence(unittest.TestCase):
    """Config file and flags: flags win, then the file, then the defaults."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        env = mock.patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "",
                "XDG_CONFIG_HOME": os.path.join(self.tmp, "empty-xdg"),
                "HOME": self.tmp,
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def show_config(self, *args: str) -> tuple[dict, str, int]:
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                mini_ai.main(["--show-config", *args])
            except SystemExit as exc:
                code = exc.code or 0
        settings = {}
        for line in out.getvalue().splitlines():
            if ": " in line:
                key, value = line.split(": ", 1)
                settings[key] = value
        return settings, err.getvalue(), code

    def write_config(self, content) -> str:
        path = os.path.join(self.tmp, "config.json")
        text = content if isinstance(content, str) else json.dumps(content)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_defaults_without_a_config_file(self) -> None:
        settings, _, code = self.show_config()
        self.assertEqual(code, 0)
        self.assertEqual(settings["model"], mini_ai.DEFAULT_MODEL)
        self.assertEqual(settings["max_tokens"], str(mini_ai.DEFAULT_MAX_TOKENS))
        self.assertEqual(settings["max_history_tokens"], str(mini_ai.HISTORY_TOKEN_BUDGET))
        self.assertIn("not found", settings["config file"])

    def test_config_file_sets_all_three_values(self) -> None:
        path = self.write_config(
            {"model": "cfg/model:free", "max_tokens": 77, "max_history_tokens": 50000}
        )
        settings, _, code = self.show_config("--config", path)
        self.assertEqual(code, 0)
        self.assertEqual(settings["model"], "cfg/model:free")
        self.assertEqual(settings["max_tokens"], "77")
        self.assertEqual(settings["max_history_tokens"], "50000")
        self.assertIn("loaded", settings["config file"])

    def test_flags_override_the_config_file(self) -> None:
        path = self.write_config(
            {"model": "cfg/model:free", "max_tokens": 77, "max_history_tokens": 50000}
        )
        settings, _, code = self.show_config(
            "--config",
            path,
            "--model",
            "cli/model:free",
            "--max-tokens",
            "9",
            "--max-history-tokens",
            "30000",
        )
        self.assertEqual(code, 0)
        self.assertEqual(settings["model"], "cli/model:free")
        self.assertEqual(settings["max_tokens"], "9")
        self.assertEqual(settings["max_history_tokens"], "30000")

    def test_default_location_comes_from_xdg_config_home(self) -> None:
        xdg = os.path.join(self.tmp, "xdg")
        os.makedirs(os.path.join(xdg, "mini-ai"))
        with open(
            os.path.join(xdg, "mini-ai", "config.json"), "w", encoding="utf-8"
        ) as handle:
            handle.write('{"model": "xdg/model:free", "max_history_tokens": 44000}')
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": xdg}):
            settings, _, code = self.show_config()
        self.assertEqual(code, 0)
        self.assertEqual(settings["model"], "xdg/model:free")
        self.assertEqual(settings["max_history_tokens"], "44000")

    def test_missing_explicit_config_file_is_an_error(self) -> None:
        settings, err, code = self.show_config("--config", os.path.join(self.tmp, "nope.json"))
        self.assertEqual(code, 2)
        self.assertIn("does not exist", err)
        self.assertEqual(settings, {})

    def test_malformed_config_is_reported_with_its_path(self) -> None:
        path = self.write_config("{not json")
        _, err, code = self.show_config("--config", path)
        self.assertEqual(code, 2)
        self.assertIn(path, err)
        self.assertIn("not valid JSON", err)

    def test_config_must_be_an_object(self) -> None:
        path = self.write_config("[1, 2, 3]")
        _, err, code = self.show_config("--config", path)
        self.assertEqual(code, 2)
        self.assertIn("JSON object", err)

    def test_invalid_values_are_rejected(self) -> None:
        for key, value in [
            ("max_tokens", 0),
            ("max_tokens", True),
            ("max_history_tokens", -5),
            ("max_history_tokens", "8000"),
            ("model", ""),
            ("model", 7),
        ]:
            with self.subTest(key=key, value=value):
                path = self.write_config({key: value})
                _, err, code = self.show_config("--config", path)
                self.assertEqual(code, 2)
                self.assertIn(key, err)

    def test_unknown_key_warns_but_keeps_working(self) -> None:
        path = self.write_config({"model": "cfg/model:free", "temprature": 1})
        settings, err, code = self.show_config("--config", path)
        self.assertEqual(code, 0)
        self.assertIn("ignoring unknown key", err)
        self.assertEqual(settings["model"], "cfg/model:free")

    def test_documented_default_budget(self) -> None:
        # README promises 24000; keep the code and the docs in step.
        self.assertEqual(mini_ai.HISTORY_TOKEN_BUDGET, 24000)

    def test_show_config_needs_no_api_key(self) -> None:
        _, err, code = self.show_config()
        self.assertEqual(code, 0)
        self.assertNotIn("OPENROUTER_API_KEY", err)

    def test_missing_command_is_an_error(self) -> None:
        _, err, code = self.run_without_command()
        self.assertEqual(code, 2)
        self.assertIn("no command given", err)

    def run_without_command(self) -> tuple[str, str, int]:
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                mini_ai.main([])
            except SystemExit as exc:
                code = exc.code or 0
        return out.getvalue(), err.getvalue(), code


class TestChatWithStub(StubTestCase):
    """What chat actually sends, and that config/flag values reach the request."""

    def test_second_turn_carries_the_history(self) -> None:
        out, _, code = self.run_chat("my name is Sam\nwhat is my name?\n/exit\n")
        self.assertEqual(code, 0)
        self.assertEqual(self.request_sizes(), [2, 4])
        second = self.stub.requests[1]["messages"]
        self.assertEqual(second[1]["content"], "my name is Sam")
        self.assertEqual(second[2], {"role": "assistant", "content": "ok"})
        self.assertEqual(out.count("ai> ok"), 2)

    def test_reset_forgets_the_history(self) -> None:
        self.run_chat("one\ntwo\n/reset\nthree\n/exit\n")
        self.assertEqual(self.request_sizes(), [2, 4, 2])

    def test_exit_stops_before_sending_more(self) -> None:
        self.run_chat("hi\n/exit\nnever sent\n")
        self.assertEqual(len(self.stub.requests), 1)

    def test_blank_lines_do_not_send_requests(self) -> None:
        self.run_chat("\n\n\nhi\n/exit\n")
        self.assertEqual(len(self.stub.requests), 1)

    def test_config_file_values_reach_the_request(self) -> None:
        path = os.path.join(self.tmp_dir(), "config.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('{"model": "cfg/model:free", "max_tokens": 77}')
        self.run_chat("hi\n/exit\n", "--config", path)
        request = self.stub.requests[-1]
        self.assertEqual(request["model"], "cfg/model:free")
        self.assertEqual(request["max_tokens"], 77)

    def test_flag_overrides_config_in_the_request(self) -> None:
        path = os.path.join(self.tmp_dir(), "config.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('{"model": "cfg/model:free", "max_tokens": 77}')
        self.run_chat("hi\n/exit\n", "--config", path, "--model", "cli/model:free")
        request = self.stub.requests[-1]
        self.assertEqual(request["model"], "cli/model:free")
        self.assertEqual(request["max_tokens"], 77)

    def test_configured_budget_trims_a_long_chat(self) -> None:
        message = "q " + "y" * 400
        stdin = "".join(f"msg{i} {message}\n" for i in range(3)) + "/exit\n"
        _, err, code = self.run_chat(stdin, "--max-history-tokens", "300")
        self.assertEqual(code, 0)
        self.assertIn("trimmed", err)
        self.assertTrue(
            all(total_tokens(request["messages"]) <= 300 for request in self.stub.requests)
        )

    def test_no_trim_notice_for_a_short_chat(self) -> None:
        _, err, _ = self.run_chat("one\ntwo\n/exit\n")
        self.assertNotIn("trimmed", err)

    def tmp_dir(self) -> str:
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        return directory


class TestSmallModelWindow(StubTestCase):
    """A model whose real window is smaller than the budget must still work."""

    def setUp(self) -> None:
        super().setUp()
        self.message = "q " + "z" * 400
        # Every stdin line is "msgN " + message, so all turns cost the same.
        self.turn_tokens = mini_ai.estimate_tokens("msg0 " + self.message)
        # Room for the system prompt and one turn, but not for a second exchange.
        self.stub.limit_tokens = SYSTEM_TOKENS + self.turn_tokens

    def test_falls_back_once_and_then_remembers_the_limit(self) -> None:
        stdin = "".join(f"msg{i} {self.message}\n" for i in range(4)) + "/exit\n"
        out, err, code = self.run_chat(stdin)

        self.assertEqual(code, 0)
        self.assertEqual(out.count("ai> ok"), 4)
        # First turn fits; the second is rejected and retried with only the
        # current exchange; later turns are trimmed up front, so no more
        # rejected requests.
        self.assertEqual(self.request_sizes(), [2, 4, 2, 2, 2])
        self.assertEqual(err.count("context is smaller than expected"), 1)

    def test_the_remembered_limit_is_reported(self) -> None:
        stdin = "".join(f"msg{i} {self.message}\n" for i in range(2)) + "/exit\n"
        _, err, _ = self.run_chat(stdin)
        self.assertIn("keeping history under ~", err)

    def test_later_requests_fit_the_small_window(self) -> None:
        stdin = "".join(f"msg{i} {self.message}\n" for i in range(3)) + "/exit\n"
        self.run_chat(stdin)
        for request in self.stub.requests[2:]:
            self.assertLessEqual(total_tokens(request["messages"]), self.stub.limit_tokens)

    def test_oversized_single_message_keeps_the_session_alive(self) -> None:
        self.stub.reject_contents = ("huge",)
        out, err, code = self.run_chat(
            "huge" + "z" * 2000 + "\nhello\n", interactive=True
        )
        self.assertEqual(code, 0)
        self.assertIn("too long for the model's context window", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(out.count("ai> ok"), 1)
        # The rejected turn is not kept, so the next request is a clean one.
        self.assertEqual(self.request_sizes()[-1], 2)

    def test_oversized_message_when_piped_exits_with_a_message(self) -> None:
        self.stub.reject_contents = ("huge",)
        _, err, code = self.run_chat("huge" + "z" * 2000 + "\n")
        self.assertEqual(code, 2)
        self.assertIn("context window", err)
        self.assertNotIn("Traceback", err)


class TestApiErrors(StubTestCase):
    def test_non_context_400_is_not_mistaken_for_an_overflow(self) -> None:
        self.stub.error = (400, "Invalid model")
        _, err, code = self.run_main(["ask", "hello"])
        self.assertEqual(code, 1)
        self.assertIn("HTTP 400", err)
        self.assertNotIn("context window", err)

    def test_overflow_in_ask_is_a_clear_error(self) -> None:
        self.stub.error = (400, CONTEXT_ERROR)
        _, err, code = self.run_main(["ask", "hello"])
        self.assertEqual(code, 2)
        self.assertIn("context window", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
