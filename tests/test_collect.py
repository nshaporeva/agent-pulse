#!/usr/bin/env python3
"""Retries, skipped requests, empty days, and invalid model JSON."""
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collect

DAY = "2026-12-01"
TOPICS = [
    "praise", "complaint", "bug", "pricing", "feature_request",
    "comparison", "rebrand", "question", "news", "other",
]
RAW = {"usage": {"server_side_tool_usage_details": {
    "x_search_calls": 1, "x_posts_fetched": 3, "x_users_fetched": 1,
}}}


def snowflake(day, n=1):
    d = dt.date.fromisoformat(day)
    ts = dt.datetime.combine(d, dt.time(12, 0), dt.timezone.utc)
    return str(((int(ts.timestamp() * 1000) - collect.TWITTER_EPOCH_MS) << 22) + n)


class HTTPError(Exception):
    def __init__(self, status, message="http error"):
        super().__init__(message)
        self.status_code = status


class APIConnectionError(Exception):
    pass


def make_cfg(queries, brands=None):
    if brands is None:
        brands = [{"id": "codex", "name": "Codex", "aliases": [], "official_handles": ["OpenAI"]}]
    return {
        "model": "grok-4.7",
        "max_turns": 1,
        "posts_per_request": 25,
        "brands": brands,
        "category_queries": queries,
        "topics": TOPICS,
    }


def post_json(day, n=1):
    pid = snowflake(day, n)
    return json.dumps([{
        "url": f"https://x.com/ada/status/{pid}",
        "lang": "en",
        "brands": ["codex"],
        "sentiment": "positive",
        "topic": "praise",
        "summary": "Likes the tool",
    }])


class RetryableTest(unittest.TestCase):
    def test_which_errors_are_retried(self):
        self.assertTrue(collect.retryable(HTTPError(429)))
        self.assertTrue(collect.retryable(HTTPError(500)))
        self.assertTrue(collect.retryable(HTTPError(503)))
        self.assertTrue(collect.retryable(HTTPError(599)))
        self.assertFalse(collect.retryable(HTTPError(400)))
        self.assertFalse(collect.retryable(HTTPError(401)))
        self.assertFalse(collect.retryable(HTTPError(404)))
        self.assertFalse(collect.retryable(HTTPError(600)))
        self.assertTrue(collect.retryable(APIConnectionError("reset")))
        self.assertTrue(collect.retryable(TimeoutError("slow")))
        self.assertTrue(collect.retryable(ConnectionError("reset")))
        self.assertFalse(collect.retryable(RuntimeError("no")))

        class Resp:
            status_code = 502

        class Err(Exception):
            response = Resp()

        self.assertTrue(collect.retryable(Err("bad gateway")))

    def test_json_array(self):
        self.assertEqual(collect.json_array("[]"), [])
        self.assertEqual(collect.json_array("note [1, 2] done"), [1, 2])
        self.assertIsNone(collect.json_array("nope"))
        self.assertIsNone(collect.json_array("[{]"))
        self.assertIsNone(collect.json_array('{"a": 1}'))


class FetchTest(unittest.TestCase):
    def setUp(self):
        self._orig = collect.call_grok

    def tearDown(self):
        collect.call_grok = self._orig

    def test_retries_then_succeeds(self):
        calls = {"n": 0}

        def fake(cfg, prompt, day, excluded):
            calls["n"] += 1
            if calls["n"] < 3:
                raise HTTPError(429, "slow")
            return "ok", {}

        collect.call_grok = fake
        sleeps = []
        text, _raw = collect.fetch_with_retries({}, "p", DAY, [], sleeper=sleeps.append)
        self.assertEqual(text, "ok")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(sleeps, [1, 2])

    def test_three_retries_then_raises(self):
        calls = {"n": 0}

        def fake(cfg, prompt, day, excluded):
            calls["n"] += 1
            raise HTTPError(500, "down")

        collect.call_grok = fake
        sleeps = []
        with self.assertRaises(HTTPError):
            collect.fetch_with_retries({}, "p", DAY, [], sleeper=sleeps.append)
        self.assertEqual(calls["n"], 4)
        self.assertEqual(sleeps, [1, 2, 4])

    def test_no_retry_on_client_error(self):
        calls = {"n": 0}

        def fake(cfg, prompt, day, excluded):
            calls["n"] += 1
            raise HTTPError(401, "nope")

        collect.call_grok = fake
        sleeps = []
        with self.assertRaises(HTTPError):
            collect.fetch_with_retries({}, "p", DAY, [], sleeper=sleeps.append)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(sleeps, [])

    def test_network_error_is_retried(self):
        calls = {"n": 0}

        def fake(cfg, prompt, day, excluded):
            calls["n"] += 1
            if calls["n"] == 1:
                raise APIConnectionError("connection reset")
            return "ok", {}

        collect.call_grok = fake
        sleeps = []
        text, _raw = collect.fetch_with_retries({}, "p", DAY, [], sleeper=sleeps.append)
        self.assertEqual(text, "ok")
        self.assertEqual(sleeps, [1])


class RedactTest(unittest.TestCase):
    def test_strips_key_bearer_and_tokens(self):
        old = os.environ.get("XAI_API_KEY")
        os.environ["XAI_API_KEY"] = "super-secret-key-value"
        try:
            msg = collect.redact(
                "failed super-secret-key-value bearer abcdefghijklmnop"
                " sk-abcdefghijklmnopqrstuvwxyz\nnext"
            )
        finally:
            if old is None:
                os.environ.pop("XAI_API_KEY", None)
            else:
                os.environ["XAI_API_KEY"] = old
        self.assertNotIn("super-secret-key-value", msg)
        self.assertNotIn("abcdefghijklmnop", msg)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz", msg)
        self.assertNotIn("\n", msg)
        self.assertIn("[redacted]", msg)


class CollectDayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.old_debug = collect.DEBUG_DIR
        self.old_call = collect.call_grok
        self.old_key = os.environ.get("XAI_API_KEY")
        collect.DEBUG_DIR = self.tmp
        os.environ["XAI_API_KEY"] = "super-secret-key-value"

    def tearDown(self):
        collect.DEBUG_DIR = self.old_debug
        collect.call_grok = self.old_call
        if self.old_key is None:
            os.environ.pop("XAI_API_KEY", None)
        else:
            os.environ["XAI_API_KEY"] = self.old_key

    def test_failed_request_is_recorded_and_others_continue(self):
        def fake(cfg, prompt, day, excluded):
            if "about: agents" in prompt:
                raise HTTPError(429, "slow down super-secret-key-value bearer abcdefghijklmnop")
            return post_json(day), RAW

        collect.call_grok = fake
        sleeps = []
        err = io.StringIO()
        with redirect_stderr(err):
            result = collect.collect_day(make_cfg(["agents"]), DAY, mock=False, sleeper=sleeps.append)
        self.assertEqual(sleeps, [1, 2, 4])
        self.assertEqual(len(result["errors"]), 1)
        row = result["errors"][0]
        self.assertEqual(row["query"], "agents")
        self.assertEqual(row["error_type"], "HTTPError")
        self.assertNotIn("super-secret-key-value", row["message"])
        self.assertNotIn("abcdefghijklmnop", row["message"])
        self.assertNotIn("super-secret-key-value", err.getvalue())
        self.assertEqual(len(result["posts"]), 1)
        self.assertEqual(result["usage"]["requests"], 2)
        self.assertFalse(result["mock"])
        self.assertEqual(result["usage"]["x_posts_fetched"], 3)
        self.assertEqual(result["usage"]["est_tool_cost_usd"], 0.025)

    def test_invalid_json_is_saved_and_counted(self):
        answers = {
            "about: prose": "I could not find any posts.",
            "about: broken": "[{not json}]",
        }

        def fake(cfg, prompt, day, excluded):
            for key, text in answers.items():
                if key in prompt:
                    return text, RAW
            raise AssertionError(prompt)

        collect.call_grok = fake
        err = io.StringIO()
        with redirect_stderr(err):
            result = collect.collect_day(
                make_cfg(["prose", "broken"], brands=[]), DAY, mock=False, sleeper=lambda _s: None)
        self.assertEqual(result["quality"]["invalid_json"], 2)
        self.assertEqual(result["posts"], [])
        self.assertEqual(result["errors"], [])
        self.assertEqual((self.tmp / f"{DAY}-1.txt").read_text(), "I could not find any posts.")
        self.assertEqual((self.tmp / f"{DAY}-2.txt").read_text(), "[{not json}]")
        self.assertIn(f"data/debug/{DAY}-1.txt", err.getvalue())

    def test_empty_array_is_valid_and_not_saved(self):
        collect.call_grok = lambda *a, **k: ("[]", RAW)
        result = collect.collect_day(make_cfg(["agents"], brands=[]), DAY, mock=False, sleeper=lambda _s: None)
        self.assertEqual(result["quality"]["invalid_json"], 0)
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertEqual(result["posts"], [])

    def test_fenced_json_is_kept(self):
        body = "```json\n" + post_json(DAY) + "\n```"
        collect.call_grok = lambda *a, **k: (body, RAW)
        result = collect.collect_day(make_cfg(["agents"], brands=[]), DAY, mock=False, sleeper=lambda _s: None)
        self.assertEqual(len(result["posts"]), 1)
        self.assertEqual(result["quality"]["invalid_json"], 0)
        self.assertEqual(list(self.tmp.iterdir()), [])


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.old_posts = collect.POSTS_DIR
        self.old_debug = collect.DEBUG_DIR
        self.old_call = collect.call_grok
        self.old_argv = sys.argv
        self.old_key = os.environ.get("XAI_API_KEY")
        collect.POSTS_DIR = self.tmp
        collect.DEBUG_DIR = self.tmp / "debug"
        os.environ["XAI_API_KEY"] = "super-secret-key-value"

    def tearDown(self):
        collect.POSTS_DIR = self.old_posts
        collect.DEBUG_DIR = self.old_debug
        collect.call_grok = self.old_call
        sys.argv = self.old_argv
        if self.old_key is None:
            os.environ.pop("XAI_API_KEY", None)
        else:
            os.environ["XAI_API_KEY"] = self.old_key

    def _run(self, argv):
        sys.argv = ["collect.py", *argv]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = collect.main()
        return code, out.getvalue(), err.getvalue()

    def test_zero_posts_does_not_write_and_exits_nonzero(self):
        def fake(cfg, prompt, day, excluded):
            raise HTTPError(401, "bad key super-secret-key-value")

        collect.call_grok = fake
        code, out, err = self._run(["--date", DAY])
        self.assertEqual(code, 1)
        self.assertFalse((self.tmp / f"{DAY}.json").exists())
        self.assertIn("kept 0 posts", err)
        self.assertIn("not writing", err)
        self.assertIn("6 request(s) failed (HTTPError)", err)
        self.assertNotIn("super-secret-key-value", err)
        self.assertNotIn("super-secret-key-value", out)

    def test_partial_failure_is_written_with_errors(self):
        def fake(cfg, prompt, day, excluded):
            if "about: AI coding agents" in prompt:
                raise HTTPError(401, "nope super-secret-key-value")
            return post_json(day), RAW

        collect.call_grok = fake
        code, out, err = self._run(["--date", DAY])
        self.assertEqual(code, 0, err)
        path = self.tmp / f"{DAY}.json"
        data = json.loads(path.read_text())
        self.assertFalse(data["mock"])
        self.assertEqual(len(data["posts"]), 1)
        self.assertEqual(len(data["errors"]), 1)
        self.assertEqual(data["errors"][0]["error_type"], "HTTPError")
        self.assertNotIn("super-secret-key-value", path.read_text())
        self.assertIn("errors=1", out)

    def test_invalid_json_only_does_not_write_day_file(self):
        collect.call_grok = lambda *a, **k: ("sorry, no json", RAW)
        code, out, err = self._run(["--date", DAY])
        self.assertEqual(code, 1)
        self.assertFalse((self.tmp / f"{DAY}.json").exists())
        saved = sorted((self.tmp / "debug").glob("*.txt"))
        self.assertEqual([p.name for p in saved], [f"{DAY}-{n}.txt" for n in range(1, 7)])
        self.assertEqual(saved[0].read_text(), "sorry, no json")
        self.assertIn("not valid JSON", err)
        self.assertIn("data/debug/", err)

    def test_dropped_posts_explain_the_empty_day(self):
        pid = snowflake("2020-01-01")
        body = json.dumps([
            {"url": "not-a-url", "brands": [], "summary": "x"},
            {"url": f"https://x.com/ada/status/{pid}", "brands": ["codex"], "summary": "old"},
        ])
        collect.call_grok = lambda *a, **k: (body, RAW)
        code, _out, err = self._run(["--date", DAY])
        self.assertEqual(code, 1)
        self.assertFalse((self.tmp / f"{DAY}.json").exists())
        self.assertIn("bad_url=6", err)
        self.assertIn("wrong_day=6", err)

    def test_mock_writes_flagged_file(self):
        def boom(*_a, **_k):
            raise AssertionError("mock run must not call the API")

        collect.call_grok = boom
        code, out, _err = self._run(["--mock", "--date", DAY])
        self.assertEqual(code, 0)
        data = json.loads((self.tmp / f"{DAY}.json").read_text())
        self.assertTrue(data["mock"])
        self.assertGreater(len(data["posts"]), 0)
        self.assertEqual(data["errors"], [])
        self.assertIn("posts kept=", out)

    def test_missing_key(self):
        os.environ.pop("XAI_API_KEY", None)
        code, _out, err = self._run(["--date", DAY])
        self.assertEqual(code, 2)
        self.assertIn("XAI_API_KEY", err)
        self.assertFalse((self.tmp / f"{DAY}.json").exists())


if __name__ == "__main__":
    unittest.main()
