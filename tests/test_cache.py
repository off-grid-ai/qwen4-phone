"""Exercise nordchat over loopback with a stand-in for the resident engine."""
import json
import os
import socket
import subprocess
import tempfile
import time
import unittest
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path


HOST = "127.0.0.1"
SOURCE = Path(__file__).resolve().parents[1] / "engine/chat/nordchat.c"

# Report one cached block on a repeat prompt. Token 0 is 'ok', 248046 is im_end.
ENGINE = r"""
[ "$1" = --serve ] || exit 1
printf 'R 3\n'
previous=
while read -r command max n ids; do
    set -- $ids
    [ "$command" = G ] && [ "$#" -eq "$n" ] || exit 1
    reused=0
    if [ "$ids" = "$previous" ]; then reused=16; fi
    previous=$ids
    printf 'P %d %d 0.12\nT 0\nT 248046\nD 2 0.25 1 0 0\n' "$n" "$reused"
done
"""


class CacheUsageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        (cls.root / "vocab.txt").write_text("ok\nuser\nx\n")
        (cls.root / "merges.txt").touch()
        (cls.root / "serve").touch()
        (cls.root / "engine.sh").write_text(ENGINE)
        subprocess.run(["cc", "-pthread", SOURCE, "-o", cls.root / "nordchat"],
                       check=True, timeout=30)

    def setUp(self):
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            self.port = sock.getsockname()[1]
        server = subprocess.Popen(
            [self.root / "nordchat", "-H", HOST, "-p", str(self.port), "-d", self.root],
            env=dict(os.environ, NORD_BIN=str(self.root / "engine.sh")),
            stderr=subprocess.DEVNULL)
        self.addCleanup(server.wait, timeout=5)
        self.addCleanup(server.kill)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if server.poll() is not None:
                self.fail(f"nordchat exited on startup ({server.returncode})")
            try:
                self.request("GET", "/health")
            except ConnectionRefusedError:
                time.sleep(0.02)
                continue
            # Have nordchat stop and reap the resident process before killing it.
            self.addCleanup(self.request, "POST", "/unload")
            return
        self.fail("nordchat did not start")

    def request(self, method, path, body=None):
        with closing(HTTPConnection(HOST, self.port, timeout=5)) as conn:
            conn.request(method, path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                data = response.read().decode()
                self.assertEqual(response.status, 200, data)
                return response.headers.get_content_type(), data

    def completion(self, stream):
        body = {"messages": [{"role": "user", "content": "xxxxxxxx"}],
                "max_tokens": 2, "stream": stream}
        return self.request("POST", "/v1/chat/completions", json.dumps(body))

    def assert_usage(self, reply, reused):
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        timings = reply["timings"]
        self.assertEqual(timings["prompt_cache_n"], reused)
        self.assertEqual(timings["prompt_ms"], 120)
        self.assertEqual(timings["predicted_ms"], 250)
        usage = reply["usage"]
        self.assertEqual(usage["prompt_tokens"], timings["prompt_n"])
        self.assertGreater(usage["prompt_tokens"], 16)
        self.assertEqual(usage["completion_tokens"], 2)
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + 2)
        self.assertEqual(usage.get("prompt_tokens_details"), {"cached_tokens": reused})

    def test_non_streaming(self):
        for reused in (0, 16):
            with self.subTest(reused=reused):
                kind, data = self.completion(stream=False)
                self.assertEqual(kind, "application/json")
                reply = json.loads(data)
                self.assertEqual(reply["choices"][0]["message"]["content"], "ok")
                self.assert_usage(reply, reused)

    def test_streaming(self):
        for reused in (0, 16):
            with self.subTest(reused=reused):
                kind, data = self.completion(stream=True)
                self.assertEqual(kind, "text/event-stream")
                events = [line[6:] for line in data.splitlines() if line.startswith("data: ")]
                self.assertEqual(events.pop(), "[DONE]")
                delta, final = map(json.loads, events)
                self.assertEqual(delta["choices"][0]["delta"]["content"], "ok")
                self.assertNotIn("usage", delta)
                self.assert_usage(final, reused)
