import io
import os
import threading
import time
import unittest
from contextlib import contextmanager
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock, Mock, patch

from five_stem_status import observe, startup_events
from gpu_profile import MIG24


class Tests(unittest.TestCase):
    def test_only_allowlisted_status_leaves_runner(self):
        repo = "jasonjiang8866/spleeterpt"
        pod = {
            "id": "pod1",
            "name": "spt-1436489970-123-1-9999999999",
            "cost": 0.69,
            "env": {
                "SPT_MANAGED_BY": repo,
                "SPT_BENCHMARK_PROFILE": "five-stem",
                "SPT_COMMIT": "a" * 40,
                "SPT_GPU_ID": MIG24,
                "SPT_RESULT_TOKEN": "private-token",
            },
        }
        api = Mock()
        api.call.return_value = {"pods": [pod], "pagination": {"hasNextPage": False}}
        with (
            patch("five_stem_status.request") as request,
            patch("five_stem_status.startup_events", return_value={"status": "timeout"}) as events,
        ):
            request.return_value = {
                "status": "running",
                "phase": "benchmark: command 3/3",
                "progress": "private-token",
                "report": {"untrusted": "private-token"},
            }
            report = observe(api, repo, "1436489970")
            self.assertEqual(report["pods"][0]["phase"], "benchmark: command 3/3")
            self.assertNotIn("private-token", str(report))
            self.assertEqual(api.call.call_args.args, ("/pods",))
            self.assertFalse(api.call.call_args.kwargs)
            events.assert_not_called()
            request.side_effect = RuntimeError("HTTP 502 from remote service (private-token)")
            report = observe(api, repo, "1436489970")
            self.assertEqual(report["pods"][0]["worker_status"], "unreachable")
            self.assertEqual(report["pods"][0]["proxy_error"], "http-502")
            events.assert_called_once_with("pod1", api.key)
            self.assertNotIn("private-token", str(report))

    def test_event_backfill_only_emits_categories(self):
        stream = io.BytesIO(
            b'data: {"source":"container","line":"fatal: unable to access private-token"}\n'
            b'data: {"source":"system","line":"pulling private-image"}\n'
            b'data: {"source":"container","line":"uncategorized private-token"}\n'
            b"data: invalid\n"
        )
        headers = Message()
        headers["Content-Type"] = "text/event-stream"
        response = MagicMock()
        response.__enter__.return_value.headers = headers
        response.__enter__.return_value.length = None
        response.__enter__.return_value.readline.side_effect = stream.readline
        with patch("five_stem_status.urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = response
            self.assertEqual(
                startup_events("pod1", "fake"),
                {"status": "read", "category_counts": {"git-failed": 1, "image-pull": 1}},
            )
            with self.assertRaises(ValueError):
                startup_events("../other", "fake")
            opener.return_value.open.assert_called_once()


GOOD = b'data: {"source":"system","line":"pulling private-image"}\n'
FATAL = b'data: {"source":"container","line":"out of memory private-token"}\n'


@contextmanager
def local_sse(serve):
    """Real loopback TCP connection, with bounded server teardown."""
    stop = threading.Event()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.close_connection = True
            try:
                serve(self, stop)
            except OSError:
                pass  # Expected when the client aborts its socket.

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            with patch.dict(os.environ, {"no_proxy": "127.0.0.1"}):
                yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            stop.set()
            server.shutdown()
            thread.join()


def start_sse(handler, *, chunked=False, length=None, content_type="text/event-stream"):
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Connection", "close")
    if chunked:
        handler.send_header("Transfer-Encoding", "chunked")
    if length is not None:
        handler.send_header("Content-Length", str(length))
    handler.end_headers()


def send(handler, data, *, chunked=False):
    if chunked:
        data = f"{len(data):x}\r\n".encode() + data + b"\r\n"
    handler.wfile.write(data)
    handler.wfile.flush()


class SSEHTTPTests(unittest.TestCase):
    def fetch(self, serve, *, deadline=0.8, idle_timeout=4):
        with local_sse(serve) as (url, requests):
            with (
                patch("five_stem_status.API", url),
                patch("five_stem_status.STARTUP_DEADLINE_SECONDS", deadline),
                patch("five_stem_status.STARTUP_SOCKET_TIMEOUT_SECONDS", idle_timeout),
            ):
                timers_before = set(threading.enumerate())
                start = time.monotonic()
                result = startup_events("pod1", "fake")
                elapsed = time.monotonic() - start
                self.assertFalse(
                    any(
                        isinstance(t, threading.Timer)
                        for t in set(threading.enumerate()) - timers_before
                    )
                )
        self.assertEqual(requests, [("/pods/pod1/logs?tail=100", "Bearer fake")])
        self.assertNotIn("private-", str(result))
        return result, elapsed

    def test_complete_fragmented_event(self):
        def serve(handler, stop):
            start_sse(handler, chunked=True)
            for part in (GOOD[:7], GOOD[7:20], GOOD[20:]):
                send(handler, part, chunked=True)
                stop.wait(0.01)
            send(handler, b'data: {"source":"other","line":"fatal: private-token"}\n', chunked=True)
            handler.wfile.write(b"0\r\n\r\n")

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "read", "category_counts": {"image-pull": 1}})

    def test_continuous_drip_cannot_extend_deadline(self):
        for chunked in (False, True):
            with self.subTest(chunked=chunked):

                def serve(handler, stop):
                    start_sse(handler, chunked=chunked)
                    send(handler, GOOD, chunked=chunked)
                    send(handler, FATAL.rstrip(b"\n"), chunked=chunked)
                    for _ in range(100):
                        if stop.wait(0.025):
                            return
                        send(handler, b" ", chunked=chunked)
                    send(handler, b"\n", chunked=chunked)
                    if chunked:
                        handler.wfile.write(b"0\r\n\r\n")

                result, elapsed = self.fetch(serve)
                self.assertEqual(
                    result, {"status": "timeout", "category_counts": {"image-pull": 1}}
                )
                self.assertLess(elapsed, 1.8)

    def test_trickled_chunk_framing_cannot_extend_deadline(self):
        def serve(handler, stop):
            start_sse(handler, chunked=True)
            send(handler, GOOD, chunked=True)
            handler.wfile.write(b"1;")
            for _ in range(100):
                if stop.wait(0.025):
                    return
                handler.wfile.write(b"a")
            handler.wfile.write(b"\r\nx\r\n0\r\n\r\n")

        result, elapsed = self.fetch(serve)
        self.assertEqual(result, {"status": "timeout", "category_counts": {"image-pull": 1}})
        self.assertLess(elapsed, 1.8)

    def test_trickled_response_headers_cannot_extend_deadline(self):
        def serve(handler, stop):
            handler.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-Slow: ")
            for _ in range(100):
                if stop.wait(0.025):
                    return
                handler.wfile.write(b"a")
            handler.wfile.write(b"\r\n\r\n" + GOOD)

        result, elapsed = self.fetch(serve)
        self.assertEqual(result, {"status": "timeout", "category_counts": {}})
        self.assertLess(elapsed, 1.8)

    def test_idle_timeout_with_unterminated_line(self):
        def serve(handler, stop):
            start_sse(handler)
            send(handler, GOOD + FATAL.rstrip(b"\n"))
            stop.wait(3)

        result, elapsed = self.fetch(serve, deadline=2, idle_timeout=0.2)
        self.assertEqual(result, {"status": "timeout", "category_counts": {"image-pull": 1}})
        self.assertLess(elapsed, 1.5)

    def test_no_newline_at_eof_is_not_an_event(self):
        def serve(handler, _stop):
            start_sse(handler)
            send(handler, GOOD + FATAL.rstrip(b"\n"))

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "unavailable", "category_counts": {"image-pull": 1}})

    def test_overlong_line_cannot_inject_an_event_at_read_boundary(self):
        def serve(handler, _stop):
            start_sse(handler)
            send(handler, b"data: " + b"x" * (8192 - 6) + FATAL + GOOD)

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "read", "category_counts": {"image-pull": 1}})

    def test_total_budget_does_not_accept_line_crossing_boundary(self):
        def serve(handler, _stop):
            start_sse(handler)
            prefix = (b"x" * 8191 + b"\n") * 15 + b"x" * 8190 + b"\n"
            self.assertEqual(len(prefix), 128 * 1024 - 1)
            send(handler, prefix + FATAL)

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "read", "category_counts": {}})

    def test_interrupted_content_length_preserves_only_complete_events(self):
        def serve(handler, _stop):
            start_sse(handler, length=len(GOOD) + len(FATAL) + 100)
            send(handler, GOOD + FATAL[:20])

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "unavailable", "category_counts": {"image-pull": 1}})

    def test_interrupted_chunk_preserves_only_complete_events(self):
        def serve(handler, _stop):
            start_sse(handler, chunked=True)
            send(handler, GOOD, chunked=True)
            handler.wfile.write(b"100\r\n" + FATAL[:20])

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "unavailable", "category_counts": {"image-pull": 1}})

    def test_redirect_is_not_followed(self):
        def serve(handler, _stop):
            if handler.path == "/trap":
                start_sse(handler)
                send(handler, FATAL)
                return
            handler.send_response(302)
            handler.send_header("Location", "/trap")
            handler.send_header("Content-Length", "0")
            handler.end_headers()

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "http-302"})

    def test_non_sse_body_is_not_parsed(self):
        def serve(handler, _stop):
            start_sse(handler, content_type="text/plain")
            send(handler, FATAL)

        result, _ = self.fetch(serve)
        self.assertEqual(result, {"status": "unexpected-content-type"})

    def test_unowned_and_wrong_profile_pods_never_read_logs(self):
        repo = "jasonjiang8866/spleeterpt"
        api = Mock()
        api.call.return_value = {
            "pods": [
                {
                    "name": "other",
                    "env": {"SPT_MANAGED_BY": repo, "SPT_BENCHMARK_PROFILE": "five-stem"},
                },
                {
                    "name": "spt-1436489970-123-1-9999999999",
                    "env": {"SPT_MANAGED_BY": "other", "SPT_BENCHMARK_PROFILE": "five-stem"},
                },
                {
                    "name": "spt-1436489970-123-1-9999999999",
                    "env": {"SPT_MANAGED_BY": repo, "SPT_BENCHMARK_PROFILE": "other"},
                },
            ],
            "pagination": {"hasNextPage": False},
        }
        with (
            patch("five_stem_status.request") as request,
            patch("five_stem_status.startup_events") as events,
        ):
            self.assertEqual(observe(api, repo, "1436489970")["pods"], [])
            request.assert_not_called()
            events.assert_not_called()


if __name__ == "__main__":
    unittest.main()
