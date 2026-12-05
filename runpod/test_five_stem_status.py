import io
import unittest
from email.message import Message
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


if __name__ == "__main__":
    unittest.main()
