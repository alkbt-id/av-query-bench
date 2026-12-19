"""Offline HTTP response tests for rate-limit metadata."""

from datetime import datetime, timezone
import unittest
from unittest.mock import patch

import providers


class RateLimitResponseTest(unittest.TestCase):
    def setUp(self):
        connection_type = self.enterContext(
            patch.object(providers.http.client, "HTTPConnection")
        )
        self.connection = connection_type.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 429
        clock = self.enterContext(patch.object(providers, "datetime"))
        clock.now.return_value = datetime(2026, 12, 19, 9, 0, tzinfo=timezone.utc)

    def test_retry_after_from_http_response(self):
        for header, expected in (
            ("120", 120),
            (" 0 ", 0),
            ("Sat, 19 Dec 2026 09:02:30 GMT", 150),
            ("Sat, 19 Dec 2026 08:59:00 GMT", 0),
            (None, None),
            ("invalid", None),
            ("-5", None),
        ):
            with self.subTest(header=header):
                self.response.getheader.return_value = header
                with self.assertRaisesRegex(providers.RateLimited, "HTTP 429") as raised:
                    providers.send("ollama", {"model": "test:latest"})
                self.assertEqual(raised.exception.retry_after, expected)
        self.response.getheader.assert_called_with("Retry-After")
        self.response.read.assert_not_called()
        self.assertEqual(self.connection.close.call_count, 7)

    def test_other_http_error_ignores_retry_after(self):
        self.response.status = 503
        self.response.getheader.return_value = "120"
        with self.assertRaisesRegex(RuntimeError, "HTTP 503") as raised:
            providers.send("ollama", {"model": "test:latest"})
        self.assertNotIsInstance(raised.exception, providers.RateLimited)
        self.response.getheader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
