"""[확실] Test byte responses used for media playback and seeking."""
import functools
import http.client
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preview_site import PreviewHandler


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        (Path(temporary.name) / "clip.mp4").write_bytes(b"0123456789")
        handler = functools.partial(PreviewHandler, directory=temporary.name, mount="/atlas")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def request(self, method="GET", path="/atlas/clip.mp4", byte_range=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            headers = {"Range": byte_range} if byte_range is not None else {}
            connection.request(method, path, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_exact_range_and_media_type(self):
        status, headers, body = self.request(byte_range="bytes=2-5")
        self.assertEqual((status, body), (206, b"2345"))
        self.assertEqual(headers["Content-Range"], "bytes 2-5/10")
        self.assertEqual(headers["Content-Length"], "4")
        self.assertEqual(headers["Content-Type"], "video/mp4")
        self.assertEqual(headers["Accept-Ranges"], "bytes")

    def test_suffix_open_range_and_head(self):
        self.assertEqual(self.request(byte_range="bytes=-3")[2], b"789")
        self.assertEqual(self.request(byte_range="bytes=8-")[2], b"89")
        status, headers, body = self.request(method="HEAD", byte_range="bytes=2-99")
        self.assertEqual((status, body, headers["Content-Range"]), (206, b"", "bytes 2-9/10"))

    def test_unsatisfiable_and_invalid_requests(self):
        status, headers, body = self.request(byte_range="bytes=10-")
        self.assertEqual((status, headers["Content-Range"], body), (416, "bytes */10", b""))
        self.assertEqual(self.request(byte_range="bytes=abc")[0], 200)
        self.assertEqual(self.request(path="/clip.mp4")[0], 404)
        self.assertEqual(self.request(path="/")[1]["Location"], "/atlas/")
