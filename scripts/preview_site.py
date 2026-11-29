"""[확실] Serve the built research atlas locally with HTTP byte ranges."""
import argparse
import os
import re
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SITE = Path(__file__).resolve().parents[1] / "dist"
RANGE = re.compile(r"bytes=([0-9]{0,20})-([0-9]{0,20})")


class PreviewHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, directory, mount, **kwargs):
        self.mount = mount
        super().__init__(*args, directory=directory, **kwargs)

    def translate_path(self, path):
        relative = urlsplit(path).path[len(self.mount):]
        return super().translate_path("/" + relative.lstrip("/"))

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND)
        return None

    def send_head(self):
        path = urlsplit(self.path).path
        self.byte_count = None
        if path == "/" and self.mount:
            self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
            self.send_header("Location", self.mount + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if not path.startswith(self.mount + "/"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return None

        match = RANGE.fullmatch(self.headers.get("Range", ""))
        if not match or not any(match.groups()) or self.headers.get("If-Range"):
            return super().send_head()

        file_path = self.translate_path(path)
        if not Path(file_path).is_file():
            return super().send_head()

        file = open(file_path, "rb")
        try:
            stat = os.fstat(file.fileno())
            size = stat.st_size
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            else:
                start = max(size - int(last), 0)
                end = size - 1

            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                file.close()
                return None

            file.seek(start)
            self.byte_count = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", self.guess_type(file_path))
            self.send_header("Content-Length", str(self.byte_count))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Last-Modified", self.date_time_string(stat.st_mtime))
            self.end_headers()
            return file
        except Exception:
            file.close()
            raise

    def end_headers(self):
        if self.command in {"GET", "HEAD"}:
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def copyfile(self, source, outputfile):
        if self.byte_count is None:
            super().copyfile(source, outputfile)
            return
        remaining = self.byte_count
        while remaining:
            block = source.read(min(remaining, 64 * 1024))
            if not block:
                break
            outputfile.write(block)
            remaining -= len(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    if not (SITE / "index.html").is_file():
        parser.error("Build the site with python3 scripts/build_site.py first.")
    mount = "/connectome-looming-alarm"
    handler = partial(PreviewHandler, directory=SITE, mount=mount)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"http://127.0.0.1:{server.server_port}{mount}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
