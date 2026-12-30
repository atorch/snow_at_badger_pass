import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from badger_snow import capture

FRAME = b"\xff\xd8" + b"x" * 10_000 + b"\xff\xd9"


class Webcam:
    """A local stand-in for the webcam host."""

    def __init__(self):
        self.body = FRAME
        self.etag = '"one"'
        self.status = 200
        self.requests = []
        webcam = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                webcam.requests.append(self.headers)
                if webcam.etag and self.headers.get("If-None-Match") == webcam.etag:
                    self.send_response(304)
                    self.end_headers()
                    return
                self.send_response(webcam.status)
                self.send_header("Last-Modified", "Wed, 30 Dec 2026 16:52:46 GMT")
                if webcam.etag:
                    self.send_header("ETag", webcam.etag)
                self.end_headers()
                self.wfile.write(webcam.body)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/cam.jpg"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def webcam():
    webcam = Webcam()
    yield webcam
    webcam.server.shutdown()
    webcam.server.server_close()


def grab(root, webcam, **kwargs):
    return capture.capture(root, url=webcam.url, min_free_gb=0, **kwargs)


def frames(root):
    return list(root.rglob("*.jpg"))


def test_saves_frame_under_the_time_it_was_taken(tmp_path, webcam):
    path = grab(tmp_path, webcam)
    assert path == tmp_path / "2026/12/30/20261230T165246Z.jpg"
    assert path.read_bytes() == FRAME


def test_unchanged_frame_is_not_downloaded_again(tmp_path, webcam):
    grab(tmp_path, webcam)
    assert grab(tmp_path, webcam) is None
    assert webcam.requests[1]["If-None-Match"] == '"one"'
    assert len(frames(tmp_path)) == 1


def test_same_image_with_a_new_etag_is_not_saved_twice(tmp_path, webcam):
    grab(tmp_path, webcam)
    webcam.etag = '"two"'
    assert grab(tmp_path, webcam) is None


@pytest.mark.parametrize("body", [FRAME[:-500], b"<html>offline</html>" * 1000, b""])
def test_bad_image_is_rejected_and_retried_next_time(tmp_path, webcam, body):
    webcam.body = body
    with pytest.raises(capture.CaptureError):
        grab(tmp_path, webcam)
    assert frames(tmp_path) == []
    webcam.body = FRAME
    assert grab(tmp_path, webcam) is not None


def test_server_error_is_reported(tmp_path, webcam):
    webcam.status = 503
    with pytest.raises(capture.CaptureError, match="503"):
        grab(tmp_path, webcam)


def test_stops_before_filling_the_disk(tmp_path, webcam):
    with pytest.raises(capture.CaptureError, match="free"):
        capture.capture(tmp_path, url=webcam.url, min_free_gb=1e9)
    grab(tmp_path, webcam)
    webcam.etag = '"two"'
    with pytest.raises(capture.CaptureError, match="limit"):
        grab(tmp_path, webcam, max_total_gb=0)
    assert len(webcam.requests) == 1
