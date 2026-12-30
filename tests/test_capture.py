import threading
from datetime import datetime, timezone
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
        self.last_modified = "Wed, 30 Dec 2026 16:52:46 GMT"
        self.content_length = None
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
                self.send_header("Last-Modified", webcam.last_modified)
                if webcam.content_length:
                    self.send_header("Content-Length", str(webcam.content_length))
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
    # The new ETag is remembered, so the next poll does not download the image again.
    grab(tmp_path, webcam)
    assert webcam.requests[2]["If-None-Match"] == '"two"'


def change_image(webcam, last_modified):
    webcam.body = FRAME.replace(b"xx", b"yy")
    webcam.etag = '"two"'
    webcam.last_modified = last_modified


def test_new_image_is_saved_next_to_the_old_one(tmp_path, webcam):
    first = grab(tmp_path, webcam)
    change_image(webcam, "Wed, 30 Dec 2026 16:57:46 GMT")
    second = grab(tmp_path, webcam)
    assert second == tmp_path / "2026/12/30/20261230T165746Z.jpg"
    assert first.read_bytes() == FRAME
    assert second.read_bytes() == webcam.body


def test_new_image_with_the_same_time_does_not_replace_the_old_one(tmp_path, webcam):
    first = grab(tmp_path, webcam)
    change_image(webcam, webcam.last_modified)
    second = grab(tmp_path, webcam)
    assert first.read_bytes() == FRAME
    assert second.read_bytes() == webcam.body


def test_unreadable_time_falls_back_to_now(tmp_path, webcam):
    webcam.last_modified = "not a date"
    before = datetime.now(timezone.utc).replace(microsecond=0)
    path = grab(tmp_path, webcam)
    taken = datetime.strptime(path.stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    assert before <= taken <= datetime.now(timezone.utc)


@pytest.mark.parametrize("state", ["null", "{", ""])
def test_damaged_state_file_does_not_block_capture(tmp_path, webcam, state):
    (tmp_path / "state.json").write_text(state)
    assert grab(tmp_path, webcam) is not None


def test_connection_cut_short_is_temporary(tmp_path, webcam):
    webcam.content_length = len(FRAME) + 100
    with pytest.raises(capture.TemporaryError):
        grab(tmp_path, webcam)


def test_main_retries_temporary_errors_only(tmp_path, monkeypatch):
    results = [capture.TemporaryError("offline"), tmp_path / "frame.jpg"]

    def fake_capture(*args, **kwargs):
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(capture, "capture", fake_capture)
    monkeypatch.setattr(capture, "RETRY_SECONDS", 0)
    assert capture.main(["--dir", str(tmp_path)]) == 0
    results[:] = [capture.CaptureError("disk full"), tmp_path / "frame.jpg"]
    assert capture.main(["--dir", str(tmp_path)]) == 1
    assert len(results) == 1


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
