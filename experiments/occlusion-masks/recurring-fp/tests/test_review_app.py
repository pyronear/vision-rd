import json
import threading
import urllib.error
import urllib.request

import pytest

from review_app import make_server


def post(url, body, content_type="application/json"):
    request = urllib.request.Request(url, data=body)
    request.add_header("Content-Type", content_type)
    return urllib.request.urlopen(request, timeout=5)


def test_only_valid_json_from_the_page_replaces_the_annotations(tmp_path):
    saved = tmp_path / "annotations.json"
    saved.write_text("[]")
    server = make_server(tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/annotations.json"
    try:
        post(url, json.dumps([{"n": 1, "human": {"smoke": "yes"}}]).encode())
        assert json.loads(saved.read_text())[0]["human"] == {"smoke": "yes"}
        kept = saved.read_text()

        for body, content_type in (
            (b"{broken", "application/json"),
            (b"[]", "text/plain"),
        ):
            with pytest.raises(urllib.error.HTTPError):
                post(url, body, content_type)
        assert saved.read_text() == kept
    finally:
        server.shutdown()
