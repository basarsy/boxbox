import httpx

from boxbox.data.openf1 import OpenF1Client


def make(tmp_path, handler):
    return OpenF1Client(tmp_path, min_interval_s=0, transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_client_caches_and_retries(tmp_path):
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json=[{"a": 1}])

    c = make(tmp_path, handler)
    assert c.get("laps", {"session_key": 1, "date>": "2024-01-01T00:00:00"}) == [{"a": 1}]
    assert len(calls) == 2
    assert c.get("laps", {"session_key": 1, "date>": "2024-01-01T00:00:00"}) == [{"a": 1}]
    assert len(calls) == 2  # cached
    assert calls[0].headers["user-agent"] == "boxbox"
    assert str(calls[0].url).startswith("https://api.openf1.org/v1/laps?")


def test_client_no_results_and_404(tmp_path):
    c = make(tmp_path, lambda r: httpx.Response(200, json={"detail": "No results found."}))
    assert c.get("x", {"a": 1}) == []
    c2 = make(tmp_path / "b", lambda r: httpx.Response(404, json={"detail": "nope"}))
    assert c2.get("x", {}) == []


def test_circuit_cached(tmp_path):
    n = []

    def handler(req):
        n.append(1)
        assert "multiviewer" in str(req.url) and str(req.url).endswith("/circuits/63/2024")
        return httpx.Response(200, json={"corners": []})

    c = make(tmp_path, handler)
    assert c.circuit(63, 2024) == {"corners": []} and c.circuit(63, 2024) == {"corners": []}
    assert len(n) == 1
