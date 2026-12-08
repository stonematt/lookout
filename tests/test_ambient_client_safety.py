"""
test_ambient_client_safety.py: the Ambient client's request timeout and the
rule that an API key never reaches an error message or a log line.

A fake `requests.get` stands in at the boundary; one test uses a real local
socket that accepts a connection and never answers.
"""

import logging
import socket

import pytest
import requests

from lookout.api import ambient_client
from lookout.api.ambient_client import AmbientRequestError

API_KEY = "test-ambient-api-key"
APP_KEY = "test-ambient-application-key"
MAC = "AA:BB:CC:DD:EE:FF"


def _failing_get(exc_type):
    """A `requests.get` that fails the way requests does, URL and keys in text."""

    def fake_get(url, params=None, **_):
        full = (
            f"{url}?apiKey={params['apiKey']}&applicationKey={params['applicationKey']}"
        )
        raise exc_type(f"HTTPSConnectionPool: Max retries exceeded with url: {full}")

    return fake_get


def _assert_no_keys(text: str) -> None:
    assert API_KEY not in text
    assert APP_KEY not in text


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(ambient_client.time, "sleep", lambda s: None)


def test_every_request_carries_a_connect_and_read_timeout(monkeypatch):
    seen = []

    def fake_get(url, params=None, timeout=None):
        seen.append(timeout)

        class R:
            status_code = 200

            def json(self):
                return []

        return R()

    monkeypatch.setattr(ambient_client.requests, "get", fake_get)
    ambient_client.get_devices()
    ambient_client.get_device_history_raw(MAC)
    assert len(seen) == 2
    for t in seen:
        assert isinstance(t, tuple) and len(t) == 2 and all(x > 0 for x in t)


def test_request_that_never_answers_fails_within_the_timeout(monkeypatch):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    monkeypatch.setenv(
        "AMBIENT_ENDPOINT", f"http://127.0.0.1:{server.getsockname()[1]}"
    )
    monkeypatch.setattr(ambient_client, "REQUEST_TIMEOUT", (1.0, 0.3))
    try:
        with pytest.raises(AmbientRequestError) as err:
            ambient_client.get_device_history_raw(MAC, strict=True)
    finally:
        server.close()
    assert MAC in str(err.value)
    _assert_no_keys(str(err.value))


def test_lenient_history_reads_a_timeout_as_empty(monkeypatch):
    monkeypatch.setattr(
        ambient_client.requests, "get", _failing_get(requests.exceptions.ReadTimeout)
    )
    assert ambient_client.get_device_history_raw(MAC) == []


def test_devices_timeout_raises_request_error(monkeypatch):
    monkeypatch.setattr(
        ambient_client.requests, "get", _failing_get(requests.exceptions.ReadTimeout)
    )
    with pytest.raises(AmbientRequestError):
        ambient_client.get_devices()


@pytest.mark.parametrize("strict", [True, False])
def test_history_connection_error_keeps_keys_out_of_message_and_log(
    monkeypatch, caplog, strict
):
    monkeypatch.setattr(
        ambient_client.requests,
        "get",
        _failing_get(requests.exceptions.ConnectionError),
    )
    caplog.set_level(logging.DEBUG)
    try:
        ambient_client.get_device_history_raw(MAC, strict=strict)
    except AmbientRequestError as e:
        assert strict
        assert MAC in str(e)
        _assert_no_keys(str(e))
        _assert_no_keys(repr(e.__cause__) + repr(e.__context__))
    _assert_no_keys(caplog.text)
    assert "Max retries" in caplog.text or not strict


def test_devices_connection_error_keeps_keys_out_of_message_and_log(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        ambient_client.requests,
        "get",
        _failing_get(requests.exceptions.ConnectionError),
    )
    caplog.set_level(logging.DEBUG)
    with pytest.raises(AmbientRequestError) as err:
        ambient_client.get_devices()
    _assert_no_keys(str(err.value))
    _assert_no_keys(repr(err.value.__context__))
    _assert_no_keys(caplog.text)
    assert "/devices" in str(err.value)
