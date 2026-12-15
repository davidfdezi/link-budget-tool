"""Requests wait out rate limits and retry transient server errors."""
import pytest
import requests

from link_budget.core import http
from link_budget.core.http import get_within_limits, RATE_LIMIT_WAIT_S, SERVER_ERROR_WAIT_S


def reply(status, reason=''):
    response = requests.Response()
    response.status_code = status
    response._content = f'{{"error":true,"reason":"{reason}"}}'.encode()
    return response


def serve(monkeypatch, replies):
    pending = list(replies)

    def get(url, params, timeout):
        answer = pending.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(http.requests, 'get', get)
    return pending


def test_each_rate_limit_is_waited_out_before_retrying(monkeypatch):
    serve(monkeypatch, [
        reply(429, 'Minutely API request limit exceeded. Please try again in one minute.'),
        reply(429, 'Hourly API request limit exceeded. Please try again in the next hour.'),
        reply(429, 'Daily API request limit exceeded. Please try again tomorrow.'),
        reply(503), requests.ConnectionError(), reply(200),
    ])
    waits = []
    assert get_within_limits('url', {}, sleep=waits.append).status_code == 200
    assert waits == [RATE_LIMIT_WAIT_S['minutely'], RATE_LIMIT_WAIT_S['hourly'], RATE_LIMIT_WAIT_S['daily'],
                     SERVER_ERROR_WAIT_S, SERVER_ERROR_WAIT_S]


def test_request_errors_are_raised_without_retrying(monkeypatch):
    serve(monkeypatch, [reply(400, 'Invalid value')])
    waits = []
    with pytest.raises(requests.HTTPError):
        get_within_limits('url', {}, sleep=waits.append)
    assert waits == []


def test_persistent_server_errors_stop_after_the_retries(monkeypatch):
    serve(monkeypatch, [reply(500)]*(http.SERVER_ERROR_RETRIES + 1))
    waits = []
    with pytest.raises(requests.HTTPError):
        get_within_limits('url', {}, sleep=waits.append)
    assert len(waits) == http.SERVER_ERROR_RETRIES
