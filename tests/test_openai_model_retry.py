from unittest.mock import patch

import httpx
import openai
import pytest

from open_rag_eval.models.llm_judges import OpenAIModel


def _make_judge(max_retries=None):
    options = {
        "name": "mock",
        "api_key": "offline",
        "base_url": "https://example.invalid/v1",
    }
    if max_retries is not None:
        options["max_retries"] = max_retries
    return OpenAIModel(options)


def test_default_client_disables_sdk_retries():
    judge = _make_judge()
    assert judge.client.max_retries == 0


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, openai.AuthenticationError),
        (400, openai.BadRequestError),
    ],
)
def test_permanent_errors_fail_on_first_attempt(monkeypatch, status_code, expected_exc):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    sends = []

    def fake_send(self, request, **kwargs):
        sends.append(status_code)
        return httpx.Response(
            status_code,
            request=request,
            json={"error": {"message": "synthetic"}},
        )

    judge = _make_judge()
    with judge.client, patch.object(httpx.Client, "send", fake_send), patch("time.sleep"):
        with pytest.raises(expected_exc):
            judge.call("test")

    assert len(sends) == 1


def test_transient_503_recovers_on_retry(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    statuses = iter([503, 200])
    sends = []

    def fake_send(self, request, **kwargs):
        code = next(statuses)
        sends.append(code)
        if code == 503:
            return httpx.Response(
                503,
                request=request,
                json={"error": {"message": "temporary outage"}},
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "mock",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    judge = _make_judge()
    with judge.client, patch.object(httpx.Client, "send", fake_send), patch("time.sleep"):
        result = judge.call("test")

    assert sends == [503, 200]
    assert result["response"] == "ok"


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (429, openai.RateLimitError),
        (503, openai.InternalServerError),
    ],
)
def test_persistent_transient_errors_are_bounded(monkeypatch, status_code, expected_exc):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    sends = []

    def fake_send(self, request, **kwargs):
        sends.append(status_code)
        return httpx.Response(
            status_code,
            request=request,
            json={"error": {"message": "synthetic"}},
        )

    judge = _make_judge()
    with judge.client, patch.object(httpx.Client, "send", fake_send), patch("time.sleep"):
        with pytest.raises(expected_exc):
            judge.call("test")

    assert len(sends) == 3