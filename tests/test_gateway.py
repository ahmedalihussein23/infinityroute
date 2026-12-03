from __future__ import annotations

import json
import os
import unittest

import httpx
from fastapi.testclient import TestClient

from infinityroute.config import ConfigurationError, Provider, Settings
from infinityroute.gateway import WindowLimiter, create_app


def settings(transport, *, auth=False, rpm=120):
    providers = {
        "first": Provider("first", "openai", "https://primary.example/v1", {"test-model": "p-model"}),
        "second": Provider("second", "openai", "https://backup.example/v1", {"test-model": "b-model"}),
    }
    return Settings(
        providers=providers,
        routes={"test-model": ("first", "second")},
        retries=0,
        requests_per_minute=rpm,
        gateway_api_key_env="TEST_GATEWAY_KEY" if auth else None,
        admin_api_key_env="TEST_ADMIN_KEY" if auth else None,
        transport=transport,
    )


class GatewayTests(unittest.TestCase):
    def test_openai_compatible_proxy_and_usage_counters(self):
        def handler(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(json.loads(request.content)["model"], "p-model")
            return httpx.Response(200, json={"id": "x", "object": "chat.completion", "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

        app = create_app(settings(httpx.MockTransport(handler), auth=True))
        with TestClient(app) as client:
            denied = client.post("/v1/chat/completions", json={"model":"test-model", "messages":[]})
            self.assertEqual(denied.status_code, 401)
            os.environ["TEST_GATEWAY_KEY"] = "test-secret"
            os.environ["TEST_ADMIN_KEY"] = "admin-secret"
            try:
                response = client.post("/v1/chat/completions", headers={"authorization":"Bearer test-secret"}, json={"model":"test-model", "messages":[]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["model"], "test-model")
                usage = client.get("/admin/usage", headers={"authorization":"Bearer admin-secret"}).json()
                self.assertEqual(usage["providers"]["first"]["prompt_tokens"], 7)
            finally:
                os.environ.pop("TEST_GATEWAY_KEY", None)
                os.environ.pop("TEST_ADMIN_KEY", None)

    def test_falls_back_on_transient_provider_failure(self):
        seen = []
        def handler(request):
            seen.append(request.url.host)
            if request.url.host == "primary.example":
                return httpx.Response(503, text="temporarily unavailable")
            return httpx.Response(200, json={"id":"backup", "choices":[], "usage":{}})
        app = create_app(settings(httpx.MockTransport(handler)))
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={"model":"test-model", "messages":[]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(seen, ["primary.example", "backup.example"])

    def test_does_not_fallback_for_non_transient_client_error(self):
        seen = []
        def handler(request):
            seen.append(request.url.host)
            return httpx.Response(400, json={"error":"bad request"})
        app = create_app(settings(httpx.MockTransport(handler)))
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={"model":"test-model", "messages":[]})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(seen, ["primary.example"])

    def test_unknown_model_and_bad_json_are_rejected(self):
        app = create_app(settings(httpx.MockTransport(lambda _: httpx.Response(200, json={}))))
        with TestClient(app) as client:
            self.assertEqual(client.post("/v1/chat/completions", content="nope").status_code, 400)
            self.assertEqual(client.post("/v1/chat/completions", json={"model":"missing", "messages":[]}).status_code, 400)

    def test_rate_limiter_window(self):
        limiter = WindowLimiter(2)
        self.assertTrue(limiter.allow("a", now=0))
        self.assertTrue(limiter.allow("a", now=1))
        self.assertFalse(limiter.allow("a", now=2))
        self.assertTrue(limiter.allow("a", now=61))

    def test_config_rejects_unknown_provider(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"providers":{}, "routes":{"x":["missing"]}}))
            with self.assertRaises(ConfigurationError):
                Settings.from_file(path)

    def test_config_rejects_credentials_embedded_in_provider_url(self):
        import tempfile
        from pathlib import Path
        raw = {"providers": {"p": {"kind": "openai", "base_url": "https://user:pass@example.test/v1", "models": {"x": "y"}}}, "routes": {"x": ["p"]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad-url.json"
            path.write_text(json.dumps(raw))
            with self.assertRaises(ConfigurationError):
                Settings.from_file(path)

    def test_invalid_upstream_json_shape_returns_safe_error(self):
        app = create_app(settings(httpx.MockTransport(lambda _: httpx.Response(200, json=["not", "an", "object"]))))
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={"model": "test-model", "messages": []})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "invalid_upstream_response")

    def test_ollama_non_stream_is_normalized_to_openai_response(self):
        def handler(request):
            self.assertEqual(request.url.path, "/api/chat")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "qwen-local")
            return httpx.Response(200, json={
                "message": {"role": "assistant", "content": "hello from local"},
                "prompt_eval_count": 5,
                "eval_count": 3,
                "done": True,
            })

        provider = Provider("ollama-local", "ollama", "http://ollama.example", {"local": "qwen-local"})
        configured = Settings(
            providers={"ollama-local": provider}, routes={"local": ("ollama-local",)},
            retries=0, transport=httpx.MockTransport(handler),
        )
        app = create_app(configured)
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={"model": "local", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["model"], "local")
            self.assertEqual(body["choices"][0]["message"]["content"], "hello from local")
            self.assertEqual(body["usage"]["total_tokens"], 8)

    def test_ollama_stream_is_translated_to_openai_sse(self):
        async def handler(request):
            self.assertTrue(json.loads(request.content)["stream"])
            return httpx.Response(200, content=(
                b'{"message":{"role":"assistant","content":"hello"},"done":false}\n'
                b'{"message":{"role":"assistant","content":" world"},"done":true,"prompt_eval_count":2,"eval_count":2}\n'
            ), headers={"content-type": "application/x-ndjson"})

        provider = Provider("ollama-local", "ollama", "http://ollama.example", {"local": "qwen-local"})
        configured = Settings(
            providers={"ollama-local": provider}, routes={"local": ("ollama-local",)},
            retries=0, transport=httpx.MockTransport(handler),
        )
        app = create_app(configured)
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={"model": "local", "stream": True, "messages": []})
            self.assertEqual(response.status_code, 200)
            self.assertIn('"content": "hello"', response.text)
            self.assertIn('"content": " world"', response.text)
            self.assertIn('"finish_reason": "stop"', response.text)
            self.assertTrue(response.text.endswith("data: [DONE]\n\n"))
            usage = app.state.usage.snapshot()["ollama-local"]
            self.assertEqual(usage["prompt_tokens"], 2)
            self.assertEqual(usage["completion_tokens"], 2)


if __name__ == "__main__":
    unittest.main()

