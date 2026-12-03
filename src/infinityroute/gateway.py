"""OpenAI-compatible API with local route configuration and bounded provider failover."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from threading import Lock
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import ConfigurationError, Provider, Settings

logger = logging.getLogger("infinityroute")
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


class UpstreamFailure(Exception):
    def __init__(self, provider: str, status_code: int, message: str):
        self.provider = provider
        self.status_code = status_code
        self.message = message
        super().__init__(message)


class UsageLedger:
    """In-memory counters only; prompt and completion text are never recorded."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests: dict[str, dict[str, int]] = defaultdict(
            lambda: {"requests": 0, "successes": 0, "failures": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )

    def record(self, provider: str, ok: bool, usage: dict[str, Any] | None = None) -> None:
        usage = usage or {}
        with self._lock:
            row = self._requests[provider]
            row["requests"] += 1
            row["successes" if ok else "failures"] += 1
            row["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            row["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {key: dict(value) for key, value in self._requests.items()}


class WindowLimiter:
    """Single-process fixed-window request limiter, keyed by the direct client address."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._lock = Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit == 0:
            return True
        if now is None:
            now = time.monotonic()
        cutoff = now - 60
        with self._lock:
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            return True


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": "server_error", "code": code}},
    )


def _upstream_url(provider: Provider) -> str:
    if provider.kind == "ollama":
        return f"{provider.base_url}/api/chat"
    suffix = "/chat/completions" if provider.base_url.endswith("/v1") else "/v1/chat/completions"
    return f"{provider.base_url}{suffix}"


def _provider_payload(provider: Provider, alias: str, payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result["model"] = provider.models[alias]
    if provider.kind == "ollama":
        result.pop("n", None)
        result.pop("user", None)
        result.pop("logprobs", None)
        result.pop("top_logprobs", None)
        result.setdefault("options", {})
    return result


def _headers(settings: Settings, provider: Provider, streaming: bool) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    api_key = settings.secret(provider.api_key_env)
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    if streaming:
        headers["accept"] = "text/event-stream, application/x-ndjson"
    return headers


def _openai_response(provider: Provider, alias: str, data: dict[str, Any]) -> dict[str, Any]:
    result = dict(data)
    result["model"] = alias
    return result


def _ollama_response(provider: Provider, alias: str, data: dict[str, Any]) -> dict[str, Any]:
    message = data.get("message") or {}
    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    completion_tokens = int(data.get("eval_count") or 0)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": alias,
        "choices": [{
            "index": 0,
            "message": {"role": message.get("role", "assistant"), "content": message.get("content", "")},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _usage(data: dict[str, Any]) -> dict[str, Any]:
    usage = data.get("usage") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


async def _choose_response(
    client: httpx.AsyncClient,
    settings: Settings,
    alias: str,
    payload: dict[str, Any],
) -> tuple[Provider, httpx.Response]:
    last_error: UpstreamFailure | None = None
    for provider_id in settings.routes[alias]:
        provider = settings.providers[provider_id]
        for attempt in range(settings.retries + 1):
            outgoing = _provider_payload(provider, alias, payload)
            if provider.api_key_env and not settings.secret(provider.api_key_env):
                last_error = UpstreamFailure(provider.name, 503, f"Missing configured credential {provider.api_key_env}")
                break
            try:
                request = client.build_request(
                    "POST", _upstream_url(provider), json=outgoing,
                    headers=_headers(settings, provider, bool(payload.get("stream"))),
                )
                response = await client.send(request, stream=True)
                if response.status_code < 400:
                    return provider, response
                await response.aread()
                status = response.status_code
                await response.aclose()
                last_error = UpstreamFailure(provider.name, status, f"Provider {provider.name} returned HTTP {status}")
                if status in TRANSIENT_STATUS and attempt < settings.retries:
                    await asyncio.sleep(settings.retry_backoff_seconds * (2 ** attempt))
                    continue
                if status not in TRANSIENT_STATUS:
                    raise last_error
                break
            except httpx.TimeoutException as exc:
                last_error = UpstreamFailure(provider.name, 504, f"Provider {provider.name} timed out")
                if attempt < settings.retries:
                    await asyncio.sleep(settings.retry_backoff_seconds * (2 ** attempt))
                    continue
                break
            except httpx.RequestError as exc:
                last_error = UpstreamFailure(provider.name, 502, f"Provider {provider.name} request failed: {type(exc).__name__}")
                if attempt < settings.retries:
                    await asyncio.sleep(settings.retry_backoff_seconds * (2 ** attempt))
                    continue
                break
    if last_error:
        raise last_error
    raise UpstreamFailure("unknown", 502, "No configured provider could handle the request")


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        path = os.environ.get("INFINITYROUTE_CONFIG", "config/routes.json")
        settings = Settings.from_file(path)
    app = FastAPI(title="InfinityRoute", version="0.1.0")
    app.state.settings = settings
    app.state.usage = UsageLedger()
    app.state.limiter = WindowLimiter(settings.requests_per_minute)

    def authorized(request: Request, env_name: str | None) -> bool:
        expected = settings.secret(env_name)
        if not expected:
            return False
        supplied = request.headers.get("authorization", "")
        return supplied.startswith("Bearer ") and supplied[7:] == expected

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "infinityroute"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [
            {"id": alias, "object": "model", "created": 0, "owned_by": "infinityroute"}
            for alias in sorted(settings.routes)
        ]}

    @app.get("/admin/usage")
    async def usage(request: Request) -> Any:
        if not authorized(request, settings.admin_api_key_env):
            return _error(401, "Admin access is not configured or the bearer key is invalid", "unauthorized")
        return {"providers": app.state.usage.snapshot(), "cost_tracking": "not_configured"}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        if settings.gateway_api_key_env and not authorized(request, settings.gateway_api_key_env):
            return _error(401, "Invalid gateway bearer key", "unauthorized")
        client_host = request.client.host if request.client else "unknown"
        if not app.state.limiter.allow(client_host):
            return _error(429, "Local request rate limit exceeded", "rate_limit_exceeded")
        try:
            payload = await request.json()
        except Exception:
            return _error(400, "Request body must be valid JSON", "invalid_request_error")
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            return _error(400, "Expected a JSON object with a messages array", "invalid_request_error")
        alias = payload.get("model")
        if not isinstance(alias, str) or alias not in settings.routes:
            return _error(400, "Unknown model alias; check GET /v1/models", "model_not_found")

        client = httpx.AsyncClient(timeout=settings.timeout_seconds, transport=settings.transport)
        started = time.monotonic()
        try:
            provider, response = await _choose_response(client, settings, alias, payload)
        except UpstreamFailure as exc:
            app.state.usage.record(exc.provider, False)
            await client.aclose()
            logger.info("request failed provider=%s status=%s duration_ms=%d", exc.provider, exc.status_code, int((time.monotonic()-started)*1000))
            return _error(502 if exc.status_code >= 500 else exc.status_code, exc.message, "upstream_error")

        if payload.get("stream"):
            if provider.kind == "openai":
                async def openai_stream() -> AsyncIterator[bytes]:
                    completed = False
                    try:
                        async for chunk in response.aiter_raw():
                            yield chunk
                        completed = True
                    finally:
                        app.state.usage.record(provider.name, completed)
                        await response.aclose()
                        await client.aclose()
                return StreamingResponse(openai_stream(), media_type="text/event-stream", headers={"cache-control": "no-cache"})
            async def ollama_stream() -> AsyncIterator[str]:
                stream_id = f"chatcmpl-{uuid.uuid4().hex}"
                created = int(time.time())
                completed = False
                usage_info: dict[str, int] = {}
                try:
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        item = json.loads(line)
                        content = (item.get("message") or {}).get("content", "")
                        if content:
                            chunk = {"id": stream_id, "object": "chat.completion.chunk", "created": created, "model": alias,
                                     "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}
                            yield f"data: {json.dumps(chunk)}\n\n"
                        if item.get("done"):
                            completed = True
                            usage_info = {
                                "prompt_tokens": int(item.get("prompt_eval_count") or 0),
                                "completion_tokens": int(item.get("eval_count") or 0),
                            }
                            finish = {"id": stream_id, "object": "chat.completion.chunk", "created": created, "model": alias,
                                      "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                            yield f"data: {json.dumps(finish)}\n\ndata: [DONE]\n\n"
                finally:
                    app.state.usage.record(provider.name, completed, usage_info)
                    await response.aclose()
                    await client.aclose()
            return StreamingResponse(ollama_stream(), media_type="text/event-stream", headers={"cache-control": "no-cache"})

        try:
            raw = await response.aread()
            data = json.loads(raw)
            await response.aclose()
            if not isinstance(data, dict):
                raise ValueError("Upstream JSON response must be an object")
            result = _openai_response(provider, alias, data) if provider.kind == "openai" else _ollama_response(provider, alias, data)
            app.state.usage.record(provider.name, True, _usage(result))
            logger.info("request completed provider=%s duration_ms=%d", provider.name, int((time.monotonic()-started)*1000))
            return JSONResponse(result)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as exc:
            app.state.usage.record(provider.name, False)
            return _error(502, f"Provider {provider.name} returned an invalid response", "invalid_upstream_response")
        finally:
            await response.aclose()
            await client.aclose()

    return app
