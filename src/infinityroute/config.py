"""Configuration loading and validation. Secrets are referenced by environment-variable name."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


class ConfigurationError(ValueError):
    """Raised when the local route configuration is invalid."""


@dataclass(frozen=True)
class Provider:
    name: str
    kind: str
    base_url: str
    models: dict[str, str]
    api_key_env: str | None = None


@dataclass(frozen=True)
class Settings:
    providers: dict[str, Provider]
    routes: dict[str, tuple[str, ...]]
    timeout_seconds: float = 30.0
    retries: int = 1
    retry_backoff_seconds: float = 0.15
    requests_per_minute: int = 120
    gateway_api_key_env: str | None = None
    admin_api_key_env: str | None = None
    transport: Any = None

    @classmethod
    def from_file(cls, path: str | Path) -> "Settings":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Could not read route configuration: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigurationError("Configuration root must be a JSON object")

        raw_providers = raw.get("providers")
        raw_routes = raw.get("routes")
        if not isinstance(raw_providers, dict) or not isinstance(raw_routes, dict):
            raise ConfigurationError("Configuration requires object fields 'providers' and 'routes'")

        providers: dict[str, Provider] = {}
        for name, item in raw_providers.items():
            if not isinstance(item, dict):
                raise ConfigurationError(f"Provider {name!r} must be an object")
            kind = item.get("kind")
            if kind not in {"openai", "ollama"}:
                raise ConfigurationError(f"Provider {name!r} kind must be 'openai' or 'ollama'")
            base_url = item.get("base_url")
            models = item.get("models")
            if not isinstance(base_url, str):
                raise ConfigurationError(f"Provider {name!r} needs an http(s) base_url")
            parsed_url = urlsplit(base_url)
            if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname or parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
                raise ConfigurationError(f"Provider {name!r} base_url must be an http(s) URL without credentials, query, or fragment")
            if not isinstance(models, dict) or not models or not all(
                isinstance(k, str) and isinstance(v, str) and k and v for k, v in models.items()
            ):
                raise ConfigurationError(f"Provider {name!r} needs a non-empty string model map")
            key_env = item.get("api_key_env")
            if key_env is not None and (not isinstance(key_env, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key_env)):
                raise ConfigurationError(f"Provider {name!r} api_key_env must be an environment-variable name in uppercase format")
            providers[name] = Provider(name, kind, base_url.rstrip("/"), models, key_env)

        routes: dict[str, tuple[str, ...]] = {}
        for alias, chain in raw_routes.items():
            if not isinstance(alias, str) or not alias or not isinstance(chain, list) or not chain:
                raise ConfigurationError("Each route must map a non-empty model alias to a provider list")
            if not all(isinstance(provider, str) and provider in providers for provider in chain):
                raise ConfigurationError(f"Route {alias!r} references an unknown provider")
            if any(alias not in providers[provider].models for provider in chain):
                raise ConfigurationError(f"Every provider in route {alias!r} must map that model alias")
            routes[alias] = tuple(chain)

        policy = raw.get("policy", {})
        if not isinstance(policy, dict):
            raise ConfigurationError("'policy' must be an object")
        timeout = policy.get("timeout_seconds", 30)
        retries = policy.get("retries", 1)
        backoff = policy.get("retry_backoff_seconds", 0.15)
        rpm = policy.get("requests_per_minute", 120)
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ConfigurationError("timeout_seconds must be positive")
        if not isinstance(retries, int) or retries < 0 or retries > 5:
            raise ConfigurationError("retries must be an integer between 0 and 5")
        if not isinstance(backoff, (int, float)) or not math.isfinite(backoff) or backoff < 0:
            raise ConfigurationError("retry_backoff_seconds must be non-negative")
        if not isinstance(rpm, int) or rpm < 0:
            raise ConfigurationError("requests_per_minute must be a non-negative integer")

        auth = raw.get("auth", {})
        if not isinstance(auth, dict):
            raise ConfigurationError("'auth' must be an object")
        gateway_key_env = auth.get("gateway_api_key_env")
        admin_key_env = auth.get("admin_api_key_env")
        for field_name, value in (("gateway_api_key_env", gateway_key_env), ("admin_api_key_env", admin_key_env)):
            if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", value)):
                raise ConfigurationError(f"{field_name} must be an environment-variable name in uppercase format")
        return cls(
            providers=providers,
            routes=routes,
            timeout_seconds=float(timeout),
            retries=retries,
            retry_backoff_seconds=float(backoff),
            requests_per_minute=rpm,
            gateway_api_key_env=gateway_key_env,
            admin_api_key_env=admin_key_env,
        )

    def secret(self, env_name: str | None) -> str | None:
        return os.environ.get(env_name) if env_name else None
