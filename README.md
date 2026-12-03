# InfinityRoute

InfinityRoute is a small, self-hosted gateway that exposes an OpenAI-compatible chat-completions endpoint and routes configured model aliases through an ordered provider chain. The first MVP supports OpenAI-compatible HTTP providers and Ollama, bounded retries for transient upstream failures, fallback, streaming, a local request limit, and a token-usage ledger.

It uses only provider APIs and credentials that the operator is authorized to use. It does not discover or bypass free quotas, impersonate clients, or store provider keys in the configuration file.

## What it solves

Applications often need a stable local endpoint while a developer switches between a local Ollama model and a hosted provider. InfinityRoute gives an app a configured alias such as `local-small`, then selects the provider order from a local JSON file. The caller never supplies a provider URL.

## MVP scope

- `POST /v1/chat/completions` with OpenAI-compatible request and response shapes.
- `GET /v1/models` lists only configured aliases.
- OpenAI-compatible upstream and Ollama `/api/chat` adapters.
- Ordered failover on transient network errors and HTTP 408/429/5xx responses.
- Bounded retries and per-process rate limiting.
- OpenAI-style server-sent events for successful streaming requests.
- In-memory request and provider-reported token counters; prompt contents and credentials are not logged. Ollama streaming usage is captured from its final NDJSON record; OpenAI-compatible streaming usage is not inferred.
- Optional gateway and admin bearer keys supplied through environment variables.

## Install and run

Python 3.11+ is required. Install from this directory:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
cp config/routes.example.json config/routes.json
```

Set credentials only in the process environment. The example config references `OPENAI_API_KEY` but does not contain a key:

```bash
export OPENAI_API_KEY='your-authorized-provider-key'
export INFINITYROUTE_GATEWAY_API_KEY='a-long-local-client-key'
export INFINITYROUTE_ADMIN_API_KEY='a-separate-admin-key'
infinityroute
```

The server binds to `127.0.0.1:8080`. Keep it local unless you configure authentication and place it behind an appropriately secured network boundary.

Example client call:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $INFINITYROUTE_GATEWAY_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-small","messages":[{"role":"user","content":"Say hello."}]}'
```

For an Ollama route, install and run Ollama yourself and make sure the configured model is present. If the local provider fails, the sample route can fall back to the configured OpenAI-compatible provider. That fallback can incur provider charges under the user's own account.

## Admin usage

`GET /admin/usage` requires `INFINITYROUTE_ADMIN_API_KEY`. The MVP reports request counts and token counts returned by providers. It intentionally labels cost tracking as unconfigured; no pricing is guessed.

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests use an in-memory HTTP transport. They do not contact OpenAI, Ollama, or other live services and do not constitute provider certification.

## Competitive position

LiteLLM and Portkey provide broader provider catalogs and production features; OmniRoute and 9Router target broad provider routing and client integrations. InfinityRoute's MVP is deliberately smaller: local JSON configuration, OpenAI-compatible API shape, Ollama plus a generic OpenAI-compatible adapter, and auditable transient-only failover. No matched performance or reliability benchmark has been run, and this project does not claim to outperform those systems.

## Limitations

- No web dashboard, persistent database, distributed rate limiting, or pricing catalog yet.
- Usage counters reset when the process restarts.
- OpenAI-compatible streaming usage counts are not currently derived from upstream stream trailers.
- The in-memory limiter is per process and should not be treated as a shared production quota service.
- An upstream stream that fails after bytes have been sent cannot be transparently retried.
- The OpenAI-compatible adapter forwards request fields; provider-specific capabilities may differ.
- Anthropic adapter, provider quota polling, and multi-tenant credential storage are not implemented.

## Security

Provider secrets are read from environment variables. Do not commit `.env` files or real credentials. Logs contain provider names, status codes and durations, never prompts or API keys. The default bind is loopback. See [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
