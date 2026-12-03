"""Command-line entry point."""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from .config import ConfigurationError, Settings


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="infinityroute",
        description="Run the self-hosted OpenAI-compatible gateway using a local route configuration.",
    )
    parser.add_argument("--config", default=os.environ.get("INFINITYROUTE_CONFIG", "config/routes.json"),
                        help="JSON configuration path (default: INFINITYROUTE_CONFIG or config/routes.json)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address; defaults to localhost")
    parser.add_argument("--port", type=int, default=8080, help="listen port")
    parser.add_argument("--check", action="store_true", help="validate configuration and exit")
    args = parser.parse_args()
    try:
        Settings.from_file(args.config)
    except ConfigurationError as exc:
        print(f"InfinityRoute configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if args.check:
        print(f"Configuration valid: {args.config}")
        return
    uvicorn.run("infinityroute.cli:application", host=args.host, port=args.port, factory=True)


def application():
    from .gateway import create_app
    return create_app()
