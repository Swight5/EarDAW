"""Keeps websites away from the studio.

The studio has no password, because only this computer can reach it. But every website that is open in a browser here runs on
this computer too. So each request has to show that it comes from the studio's own page:

- The address it was sent to must be one of ours. Otherwise a website could point its own name at 127.0.0.1 (DNS rebinding).
- The page it comes from, which browsers always name truthfully, must be ours. This also covers WebSockets, for which browsers
  apply no same-origin rule at all.
- Anything that changes something needs a header that no website can send to another one without asking first.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import MutableMapping
from typing import Any

LARGEST_BODY = 64 * 1024
Asgi = Any


def headers_for(port: int) -> dict[str, str]:
    sockets = f"ws://127.0.0.1:{port} ws://localhost:{port}"
    return {
        "content-security-policy": f"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self' {sockets}; "
        "media-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "cross-origin-resource-policy": "same-origin",
        "cross-origin-opener-policy": "same-origin",
        "referrer-policy": "no-referrer",
        "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    }


def codespace(port: int) -> str | None:
    """The one address under which GitHub Codespaces shows this port. GitHub asks for a login there, unless the owner makes the port public."""
    name, domain = os.environ.get("CODESPACE_NAME", ""), os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "")
    if os.environ.get("CODESPACES") != "true" or not re.fullmatch(r"[a-z0-9-]+", name) or not re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", domain):
        return None
    return f"{name}-{port}.{domain}"


class Guard:
    def __init__(self, app: Asgi, port: int):
        self.app = app
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins = {f"http://{h}" for h in self.hosts}
        if outside := codespace(port):
            self.hosts.add(outside)
            self.origins.add(f"https://{outside}")
        self.headers = [(k.encode(), v.encode()) for k, v in headers_for(port).items()]

    def refusal(self, scope: MutableMapping[str, Any]) -> tuple[int, str] | None:
        """Why this request is not answered."""
        head: dict[str, list[str]] = {}
        for k, v in scope["headers"]:
            head.setdefault(k.decode("latin-1").lower(), []).append(v.decode("latin-1"))

        def one(name: str) -> str | None:
            there = head.get(name)
            return None if there is None else there[0] if len(there) == 1 else ""

        if one("host") not in self.hosts:
            return 403, "this address does not belong to the studio"
        origin, page = one("origin"), scope["type"] == "http" and not scope["path"].startswith("/api/")
        if scope["type"] == "websocket":
            return None if origin in self.origins else (403, "only the studio's own page may connect")
        if origin is not None and origin not in self.origins:
            return 403, "only the studio's own page may ask"
        if not page and one("sec-fetch-site") not in (None, "same-origin", "none"):
            return 403, "only the studio's own page may ask"
        if scope["method"] not in ("GET", "HEAD"):
            if origin is None or one("x-stemsight") != "studio":
                return 403, "only the studio's own page may do that"
            if (one("content-type") or "").split(";")[0].strip() != "application/json":
                return 415, "send JSON"
            size = one("content-length") or ""
            if not size.isdigit():
                return 411, "say how long the request is"
            if int(size) > LARGEST_BODY:
                return 413, "the request is too large"
        return None

    async def __call__(self, scope: MutableMapping[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        why = self.refusal(scope)
        if scope["type"] == "websocket":
            if why:
                await receive()
                return await send({"type": "websocket.close", "code": 1008, "reason": why[1]})
            return await self.app(scope, receive, send)

        async def answer(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                ours = {k for k, _ in self.headers}
                message["headers"] = [*((k, v) for k, v in message.get("headers", []) if k.lower() not in ours), *self.headers]
            await send(message)

        if why:
            body = json.dumps({"error": why[1], "code": "refused"}).encode()
            await answer({"type": "http.response.start", "status": why[0], "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), (b"connection", b"close")]})
            return await send({"type": "http.response.body", "body": body})
        await self.app(scope, receive, answer)
