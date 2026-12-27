"""Small, explicit clients for private test servers. No ambient OpenAI credentials."""

import json
import os
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("use the final endpoint directly")


def headers_for(url, key, *, websocket=False):
    schemes = ("ws", "wss") if websocket else ("http", "https")
    parts = urlsplit(url)
    if (
        parts.scheme not in schemes
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or any(c.isspace() for c in url)
        or parts.port == 0
    ):
        raise ValueError(
            f"provide a {schemes[0]} or {schemes[1]} endpoint without credentials or query"
        )
    headers = {}
    token = os.environ.get(key)
    if token:
        if parts.scheme != schemes[1] and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("use TLS for a remote authenticated endpoint")
        headers["Authorization"] = "Bearer " + token
    return headers


def post(url, body, key, timeout=120):
    headers = headers_for(url, key)
    headers["Content-Type"] = "application/json"
    request = Request(url, data=json.dumps(body, allow_nan=False).encode(), headers=headers)
    return build_opener(_NoRedirect()).open(request, timeout=timeout)
