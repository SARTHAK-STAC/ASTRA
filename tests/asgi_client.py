"""Minimal ASGI3 test client supporting multipart uploads without extra dependencies.

Uses ``fastapi.testclient.TestClient`` when ``httpx`` is available; otherwise
invokes the FastAPI ASGI app directly with stdlib ``asyncio``.
"""

from __future__ import annotations

import asyncio
import json as json_mod
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

try:
    from fastapi.testclient import TestClient as _FastAPITestClient
except RuntimeError:
    _FastAPITestClient = None  # type: ignore[assignment]


@dataclass
class SimpleResponse:
    status_code: int
    headers: dict[str, str]
    content: bytes

    def json(self) -> Any:
        return json_mod.loads(self.content.decode("utf-8"))

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


def _encode_multipart(
    *,
    files: dict[str, tuple[str, bytes, str]] | None = None,
    data: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    boundary = f"----astra-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for field_name, field_value in (data or {}).items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
            f"{field_value}\r\n".encode("utf-8")
        )
    for field_name, (filename, content, content_type) in (files or {}).items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class _LocalASGIClient:
    def __init__(self, app: Any) -> None:
        self._app = app

    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        headers: dict[str, str] | None = None,
    ) -> SimpleResponse:
        parts = urlsplit(url)
        query = parts.query
        if params:
            extra_q = urlencode(params, doseq=True)
            query = f"{query}&{extra_q}" if query else extra_q

        body = b""
        req_headers = {k.lower(): v for k, v in (headers or {}).items()}
        if json is not None:
            body = json_mod.dumps(json).encode("utf-8")
            req_headers.setdefault("content-type", "application/json")
        elif files is not None or data is not None:
            body, ctype = _encode_multipart(files=files, data=data)
            req_headers["content-type"] = ctype
        req_headers["content-length"] = str(len(body))
        req_headers.setdefault("host", "127.0.0.1")

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": parts.path,
            "raw_path": parts.path.encode("utf-8"),
            "query_string": query.encode("utf-8"),
            "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in req_headers.items()],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 80),
        }

        async def _call() -> SimpleResponse:
            sent = False
            status_code = 500
            resp_headers: dict[str, str] = {}
            resp_chunks: list[bytes] = []

            async def receive() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                    for k, v in message.get("headers", []):
                        resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
                elif message["type"] == "http.response.body":
                    resp_chunks.append(message.get("body", b""))

            await self._app(scope, receive, send)
            return SimpleResponse(
                status_code=status_code,
                headers=resp_headers,
                content=b"".join(resp_chunks),
            )

        return asyncio.run(_call())

    def get(self, url: str, **kwargs: Any) -> SimpleResponse:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> SimpleResponse:
        return self.request("POST", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> SimpleResponse:
        return self.request("DELETE", url, **kwargs)


def make_client(app: Any) -> Any:
    if _FastAPITestClient is not None:
        return _FastAPITestClient(app, base_url="http://127.0.0.1")
    return _LocalASGIClient(app)
