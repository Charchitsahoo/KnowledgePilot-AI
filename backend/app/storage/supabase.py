"""Supabase Storage over its REST API (httpx; no SDK).

The bucket must be **private**. The backend authenticates with the project's secret
(service-role) key, which is sent only in headers and never logged. Users never get direct
bucket URLs: downloads go through the backend's authenticated, owner-scoped endpoint.
"""

from __future__ import annotations

import logging
from urllib.parse import quote

import httpx

from app.storage.base import StorageError

logger = logging.getLogger(__name__)


class SupabaseStorage:
    def __init__(
        self,
        url: str,
        service_key: str,
        bucket: str,
        *,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._bucket = bucket
        self._http = httpx.Client(
            base_url=f"{url.rstrip('/')}/storage/v1",
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={"Authorization": f"Bearer {service_key}", "apikey": service_key},
            transport=transport,
        )

    def _path(self, key: str) -> str:
        return f"/object/{quote(self._bucket)}/{quote(key)}"

    def _call(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        try:
            resp = self._http.request(method, path, **kwargs)  # type: ignore[arg-type]
        except httpx.HTTPError as exc:
            logger.warning("storage %s failed: %s", method, type(exc).__name__)
            raise StorageError("Storage is unreachable") from exc
        if resp.status_code >= 400:
            logger.warning(
                "storage %s status=%s detail=%s", method, resp.status_code, resp.text[:300]
            )
            raise StorageError(f"Storage rejected the request ({resp.status_code})")
        return resp

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._call(
            "POST",
            self._path(key),
            content=data,
            headers={
                "content-type": content_type,
                "x-upsert": "false",
                "cache-control": "private, max-age=0",
            },
        )

    def get(self, key: str) -> bytes:
        return self._call("GET", self._path(key)).content

    def delete(self, keys: list[str]) -> None:
        if keys:
            self._call("DELETE", f"/object/{quote(self._bucket)}", json={"prefixes": keys})

    def close(self) -> None:
        self._http.close()
