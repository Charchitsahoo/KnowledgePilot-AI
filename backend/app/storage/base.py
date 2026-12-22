"""Storage interface. Keys are ``<user_id>/<random hex>``: never derived from filenames,
so a user-supplied name can't traverse paths or collide with someone else's object."""

from __future__ import annotations

import uuid
from typing import Protocol


class StorageError(Exception):
    """Storage unreachable or rejected the request. Messages are generic and safe to log."""


class ObjectStorage(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> None: ...

    def get(self, key: str) -> bytes: ...

    def delete(self, keys: list[str]) -> None: ...

    def close(self) -> None: ...


def new_storage_key(user_id: uuid.UUID) -> str:
    return f"{user_id}/{uuid.uuid4().hex}"
