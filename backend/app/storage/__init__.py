"""Private object storage for original uploads (optional; see ``create_storage``)."""

from app.storage.base import ObjectStorage, StorageError, new_storage_key
from app.storage.supabase import SupabaseStorage

__all__ = ["ObjectStorage", "StorageError", "SupabaseStorage", "new_storage_key"]
