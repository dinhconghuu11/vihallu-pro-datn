"""Object storage abstraction for batch CSV inputs & outputs (MinIO/S3 + local mock)."""
from __future__ import annotations

import io
import threading
from typing import Iterator, Protocol


class ObjectStorage(Protocol):
    def put_bytes(self, key: str, data: bytes, content_type: str = "text/csv; charset=utf-8") -> str:
        ...

    def get_bytes(self, key: str) -> bytes:
        ...

    def iter_lines(self, key: str, encoding: str = "utf-8-sig") -> Iterator[str]:
        """Yield lines lazily without materializing all parsed rows in RAM."""
        ...

    def exists(self, key: str) -> bool:
        ...

    def health_check(self) -> bool:
        ...


class InMemoryObjectStorage:
    """Thread-safe in-memory object store for Stage 1 CPU tests."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def put_bytes(self, key: str, data: bytes, content_type: str = "text/csv; charset=utf-8") -> str:
        with self._lock:
            self._objects[key] = data
        return key

    def get_bytes(self, key: str) -> bytes:
        with self._lock:
            if key not in self._objects:
                raise FileNotFoundError(f"Object not found: {key}")
            return self._objects[key]

    def iter_lines(self, key: str, encoding: str = "utf-8-sig") -> Iterator[str]:
        raw = self.get_bytes(key)
        stream = io.TextIOWrapper(io.BytesIO(raw), encoding=encoding, newline="")
        try:
            for line in stream:
                yield line
        finally:
            stream.close()

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._objects

    def health_check(self) -> bool:
        return True


class S3MinioObjectStorage:
    """S3-compatible MinIO object storage adapter with streaming line iteration."""

    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool = False,
    ) -> None:
        import boto3
        from botocore.client import Config

        scheme = "https" if secure else "http"
        endpoint_url = endpoint if endpoint.startswith("http") else f"{scheme}://{endpoint}"
        self._bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )

    def put_bytes(self, key: str, data: bytes, content_type: str = "text/csv; charset=utf-8") -> str:
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )
        return key

    def get_bytes(self, key: str) -> bytes:
        resp = self._client.get_object(Bucket=self._bucket, Key=key)
        return bytes(resp["Body"].read())

    def iter_lines(self, key: str, encoding: str = "utf-8-sig") -> Iterator[str]:
        resp = self._client.get_object(Bucket=self._bucket, Key=key)
        body = resp["Body"]
        try:
            for idx, raw_line in enumerate(body.iter_lines()):
                decoded = raw_line.decode(encoding if idx == 0 else "utf-8")
                yield decoded + "\n"
        finally:
            body.close()

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception:
            return False

    def health_check(self) -> bool:
        try:
            self._client.head_bucket(Bucket=self._bucket)
            return True
        except Exception:
            return False


def create_object_storage(
    *,
    minio_endpoint: str | None,
    minio_access_key: str | None,
    minio_secret_key: str | None,
    minio_bucket: str = "vihallu-batches",
    minio_secure: bool = False,
) -> ObjectStorage:
    if minio_endpoint and minio_access_key and minio_secret_key:
        return S3MinioObjectStorage(
            endpoint=minio_endpoint,
            access_key=minio_access_key,
            secret_key=minio_secret_key,
            bucket=minio_bucket,
            secure=minio_secure,
        )
    return InMemoryObjectStorage()
