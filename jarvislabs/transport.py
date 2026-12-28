"""HTTP transport layer — auth, timeouts, retries, error mapping.

Every API call goes through Transport. client.py never touches httpx directly.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from collections.abc import Iterator

from jarvislabs.constants import (
    DEFAULT_REGION,
    HTTP_TIMEOUT_CONNECT_S,
    HTTP_TIMEOUT_READ_S,
    MAX_RETRIES,
    REGION_URLS,
    RETRY_STATUS_CODES,
)
from jarvislabs.exceptions import APIError, error_from_response

# Only idempotent methods are safe to retry: replaying a POST/PUT/DELETE after a
# timeout can trigger a duplicate operation on the backend.
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
API_VERSION = "2.0"


def _user_agent() -> str:
    """Return the User-Agent string identifying this package version."""
    try:
        pkg_version = version("jarvislabs")
    except PackageNotFoundError:
        pkg_version = "unknown"
    return f"jarvislabs-python/{pkg_version}"


def _api_error(resp: httpx.Response) -> APIError:
    """Map a non-success response to a typed exception."""
    try:
        payload = resp.json()
    except ValueError:
        payload = {}
    return error_from_response(resp.status_code, payload)


class Transport:
    """Thin httpx wrapper with auth, retries, and error mapping."""

    def __init__(self, token: str, base_url: str | None = None) -> None:
        self._base_url = base_url or REGION_URLS[DEFAULT_REGION]
        self._client = httpx.Client(
            timeout=httpx.Timeout(
                connect=HTTP_TIMEOUT_CONNECT_S,
                read=HTTP_TIMEOUT_READ_S,
                write=HTTP_TIMEOUT_READ_S,
                pool=HTTP_TIMEOUT_READ_S,
            ),
            headers={
                "Authorization": f"Bearer {token}",
                "User-Agent": _user_agent(),
                "X-API-Version": API_VERSION,
            },
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        params: dict | None = None,
        files: dict | None = None,
        base_url: str | None = None,
    ) -> dict | list:
        """Send an HTTP request, retrying idempotent calls on transient failures."""
        url = (base_url or self._base_url).rstrip("/") + "/" + path.lstrip("/")
        can_retry = method.upper() in SAFE_METHODS

        for attempt in range(MAX_RETRIES + 1):
            retriable_attempt = can_retry and attempt < MAX_RETRIES
            try:
                resp = self._client.request(method, url, json=json, params=params, files=files)
            except httpx.HTTPError as exc:
                if retriable_attempt:
                    time.sleep(2**attempt)
                    continue
                label = "timed out" if isinstance(exc, httpx.TimeoutException) else "Connection failed"
                raise APIError(0, f"Request {label}: {method} {path}") from exc

            if resp.status_code in RETRY_STATUS_CODES and retriable_attempt:
                time.sleep(2**attempt)  # 1s, 2s, 4s
                continue

            if not resp.is_success:
                raise _api_error(resp)
            return resp.json()

        # The loop always returns or raises on the final attempt; this line only
        # keeps the type checker happy.
        raise AssertionError("unreachable")

    def stream_lines(
        self,
        path: str,
        *,
        method: str = "GET",
        json: dict | None = None,
        params: dict | None = None,
        base_url: str | None = None,
    ) -> Iterator[str]:
        """Open a streaming request and yield response lines as they arrive.

        No retries: a stream is long-lived and replaying it would repeat
        lines. The connection closes when the caller stops iterating.
        """
        with self._stream(method, path, json=json, params=params, base_url=base_url) as resp:
            yield from resp.iter_lines()

    def submit_stream(self, path: str, *, json: dict | None = None, base_url: str | None = None) -> None:
        """POST a streaming request and return as soon as the server accepts it (2xx), without reading the body.

        Raises the mapped error for any other status.
        """
        with self._stream("POST", path, json=json, base_url=base_url):
            pass

    @contextmanager
    def _stream(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        params: dict | None = None,
        base_url: str | None = None,
    ) -> Iterator[httpx.Response]:
        """Open a streaming request and yield the response once a 2xx status arrives.

        Maps error statuses and wraps connection errors, including those raised while the caller reads the body.
        """
        url = (base_url or self._base_url).rstrip("/") + "/" + path.lstrip("/")
        try:
            with self._client.stream(method, url, json=json, params=params) as resp:
                if not resp.is_success:
                    resp.read()  # streamed bodies aren't loaded until asked
                    raise _api_error(resp)
                yield resp
        except httpx.HTTPError as exc:
            label = "timed out" if isinstance(exc, httpx.TimeoutException) else "failed"
            raise APIError(0, f"Stream {label}: {method} {path}") from exc

    def close(self) -> None:
        self._client.close()
