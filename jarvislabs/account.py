"""Account resource: balance, user info, resource metrics, catalog views."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from jarvislabs.constants import REGION_URLS
from jarvislabs.models import (
    ApiKey,
    Balance,
    CreatedApiKey,
    ResourceMetrics,
    ServerMetaGPU,
    ServerMetaResponse,
    Template,
    UserInfo,
)
from jarvislabs.responses import _normalize_success

if TYPE_CHECKING:
    from jarvislabs.transport import Transport


class Account:
    """Balance, user info, and resource metrics."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def balance(self) -> Balance:
        resp = self._t.request("GET", "users/balance")
        return Balance(**resp)

    def user_info(self) -> UserInfo:
        resp = self._t.request("GET", "users/user_info")
        return UserInfo(**resp)

    def create_api_key(self, name: str, kind: Literal["payg", "subscription"]) -> CreatedApiKey:
        """Create a named API key on the account (returned with its secret).

        Args:
            kind: "subscription" (plan billing) or "payg" (wallet billing).

        Raises:
            APIError: Name already exists (409) or active key cap reached (429).
        """
        resp = self._t.request("POST", "users/api_keys", json={"name": name, "kind": kind})
        return CreatedApiKey.model_validate(resp)

    def list_api_keys(self, kind: Literal["payg", "subscription"] | None = None) -> list[ApiKey]:
        """Return active API keys, newest first, without their secrets."""
        resp = self._t.request("GET", "users/api_keys", params={"kind": kind} if kind else None)
        return [ApiKey.model_validate(key) for key in resp]

    def revoke_api_key(self, key_id: str) -> None:
        """Revoke an active API key.

        Raises:
            NotFoundError: No key with this ID exists on the account.
        """
        self._t.request("DELETE", f"users/api_keys/{key_id}")

    def resource_metrics(self) -> ResourceMetrics:
        resp = self._t.request("GET", "misc/resource_metrics")
        return ResourceMetrics(**resp)

    def templates(self) -> list[Template]:
        resp = self._t.request("GET", "misc/frameworks")
        return [Template(**t) for t in resp.get("frameworks", [])]

    def gpu_availability(self) -> list[ServerMetaGPU]:
        """GPU types, pricing, and current availability for new creates."""
        return self.gpu_availability_from(self.resources())

    def gpu_availability_from(self, meta: ServerMetaResponse) -> list[ServerMetaGPU]:
        """Build GPU availability rows from a server_meta response already in memory."""
        return [gpu for gpu in meta.server_meta if gpu.region in REGION_URLS]

    def resources(self) -> ServerMetaResponse:
        """Fetch the backend resource catalog used by jl resources."""
        resp = self._t.request("GET", "misc/server_meta")
        return ServerMetaResponse(**resp)

    def currency(self) -> str:
        """Return 'INR' or 'USD' based on user's payment location."""
        resp = self._t.request("GET", "misc/")
        return "INR" if _normalize_success(resp) else "USD"
