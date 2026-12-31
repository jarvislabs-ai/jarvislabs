"""Subscription resource: plan usage, wallet overflow, and billing portal."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from jarvislabs.constants import MODELS_API_URL
from jarvislabs.exceptions import NotFoundError
from jarvislabs.models import SubscriptionUsage

if TYPE_CHECKING:
    from jarvislabs.transport import Transport


class Subscription:
    """The account's Models API subscription."""

    def __init__(self, transport: Transport) -> None:
        """Initialize the subscription resource with an API transport."""
        self._t = transport

    def usage(self) -> SubscriptionUsage | None:
        """Return account plan usage, or None when no subscription is active."""
        try:
            resp = self._t.request("GET", "subscription/usage", base_url=MODELS_API_URL)
        except NotFoundError:
            return None
        return SubscriptionUsage.model_validate(resp)

    def set_use_balance(self, on: bool) -> bool:
        """Set whether wallet balance covers requests past plan limits.

        Raises:
            NotFoundError: The account has never subscribed.
        """
        resp = self._t.request("PUT", "subscription/use_balance", json={"enabled": on})
        return cast("dict[str, bool]", resp)["use_balance"]

    def portal_url(self) -> str:
        """Return a short-lived billing portal URL for managing the subscription.

        Raises:
            NotFoundError: The account has never subscribed.
        """
        return cast("dict[str, str]", self._t.request("POST", "subscription/portal"))["url"]
