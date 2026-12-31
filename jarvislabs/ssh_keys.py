"""SSH key resource."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.models import SSHKey
from jarvislabs.responses import _backend_msg, _normalize_success

if TYPE_CHECKING:
    from jarvislabs.transport import Transport


class SSHKeys:
    """Manage SSH keys."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def list(self) -> list[SSHKey]:
        resp = self._t.request("GET", "ssh/")
        return [SSHKey(**item) for item in resp]

    def ssh_ids(self, key_ids: list[str]) -> list[int]:
        """The numeric IDs a create request sends for these key IDs. Each must be on the account."""
        ids_by_key = {key.key_id: key.ssh_id for key in self.list()}
        unknown = [key_id for key_id in key_ids if key_id not in ids_by_key]
        if unknown:
            raise NotFoundError(f"SSH key {', '.join(unknown)} not found. Check the ID with: jl ssh-key list")
        ssh_ids = [ids_by_key[key_id] for key_id in key_ids]
        if None in ssh_ids:
            # An older backend would ignore the choice and install every key.
            raise ValidationError("Choosing SSH keys for an instance is not supported by the server yet.")
        return ssh_ids

    def add(self, ssh_key: str, key_name: str) -> bool:
        resp = self._t.request("POST", "ssh/", json={"ssh_key": ssh_key, "key_name": key_name})
        if not _normalize_success(resp):
            raise APIError(0, f"Failed to add SSH key: {_backend_msg(resp)}")
        return True

    def remove(self, key_id: str) -> bool:
        resp = self._t.request("DELETE", f"ssh/{key_id}")
        if not _normalize_success(resp):
            raise APIError(0, f"Failed to remove SSH key: {_backend_msg(resp)}")
        return True
