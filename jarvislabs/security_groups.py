"""Security group resource — firewall rules for VMs.

Validation happens server side unless noted. list() returns groups from every
region in one call; changes are routed to the group's own region. The
backend only replaces a group's whole rule list, so add_rule() and
remove_rule() read the current rules, change one, and write them all back.
"""

from __future__ import annotations

import ipaddress
from typing import TYPE_CHECKING

from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.instances import _get_instance
from jarvislabs.models import InstanceSecurityGroups, SecurityGroup, SecurityGroupRule
from jarvislabs.regions import normalize_region, region_base_url
from jarvislabs.responses import _backend_msg, _declared_failure

if TYPE_CHECKING:
    from jarvislabs.transport import Transport

ANYWHERE = "0.0.0.0/0"
_PORT_PROTOCOLS = ("tcp", "udp", "sctp")


class SecurityGroups:
    """Manage security groups, their rules, and the VMs in them."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def list(self) -> list[SecurityGroup]:
        resp = self._t.request("GET", "security-groups/list")
        if not isinstance(resp, list):
            raise APIError(0, "Failed to fetch security groups: unexpected response")
        return [SecurityGroup(**item) for item in resp]

    def get(self, sg_id: str) -> SecurityGroup:
        for group in self.list():
            if _has_id(group, sg_id):
                return group
        raise NotFoundError(f"Security group {sg_id} not found. Check the ID with: jl security-group list")

    def create(self, name: str, region: str) -> SecurityGroup:
        """Create a group that allows all outbound traffic. Add inbound rules before attaching it to a VM."""
        internal_region = normalize_region(region)
        if internal_region is None:
            raise ValidationError("Security group creation requires a region (e.g. 'IN1').")
        resp = self._t.request(
            "POST",
            "security-groups/create",
            json={"name": name, "region": internal_region},
            base_url=region_base_url(internal_region),
        )
        if not isinstance(resp, dict) or "sg_id" not in resp:
            raise APIError(0, f"Failed to create security group: {_backend_msg(resp)}")
        return SecurityGroup(**resp)

    def delete(self, sg_id: str) -> bool:
        """Delete a group. Its VMs keep their other groups; a VM with no other group is open to all traffic.

        A default group cannot be deleted.
        """
        group = self.get(sg_id)
        resp = self._t.request("DELETE", f"security-groups/{group.sg_id}", base_url=region_base_url(group.region))
        if _declared_failure(resp):
            raise APIError(0, f"Failed to delete security group: {_backend_msg(resp)}")
        return True

    def add_rule(
        self,
        sg_id: str,
        *,
        protocol: str,
        cidr: str,
        port: str | None = None,
        direction: str = "ingress",
        description: str | None = None,
    ) -> SecurityGroup:
        """Allow traffic. Applies at once to every VM in the group.

        ``port`` is one port ("22") or a range ("8000-8100"); omit it for all ports.
        ``cidr`` is the source of an ingress rule, or the destination of an egress rule.
        """
        rule = _build_rule(protocol, cidr, port, direction, description)
        group = self.get(sg_id)
        if any(_rule_key(r) == _rule_key(rule) for r in group.rules):
            raise ValidationError("This rule is already in the security group.")
        return self._set_rules(group, [*group.rules, rule])

    def remove_rule(
        self,
        sg_id: str,
        *,
        protocol: str,
        cidr: str,
        port: str | None = None,
        direction: str = "ingress",
    ) -> SecurityGroup:
        """Remove the rule that matches exactly. Applies at once to every VM in the group.

        A group with no inbound rules blocks no inbound traffic. A default group must keep at least one.
        """
        key = _rule_key(_build_rule(protocol, cidr, port, direction))
        group = self.get(sg_id)
        rules = [r for r in group.rules if _rule_key(r) != key]
        if len(rules) == len(group.rules):
            raise NotFoundError(f"No matching rule. Check the rules with: jl security-group get {sg_id}")
        return self._set_rules(group, rules)

    def for_instance(self, machine_id: int) -> InstanceSecurityGroups:
        """The security groups a VM is in."""
        try:
            resp = self._t.request("GET", f"security-groups/instance/{machine_id}")
        except NotFoundError:
            raise _vm_not_found(machine_id) from None
        if not isinstance(resp, dict) or "groups" not in resp:
            raise APIError(0, f"Failed to fetch the VM's security groups: {_backend_msg(resp)}")
        # For a VM in no group, the backend sends a made-up group with this id that allows everything.
        groups = [g for g in resp["groups"] if g["sg_id"] != "default"]
        # It sends the same for a container, which security groups do not apply to.
        if not groups and _get_instance(self._t, machine_id).template != "vm":
            raise ValidationError(f"Instance {machine_id} is a container. Security groups apply to VMs only.")
        return InstanceSecurityGroups(enforced=resp["enforced"], groups=groups)

    def attach(self, sg_id: str, machine_id: int) -> bool:
        """Add a VM to a group in the same region.

        The VM keeps its other groups and allows what any of them allows. If it was in no group,
        inbound traffic that this group does not allow is now blocked. A group with no inbound rules
        blocks nothing.
        """
        group = self.get(sg_id)
        try:
            resp = self._t.request(
                "POST",
                f"security-groups/{group.sg_id}/attach",
                json={"machine_id": machine_id},
                base_url=region_base_url(group.region),
            )
        except NotFoundError:
            raise _vm_not_found(machine_id) from None
        if _declared_failure(resp):
            raise APIError(0, f"Failed to attach security group: {_backend_msg(resp)}")
        return True

    def detach(self, sg_id: str, machine_id: int) -> bool:
        """Remove a VM from a group. A VM left in no group is open to all traffic."""
        # The backend reports success even when the VM was not in the group.
        group = next((g for g in self.for_instance(machine_id).groups if _has_id(g, sg_id)), None)
        if group is None:
            raise NotFoundError(f"VM {machine_id} is not in security group {sg_id}.")
        resp = self._t.request(
            "POST",
            "security-groups/detach",
            json={"machine_id": machine_id, "sg_id": group.sg_id},
            base_url=region_base_url(group.region),
        )
        if _declared_failure(resp):
            raise APIError(0, f"Failed to detach security group: {_backend_msg(resp)}")
        return True

    def my_ip(self) -> str:
        """Your public IP address, as the backend sees it."""
        resp = self._t.request("GET", "security-groups/my-ip")
        if not isinstance(resp, dict) or not resp.get("ip"):
            raise APIError(0, "Could not determine your public IP address.")
        return resp["ip"]

    def _set_rules(self, group: SecurityGroup, rules: list[SecurityGroupRule]) -> SecurityGroup:
        resp = self._t.request(
            "PUT",
            f"security-groups/{group.sg_id}/rules",
            json={"rules": [r.model_dump(exclude={"id"}) for r in rules]},
            base_url=region_base_url(group.region),
        )
        if not isinstance(resp, dict) or "sg_id" not in resp:
            raise APIError(0, f"Failed to update security group: {_backend_msg(resp)}")
        # This response always reports 0 attached VMs, so keep the count from the list.
        return SecurityGroup(**{**resp, "attached_count": group.attached_count})


def _vm_not_found(machine_id: int) -> NotFoundError:
    # `jl list` also shows team members' VMs to a team admin, but the backend finds only the caller's own here.
    return NotFoundError(f"VM {machine_id} not found. Only its owner can view or change its security groups.")


def _has_id(group: SecurityGroup, sg_id: str) -> bool:
    # A default group is listed as default-<region> until it is first used or edited, then as sg_...
    # Keep accepting the first id, as the backend does.
    return group.sg_id == sg_id or (group.is_default and sg_id == f"default-{group.region}")


def _build_rule(
    protocol: str, cidr: str, port: str | None, direction: str, description: str | None = None
) -> SecurityGroupRule:
    protocol = protocol.lower()
    port_min = port_max = None
    if port is not None:
        # The backend reads an ICMP rule's ports as type and code, so it would accept these with another meaning.
        if protocol not in _PORT_PROTOCOLS:
            raise ValidationError(f"A port needs protocol {', '.join(_PORT_PROTOCOLS)}, not {protocol!r}.")
        low, _, high = port.partition("-")
        try:
            port_min, port_max = int(low), int(high or low)
        except ValueError:
            raise ValidationError(f"Invalid port {port!r}. Use one port (22) or a range (8000-8100).") from None
    try:
        network = str(ipaddress.ip_network(cidr, strict=False))
    except ValueError:
        raise ValidationError(f"Invalid address {cidr!r}. Use an IPv4 address or CIDR.") from None
    return SecurityGroupRule(
        direction=direction,
        protocol=protocol,
        port_min=port_min,
        port_max=port_max,
        remote_cidr=network,
        description=description,
    )


def _rule_key(rule: SecurityGroupRule) -> tuple:
    """What a rule allows. Two rules with the same key are the same, however they were written."""
    port_max = rule.port_max
    if port_max is None and rule.protocol in _PORT_PROTOCOLS:
        port_max = rule.port_min
    network = ipaddress.ip_network(rule.remote_cidr or ANYWHERE, strict=False)
    return rule.direction, rule.protocol, rule.port_min, port_max, network
