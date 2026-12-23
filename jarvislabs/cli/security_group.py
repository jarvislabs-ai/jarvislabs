"""Security group commands — `jl security-group`.

Thin wrapper over ``client.security_groups``: validate rule inputs and warn
before changes that widen or restrict a VM's network access.
"""

from __future__ import annotations

from typing import Annotated

import typer

from jarvislabs.cli import options as cli_options, render, state
from jarvislabs.cli.app import app, get_client
from jarvislabs.exceptions import NotFoundError
from jarvislabs.security_groups import _build_rule, _has_id, _rule_key

security_group_app = typer.Typer(name="security-group", help="Manage security groups (firewall rules for VMs).")
app.add_typer(security_group_app, rich_help_panel="Infrastructure")

SecurityGroupArg = Annotated[str, typer.Argument(help="Security group ID.")]
MachineIdArg = Annotated[int, typer.Argument(help="VM's instance ID.")]
RuleProtocolOption = Annotated[str, typer.Option("--protocol", help="tcp, udp, icmp or any.")]
RuleCidrOption = Annotated[
    str,
    typer.Option(
        "--cidr",
        help="IPv4 address or CIDR: the source, or the destination with --outbound. 0.0.0.0/0 means anywhere.",
    ),
]
RulePortOption = Annotated[
    str | None, typer.Option("--port", help="Port (22) or range (8000-8100). Omit for all ports.")
]
RuleOutboundOption = Annotated[bool, typer.Option("--outbound", help="Outbound rule. Default is inbound.")]


def _rule_label(protocol: str, port: str | None, cidr: str, outbound: bool) -> str:
    ports = f" port {port}" if port else ""
    return f"{'outbound' if outbound else 'inbound'} {protocol}{ports} {'to' if outbound else 'from'} {cidr}"


def _has_inbound(groups: list) -> bool:
    return any(rule.direction != "egress" for group in groups for rule in group.rules)


@security_group_app.command("list")
def security_group_list(
    json_output: cli_options.JsonOption = False,
) -> None:
    """List security groups across all regions, including each region's default group."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching security groups..."):
        groups = client.security_groups.list()

    if state.json_output:
        render.print_json(groups)
        return

    render.security_groups_table(groups)


@security_group_app.command("get")
def security_group_get(
    sg_id: SecurityGroupArg,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Show a security group and its rules."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching security group..."):
        group = client.security_groups.get(sg_id)

    if state.json_output:
        render.print_json(group)
        return

    render.security_group_detail(group)


@security_group_app.command("create")
def security_group_create(
    name: Annotated[str, typer.Argument(help="Security group name.")],
    region: Annotated[str, typer.Option("--region", help="Region (IN1, IN2 or IN3).")],
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Create a security group. It starts with no inbound rules and all outbound traffic allowed."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    region_display = render.region_input_label(region)
    if not render.confirm(f"Create security group (name={name!r}, region={region_display})?", skip=state.yes):
        raise typer.Exit()

    client = get_client()
    with render.spinner("Creating security group..."):
        group = client.security_groups.create(name=name, region=region)

    if state.json_output:
        render.print_json(group)
        return

    render.success(f"Security group {group.sg_id} created.")
    render.security_group_detail(group)
    render.warning(
        "It has no inbound rules yet. Before you attach it to a VM, add one with: "
        f"jl security-group add-rule {group.sg_id} --protocol tcp --port 22 --cidr <your-ip>"
    )


@security_group_app.command("delete")
def security_group_delete(
    sg_id: SecurityGroupArg,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Delete a security group and its rules. Default groups cannot be deleted.

    A VM left with no inbound rules becomes open to all inbound traffic.
    """
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    client = get_client()
    if not state.yes and not state.json_output:
        with render.spinner("Fetching security group..."):
            group = client.security_groups.get(sg_id)
        if group.attached_count:
            render.warning(
                f"{group.attached_count} VM(s) use this group. Any of them left with no inbound rules "
                "will be open to all inbound traffic from the internet."
            )
    if not render.confirm(f"Delete security group {sg_id}?", skip=state.yes):
        raise typer.Exit()

    with render.spinner("Deleting security group..."):
        client.security_groups.delete(sg_id)

    if state.json_output:
        render.print_json({"success": True, "sg_id": sg_id})
        return

    render.success(f"Security group {sg_id} deleted.")


@security_group_app.command("add-rule")
def security_group_add_rule(
    sg_id: SecurityGroupArg,
    protocol: RuleProtocolOption,
    cidr: RuleCidrOption,
    port: RulePortOption = None,
    outbound: RuleOutboundOption = False,
    description: Annotated[str | None, typer.Option("--description", help="Note shown next to the rule.")] = None,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Allow traffic to or from the group's VMs. Applies immediately."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    direction = "egress" if outbound else "ingress"
    _build_rule(protocol, cidr, port, direction, description)
    client = get_client()
    if not state.yes and not state.json_output and not outbound:
        with render.spinner("Fetching security group..."):
            group = client.security_groups.get(sg_id)
        if group.attached_count and not _has_inbound([group]):
            render.warning(
                "This group has no inbound rules yet. Adding the first inbound rule blocks all other "
                "inbound traffic, including SSH if no rule allows it, on attached VMs with no other group."
            )
    label = _rule_label(protocol, port, cidr, outbound)
    if not render.confirm(f"Allow {label} on every VM in {sg_id}?", skip=state.yes):
        raise typer.Exit()

    with render.spinner("Adding rule..."):
        group = client.security_groups.add_rule(
            sg_id,
            protocol=protocol,
            cidr=cidr,
            port=port,
            direction=direction,
            description=description,
        )

    if state.json_output:
        render.print_json(group)
        return

    render.success("Rule added.")
    render.security_group_detail(group)


@security_group_app.command("remove-rule")
def security_group_remove_rule(
    sg_id: SecurityGroupArg,
    protocol: RuleProtocolOption,
    cidr: RuleCidrOption,
    port: RulePortOption = None,
    outbound: RuleOutboundOption = False,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Remove the rule that matches these options exactly. Applies immediately."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    direction = "egress" if outbound else "ingress"
    key = _rule_key(_build_rule(protocol, cidr, port, direction))
    client = get_client()
    if not state.yes and not state.json_output:
        with render.spinner("Fetching security group..."):
            group = client.security_groups.get(sg_id)
        remaining = [r for r in group.rules if _rule_key(r) != key]
        if len(remaining) == len(group.rules):
            raise NotFoundError(f"No matching rule. Check the rules with: jl security-group get {sg_id}")
        if not outbound and not group.is_default and not any(r.direction != "egress" for r in remaining):
            render.warning(
                "This is the group's last inbound rule. Without any inbound rules, VMs with only this "
                "group are open to all inbound traffic."
            )
        elif outbound and not any(r.direction == "egress" for r in remaining):
            render.warning(
                "This is the group's last outbound rule. Without any outbound rules, all outbound traffic is allowed."
            )

    label = _rule_label(protocol, port, cidr, outbound)
    if not render.confirm(f"Remove {label} rule from {sg_id}?", skip=state.yes):
        raise typer.Exit()

    with render.spinner("Removing rule..."):
        group = client.security_groups.remove_rule(
            sg_id,
            protocol=protocol,
            cidr=cidr,
            port=port,
            direction=direction,
        )

    if state.json_output:
        render.print_json(group)
        return

    render.success("Rule removed.")
    render.security_group_detail(group)


@security_group_app.command("instance")
def security_group_instance(
    machine_id: MachineIdArg,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Show the security groups a VM is in."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching the VM's security groups..."):
        result = client.security_groups.for_instance(machine_id)

    if state.json_output:
        render.print_json(result)
        return

    if not result.groups:
        render.warning(f"VM {machine_id} is in no security group, so all traffic is allowed.")
        return
    render.security_groups_table(result.groups)
    if not result.enforced:
        render.info("These rules take effect the next time the VM is resumed.")


@security_group_app.command("attach")
def security_group_attach(
    sg_id: SecurityGroupArg,
    machine_id: MachineIdArg,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Add a VM to a security group. The VM keeps its other groups and allows what any of them allows.

    If the VM currently has no inbound rules, inbound traffic that this group does not allow is then blocked.
    A group with no inbound rules blocks nothing.
    """
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    client = get_client()
    if not state.yes and not state.json_output:
        with render.spinner("Fetching the VM's security groups..."):
            groups = client.security_groups.for_instance(machine_id).groups
        if not groups:
            render.warning(
                "This VM is in no security group, so all traffic is allowed now. "
                "Attaching a group with inbound rules blocks all other inbound traffic, including SSH if no rule allows it."
            )
        elif not _has_inbound(groups):
            render.warning(
                "None of this VM's current security groups have inbound rules, so all inbound traffic is allowed now. "
                "Attaching a group with inbound rules blocks all other inbound traffic, including SSH if no rule allows it."
            )
    if not render.confirm(f"Attach security group {sg_id} to VM {machine_id}?", skip=state.yes):
        raise typer.Exit()

    with render.spinner("Attaching security group..."):
        client.security_groups.attach(sg_id, machine_id)

    if state.json_output:
        render.print_json({"success": True, "sg_id": sg_id, "machine_id": machine_id})
        return

    render.success(f"Security group {sg_id} attached to VM {machine_id}.")


@security_group_app.command("detach")
def security_group_detach(
    sg_id: SecurityGroupArg,
    machine_id: MachineIdArg,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Remove a VM from a security group. A VM left with no inbound rules is open to all inbound traffic."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    client = get_client()
    if not state.yes and not state.json_output:
        with render.spinner("Fetching the VM's security groups..."):
            groups = client.security_groups.for_instance(machine_id).groups
        target = next((g for g in groups if _has_id(g, sg_id)), None)
        if target is None:
            raise NotFoundError(f"VM {machine_id} is not in security group {sg_id}.")
        remaining = [g for g in groups if g.sg_id != target.sg_id]
        if not remaining:
            render.warning("This is the VM's only security group. Without it, the VM is open to all traffic.")
        elif _has_inbound([target]) and not _has_inbound(remaining):
            render.warning(
                "None of the VM's remaining security groups have inbound rules. "
                "Detaching this group opens the VM to all inbound traffic."
            )
    if not render.confirm(f"Detach security group {sg_id} from VM {machine_id}?", skip=state.yes):
        raise typer.Exit()

    with render.spinner("Detaching security group..."):
        client.security_groups.detach(sg_id, machine_id)

    if state.json_output:
        render.print_json({"success": True, "sg_id": sg_id, "machine_id": machine_id})
        return

    render.success(f"Security group {sg_id} detached from VM {machine_id}.")


@security_group_app.command("my-ip")
def security_group_my_ip(
    json_output: cli_options.JsonOption = False,
) -> None:
    """Print your public IP address, to use with --cidr."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching your IP address..."):
        ip = client.security_groups.my_ip()

    if state.json_output:
        render.print_json({"ip": ip})
        return

    typer.echo(ip)
