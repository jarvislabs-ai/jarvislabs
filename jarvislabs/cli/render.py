"""Output helpers for the CLI — tables, JSON, errors, confirmations."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, NoReturn

import questionary
import typer
from pydantic import BaseModel
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from jarvislabs.cli import options as cli_options, state
from jarvislabs.constants import MODELS_DEFAULT_MAX_TOKENS, REGION_CODE_TO_REGION, REGION_DISPLAY_CODES
from jarvislabs.instances import is_cpu_vm
from jarvislabs.regions import region_code
from jarvislabs.security_groups import ANYWHERE

TABLE_BOX = box.ROUNDED
HEADER_STYLE = "bold"
TITLE_STYLE = "bold"
BORDER_STYLE = "dim"

theme = Theme(
    {
        "info": "dim",
        "success": "green",
        "warning": "yellow",
        "error": "bold red",
        "title": "bold",
    }
)

console = Console(stderr=True, theme=theme)
stdout_console = Console(theme=theme)


# ── JSON output ──────────────────────────────────────────────────────────────


def jsonable(data: Any) -> Any:
    """Convert Pydantic models inside lists or dicts before JSON printing."""
    if isinstance(data, BaseModel):
        return data.model_dump()
    if isinstance(data, list):
        return [jsonable(item) for item in data]
    if isinstance(data, dict):
        return {key: jsonable(value) for key, value in data.items()}
    return data


def print_json(data: list[BaseModel] | BaseModel | dict) -> None:
    raw = jsonable(data)
    stdout_console.print_json(json.dumps(raw, default=str))


# ── Account Status ────────────────────────────────────────────────────────────


def account_status(info, bal, metrics, sym: str) -> None:
    from rich.panel import Panel
    from rich.text import Text

    content = Text()
    content.append(f"{info.name}", style="bold")
    content.append(f"  {info.user_id}\n", style="cyan")
    content.append("\n")
    content.append("Balance  ", style="dim")
    content.append(f"{sym}{bal.balance:.2f}", style="bold green")
    content.append("    Grants  ", style="dim")
    content.append(f"{sym}{bal.grants:.2f}", style="bold yellow")
    content.append("\n")
    content.append("Running  ", style="dim")
    content.append(f"{metrics.running_instances}", style="bold green")
    content.append("         Paused  ", style="dim")
    content.append(f"{metrics.paused_instances}", style="bold yellow")

    panel = Panel(
        content,
        title="[bold cyan]⚡ Account[/bold cyan]",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(1, 2),
        expand=False,
    )
    stdout_console.print(panel)


# ── Tables ───────────────────────────────────────────────────────────────────


def _table(title: str | None = None, **kwargs) -> Table:
    """Create a table with standard styling."""
    return Table(
        title=title,
        box=TABLE_BOX,
        title_style=TITLE_STYLE,
        header_style=HEADER_STYLE,
        border_style=BORDER_STYLE,
        **kwargs,
    )


def _print_detail_table(rows: list[tuple[str, str]], *, spaced: bool = False) -> None:
    """Print a borderless field/value detail view (instance, deployment and model detail).

    ``spaced`` adds a blank line after each row, for views with multi-line values.
    """
    table = Table(show_header=False, box=None, padding=(0, 2, int(spaced), 2), border_style=BORDER_STYLE)
    table.add_column("Field", style="dim")
    # Avoid cutting off long values like notebook URLs with auth tokens.
    table.add_column("Value", overflow="fold")
    for field, value in rows:
        table.add_row(field, value)
    stdout_console.print(table)


def _preemption_seconds_left(deadline: str | None) -> int | None:
    if not deadline:
        return None
    normalized = deadline[:-1] + "+00:00" if deadline.endswith("Z") else deadline
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0, int((dt - datetime.now(timezone.utc)).total_seconds() + 0.999))


def _format_preemption_deadline(deadline: str) -> str:
    secs = _preemption_seconds_left(deadline)
    if secs is None:
        return deadline
    prefix = f"in {secs}s" if secs > 0 else "imminent"
    return f"{prefix} ({deadline})"


def _status_text(inst) -> str:
    if inst.status == "Preempting":
        secs = _preemption_seconds_left(getattr(inst, "preemption_deadline", None))
        if secs is not None:
            return f"Preempting ({secs}s)" if secs > 0 else "Preempting (<1s)"
    return inst.status


def instances_table(instances: list, currency: str = "USD") -> None:
    if not instances:
        info("No instances found.")
        return

    sym = currency_symbol(currency)

    table = _table("Instances", show_lines=True)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Resource", style="bold", no_wrap=True)
    table.add_column("Type", no_wrap=True)
    table.add_column("Storage", justify="right")
    table.add_column("Region", no_wrap=True)
    table.add_column("Cost", justify="right")
    table.add_column("Template")

    for inst in instances:
        status_style = _status_style(inst.status)
        table.add_row(
            str(inst.machine_id),
            inst.name or "—",
            f"[{status_style}]{_status_text(inst)}[/{status_style}]",
            resource_label(inst),
            instance_type(inst),
            f"{inst.storage_gb}GB" if inst.storage_gb else "—",
            region_label(inst.region),
            _cost_cell(inst, sym),
            inst.template,
        )

    stdout_console.print(table)


def _link_value(url: str | None) -> Text | str:
    # Text, not markup: a URL can contain "[" (e.g. ?filter[a]=1), which markup would misread.
    return Text(url, style=Style(color="magenta", link=url)) if url else "—"


def _service_url_rows(inst) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if inst.url:
        rows.append(("URL", _link_value(inst.url)))

    http_ports = [port.strip() for port in (inst.http_ports or "").split(",") if port.strip()]

    if inst.vs_url:
        rows.append(("Port 7007", _link_value(inst.vs_url)))

    endpoint_urls = list(inst.endpoints or [])
    if endpoint_urls:
        rows.append(("Port 6006", _link_value(endpoint_urls[0])))

    for port, endpoint in zip(http_ports, endpoint_urls[1:], strict=False):
        rows.append((f"Port {port}", _link_value(endpoint)))

    for index, endpoint in enumerate(endpoint_urls[1 + len(http_ports) :], start=1 + len(http_ports)):
        rows.append((f"Endpoint {index}", _link_value(endpoint)))

    return rows


def instance_detail(inst, currency: str = "USD") -> None:
    sym = currency_symbol(currency)
    status_style = _status_style(inst.status)

    cost_label = "Storage cost" if inst.status == "Paused" else "Session cost"

    rows = [
        ("ID", f"[cyan]{inst.machine_id}[/cyan]"),
        ("Name", f"[bold]{inst.name or '—'}[/bold]"),
        ("Status", f"[{status_style}]{_status_text(inst)}[/{status_style}]"),
        *(
            [("Preempts At", f"[bold red]{_format_preemption_deadline(inst.preemption_deadline)}[/bold red]")]
            if inst.status == "Preempting" and getattr(inst, "preemption_deadline", None)
            else []
        ),
        ("Resource", f"[bold]{resource_label(inst)}[/bold]"),
        ("Type", instance_type(inst)),
        ("Template", inst.template),
        ("Storage", f"{inst.storage_gb}GB" if inst.storage_gb else "—"),
        ("Region", region_label(inst.region)),
        (cost_label, f"[green]{sym}{inst.cost:.2f}[/green]"),
    ]

    if inst.ssh_command:
        rows.append(("SSH", f"[cyan]{escape(inst.ssh_command)}[/cyan]"))

    if inst.public_ip:
        rows.append(("Public IP", f"[cyan]{inst.public_ip}[/cyan]"))

    if inst.private_ip:
        rows.append(("Private IP", f"[cyan]{inst.private_ip}[/cyan]"))

    if inst.vpc_id:
        rows.append(("VPC", f"[cyan]{inst.vpc_id}[/cyan]"))

    ssh_keys = getattr(inst, "ssh_keys", None)
    if ssh_keys is not None:
        # A key deleted from the account stays installed, so it is still listed.
        labels = [
            f"{escape(key.key_name)} ({key.key_id})" if key.key_name else f"{key.key_id} (deleted)" for key in ssh_keys
        ]
        rows.append(("SSH Keys", ", ".join(labels) or "—"))

    # VMs are SSH-only, skip the always-empty HTTP Ports row for them
    if inst.template != "vm":
        rows.append(("HTTP Ports", inst.http_ports or "—"))

    rows.extend(_service_url_rows(inst))
    _print_detail_table(rows)
    if inst.status == "Preempting":
        if inst.template != "vm":
            warning("Spot container is preempting. Save files under /home now. Other local files will be lost.")
        elif is_cpu_vm(inst):
            warning("Spot CPU VM is preempting. Save your work to disk now.")
        else:
            warning("Spot GPU VM is preempting. Move files off local NVMe storage now. It is wiped on pause.")


def ssh_keys_table(keys: list) -> None:
    if not keys:
        info("No SSH keys found.")
        return

    table = _table("SSH Keys")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Key", style="dim", max_width=50)

    for key in keys:
        display_key = key.ssh_key[:40] + "..." if len(key.ssh_key) > 40 else key.ssh_key
        table.add_row(key.key_id, escape(key.key_name), display_key)

    stdout_console.print(table)


def scripts_table(scripts: list) -> None:
    if not scripts:
        info("No startup scripts found.")
        return

    table = _table("Startup Scripts")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")

    for script in scripts:
        table.add_row(str(script.script_id), escape(script.script_name or "—"))

    stdout_console.print(table)


def templates_table(templates: list) -> None:
    if not templates:
        info("No templates found.")
        return

    table = _table("Templates")
    table.add_column("ID", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Category", style="dim")

    for template in templates:
        table.add_row(template.id, escape(template.title), template.category or "—")

    stdout_console.print(table)


def filesystems_table(filesystems: list) -> None:
    if not filesystems:
        info("No filesystems found.")
        return

    table = _table("Filesystems")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Storage", justify="right")
    table.add_column("Region", no_wrap=True)

    for filesystem in filesystems:
        storage = f"{filesystem.storage}GB" if filesystem.storage is not None else "—"
        table.add_row(
            str(filesystem.fs_id), escape(filesystem.fs_name or "—"), storage, region_label(filesystem.region)
        )

    stdout_console.print(table)


def vpcs_table(vpcs: list) -> None:
    if not vpcs:
        info("No VPCs found.")
        return

    # Status is omitted — listed VPCs are always active; --json includes it.
    table = _table("VPCs")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Region", no_wrap=True)
    table.add_column("CIDR", no_wrap=True)
    table.add_column("Gateway", no_wrap=True)
    table.add_column("Default", justify="center")

    for vpc in vpcs:
        table.add_row(
            vpc.vpc_id,
            escape(vpc.name) if vpc.name else "—",
            region_label(vpc.region),
            vpc.cidr or "—",
            vpc.gateway_ip or "—",
            "✓" if vpc.is_default else "—",
        )

    stdout_console.print(table)


def vpc_detail(vpc) -> None:
    rows = [
        ("ID", f"[cyan]{vpc.vpc_id}[/cyan]"),
        ("Name", f"[bold]{escape(vpc.name) if vpc.name else '—'}[/bold]"),
        ("Region", region_label(vpc.region)),
        ("CIDR", vpc.cidr or "—"),
        ("Gateway", vpc.gateway_ip or "—"),
        ("Default", "yes" if vpc.is_default else "no"),
        ("Status", vpc.status or "—"),
    ]
    _print_detail_table(rows)


def vpc_ips_table(ips: list) -> None:
    if not ips:
        info("No IPs allocated in this VPC.")
        return

    table = _table("VPC IPs")
    table.add_column("Private IP", style="cyan", no_wrap=True)
    table.add_column("Machine ID", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("MAC", style="dim", no_wrap=True)

    for ip in ips:
        style = "green" if ip.status == "attached" else "yellow"
        table.add_row(
            ip.private_ip,
            str(ip.machine_id) if ip.machine_id is not None else "—",
            f"[{style}]{ip.status}[/{style}]" if ip.status else "—",
            ip.mac_address or "—",
        )

    stdout_console.print(table)


# ── Security Groups ──────────────────────────────────────────────────────────


def security_groups_table(groups: list) -> None:
    if not groups:
        info("No security groups found.")
        return

    table = _table("Security Groups")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Region", no_wrap=True)
    table.add_column("Default", justify="center")
    table.add_column("Rules", justify="right")
    table.add_column("VMs", justify="right")

    for group in groups:
        table.add_row(
            group.sg_id,
            escape(group.name) if group.name else "—",
            region_label(group.region),
            "✓" if group.is_default else "—",
            str(len(group.rules)),
            str(group.attached_count),
        )

    stdout_console.print(table)


def _rule_ports(rule) -> str:
    if rule.port_min is None:
        return "all"
    if rule.protocol == "icmp":
        return f"type {rule.port_min}" + (f" code {rule.port_max}" if rule.port_max is not None else "")
    if rule.port_max in (None, rule.port_min):
        return str(rule.port_min)
    return f"{rule.port_min}-{rule.port_max}"


def security_group_detail(group) -> None:
    rows = [
        ("ID", f"[cyan]{group.sg_id}[/cyan]"),
        ("Name", f"[bold]{escape(group.name) if group.name else '—'}[/bold]"),
        ("Region", region_label(group.region)),
        ("Default", "yes" if group.is_default else "no"),
        ("VMs", str(group.attached_count)),
    ]
    _print_detail_table(rows)

    table = _table("Rules")
    table.add_column("Direction", no_wrap=True)
    table.add_column("Protocol", no_wrap=True)
    table.add_column("Port", no_wrap=True)
    table.add_column("CIDR", no_wrap=True)
    table.add_column("Description")
    for rule in group.rules:
        table.add_row(
            "outbound" if rule.direction == "egress" else "inbound",
            rule.protocol,
            _rule_ports(rule),
            rule.remote_cidr or ANYWHERE,
            escape(rule.description) if rule.description else "—",
        )
    stdout_console.print(table)

    if not any(rule.direction == "ingress" for rule in group.rules):
        warning("No inbound rules: this group does not block any inbound traffic.")
    if not any(rule.direction == "egress" for rule in group.rules):
        info("No outbound rules: all outbound traffic is allowed.")


# ── InfiniBand Clusters ──────────────────────────────────────────────────────


def _ib_fabric_state_style(fabric_state: str | None) -> str:
    return {
        "active": "green",
        "paused": "yellow",
        "degraded": "red",
    }.get(fabric_state or "", "white")


def format_cluster_quote(quote) -> str:
    """Compact one-line price string for confirmation prompts."""
    sym = currency_symbol(quote.currency)
    suffix = "/hr" if quote.billing == "hourly" else " term total"
    if quote.count <= 1:
        return f"{sym}{quote.total:.2f}{suffix}"
    return f"{sym}{quote.total:.2f}{suffix} ({sym}{quote.per_node:.2f}/node)"


def ib_fabrics_table(fabrics: list) -> None:
    if not fabrics:
        info("No InfiniBand fabrics found.")
        return

    table = _table("InfiniBand Fabrics")
    table.add_column("Region", no_wrap=True)
    table.add_column("Fabric", style="cyan", no_wrap=True)
    table.add_column("GPU", style="bold", no_wrap=True)
    table.add_column("Free Nodes", justify="right", no_wrap=True)

    for row in fabrics:
        if not row.available_nodes:
            table.add_row(region_label(row.region), escape(row.fabric), "—", "[dim]0[/dim]")
            continue
        for gpu_type, free_count in row.available_nodes.items():
            count_cell = f"[green]{free_count}[/green]" if free_count > 0 else "[dim]0[/dim]"
            table.add_row(region_label(row.region), escape(row.fabric), escape(gpu_type), count_cell)

    stdout_console.print(table)
    info("Create a cluster: jl ib-cluster create <NAME> --region <REGION> --fabric <FABRIC>")


def ib_clusters_table(clusters: list) -> None:
    if not clusters:
        info("No IB clusters found.")
        return

    table = _table("IB Clusters")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold", overflow="fold")
    table.add_column("Region", no_wrap=True)
    table.add_column("Fabric", no_wrap=True)
    table.add_column("FS", justify="right", no_wrap=True)

    for cluster in clusters:
        table.add_row(
            escape(cluster.cluster_id),
            escape(cluster.name),
            region_label(cluster.region),
            escape(cluster.fabric) if cluster.fabric else "—",
            str(cluster.fs_id) if cluster.fs_id is not None else "—",
        )

    stdout_console.print(table)
    info("Tip: run 'jl ib-cluster get <ID>' for nodes, VPC, IB rail status, NCCL env, and hostfile")


def _ib_cluster_base_rows(cluster) -> list[tuple[str, str]]:
    return [
        ("ID", f"[cyan]{escape(cluster.cluster_id)}[/cyan]"),
        ("Name", f"[bold]{escape(cluster.name)}[/bold]"),
        ("Status", escape(cluster.status)),
        ("Region", region_label(cluster.region)),
        ("Fabric", escape(cluster.fabric) if cluster.fabric else "—"),
        ("VPC", escape(cluster.vpc_id) if cluster.vpc_id else "— (assigned on first node)"),
        ("Filesystem", f"{cluster.fs_id} (/home/jl_fs)" if cluster.fs_id is not None else "—"),
    ]


def ib_cluster_summary(cluster) -> None:
    rows = _ib_cluster_base_rows(cluster)
    rows.append(("Created", _started_label(cluster.created_at)))
    _print_detail_table(rows)


def ib_cluster_detail(detail) -> None:
    rows = _ib_cluster_base_rows(detail)
    rows.append(("Nodes", str(detail.node_count)))

    ib_fabric = detail.ib_fabric
    if detail.node_count == 0:
        rows.append(("IB Fabric", "— (no nodes)"))
    elif ib_fabric and ib_fabric.fabric:
        finfo = ib_fabric.fabric
        fstate = finfo.state or "unknown"
        fstyle = _ib_fabric_state_style(fstate)
        parts = [f"[{fstyle}]{escape(fstate)}[/{fstyle}]", f"{finfo.rails_up}/{finfo.rails_total} rails up"]
        if finfo.rate_gbps:
            parts.append(f"{finfo.rate_gbps} Gbps/rail")
        rows.append(("IB Fabric", " · ".join(parts)))

    if detail.created_at:
        rows.append(("Created", _started_label(detail.created_at)))

    _print_detail_table(rows)

    if detail.nodes:
        rails_by_id = {n.machine_id: n.rails_up for n in ib_fabric.nodes} if ib_fabric else {}
        show_rails = bool(rails_by_id)

        table = _table("Nodes")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Name", style="bold", overflow="fold")
        table.add_column("Status", no_wrap=True)
        table.add_column("GPU", no_wrap=True)
        if show_rails:
            table.add_column("Rails", justify="right", no_wrap=True)
        table.add_column("Private IP", no_wrap=True)
        table.add_column("Public IP", no_wrap=True)

        for node in detail.nodes:
            status_style = _status_style(node.status)
            gpu_cell = (
                f"{node.num_gpus}x {node.gpu_type}" if node.num_gpus and node.gpu_type else (node.gpu_type or "—")
            )
            row = [
                str(node.machine_id),
                escape(node.name),
                f"[{status_style}]{escape(node.status)}[/{status_style}]",
                escape(gpu_cell),
            ]
            if show_rails:
                rails = rails_by_id.get(node.machine_id)
                row.append(str(rails) if rails is not None else "—")
            row.extend(
                [
                    node.private_ip or "—",
                    node.public_ip or "—",
                ]
            )
            table.add_row(*row)

        stdout_console.print()
        stdout_console.print(table)
        if any(node.status == "Running" for node in detail.nodes):
            info("Tip: SSH into any node with 'jl ssh <ID>'")
    else:
        info(f"No nodes yet. Add nodes with: jl ib-cluster add-nodes {detail.cluster_id} --count 2")

    if detail.nodes and ib_fabric and ib_fabric.ib_enabled:
        if ib_fabric.nccl_env:
            stdout_console.print()
            stdout_console.print(Rule("[bold]NCCL Environment[/bold]", align="left", style="dim"))
            for key, value in ib_fabric.nccl_env.items():
                stdout_console.print(f"export {key}={value}", markup=False, highlight=False)

        if ib_fabric.hostfile:
            stdout_console.print()
            stdout_console.print(Rule("[bold]Hostfile[/bold]", align="left", style="dim"))
            stdout_console.print(detail.hostfile_text, markup=False, highlight=False)
            info(f"Tip: export hostfile with 'jl ib-cluster hostfile {detail.cluster_id} > hostfile'")
        else:
            info("Hostfile is available once at least one node is Running with active IB rails.")


def ib_cluster_quote(cluster_id: str, quote, *, gpu_type: str | None = None, storage: int | None = None) -> None:
    sym = currency_symbol(quote.currency)
    suffix = "/hr" if quote.billing == "hourly" else " (term total)"
    nodes_label = f"{quote.count}x {escape(gpu_type)}" if gpu_type else str(quote.count)
    rows = [
        ("Cluster", f"[cyan]{escape(cluster_id)}[/cyan]"),
        ("Nodes", f"[bold]{nodes_label}[/bold]"),
    ]
    if storage is not None:
        rows.append(("Storage", f"{storage}GB / node"))
    rows.extend(
        [
            ("Billing", escape(quote.billing)),
            ("Per node", f"{sym}{quote.per_node:.2f}{suffix}"),
            ("Total", f"[green]{sym}{quote.total:.2f}{suffix}[/green]"),
        ]
    )
    _print_detail_table(rows)


def ib_cluster_launched_nodes(result) -> None:
    table = _table("Launching Nodes")
    table.add_column("Machine ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("GPUs", justify="right", no_wrap=True)
    for node in result.nodes:
        table.add_row(str(node.machine_id), escape(node.name), str(result.num_gpus))
    stdout_console.print(table)


def runs_table(rows: list) -> None:
    """Render managed runs. Rows are (run_id, machine, kind, state, lifecycle, started) strings."""
    table = _table("Managed Runs")
    table.add_column("Run ID", style="cyan")
    table.add_column("Machine", style="bold")
    table.add_column("Kind")
    table.add_column("State")
    table.add_column("Lifecycle")
    table.add_column("Started")
    for row in rows:
        table.add_row(*row)
    stdout_console.print(table)


# ── Deployments ────────────────────────────────────────────────────────────────


def _deployment_status_style(status: str) -> str:
    """Map a (lowercase) deployment status to a Rich color."""
    return {
        "running": "green",
        "starting": "blue",
        "filesystem_created": "blue",
        "downloading_model": "blue",
        "model_downloaded": "blue",
        "failed": "red",
        "cleaning": "red",
        "deleting": "yellow",
        "deleted": "dim",
    }.get(status, "white")


def _gpu_label(gpus_to_use: dict | None) -> str:
    """Render the GPU type from a {'gpus': [type]} payload."""
    gpus = (gpus_to_use or {}).get("gpus") or []
    return ", ".join(str(g) for g in gpus) if gpus else "—"


def _workers_label(summary) -> str:
    lo, hi = summary.min_workers, summary.max_workers
    if lo is None and hi is None:
        return "—"
    return f"{lo if lo is not None else '—'}-{hi if hi is not None else '—'}"


def _started_label(start_time) -> str:
    return start_time.strftime("%Y-%m-%d %H:%M") if start_time else "—"


def _deployment_cost_cell(dep) -> str:
    """Total accrued cost for a deployment; dim when nothing has accrued yet."""
    sym = currency_symbol(dep.currency)
    style = "green" if dep.total_cost > 0 else "dim"
    return f"[{style}]{sym}{dep.total_cost:.2f}[/{style}]"


def deployments_table(result, *, wide: bool = False) -> None:
    """Render the deployments list, newest first.

    The default view shows the columns most useful at a glance; ``wide`` adds
    the configuration columns (framework, workers, concurrency). The full
    record is always one ``jl deploy get <id>`` (or ``--json``) away.
    """
    warn_region_errors(result.region_errors)

    if not result.deployments:
        info("No deployments.")
        return

    table = _table("Deployments", show_lines=True)
    table.add_column("ID", no_wrap=True)  # full id stays intact so it's copy-pasteable
    table.add_column("Name", overflow="fold")  # the one column that wraps, so the others stay readable
    table.add_column("Type", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    if wide:
        table.add_column("Framework", no_wrap=True)
    table.add_column("GPU", no_wrap=True)
    if wide:
        table.add_column("Workers", justify="right")
        table.add_column("Concurrent", justify="right")
    table.add_column("Started", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    table.add_column("Region", style="dim", no_wrap=True)

    for dep in result.deployments:
        style = _deployment_status_style(dep.status)
        row = [
            escape(dep.deployment_id),
            escape(dep.name or "—"),
            "managed" if dep.managed_model else "custom",
            f"[{style}]{escape(dep.status)}[/{style}]",
        ]
        if wide:
            row.append(escape(dep.framework or "—"))
        row.append(escape(_gpu_label(dep.gpus_to_use)))
        if wide:
            row.append(_workers_label(dep))
            row.append(str(dep.concurrent_requests) if dep.concurrent_requests is not None else "—")
        row.append(_started_label(dep.start_time))
        row.append(_deployment_cost_cell(dep))
        row.append(region_label(dep.region))
        table.add_row(*row)

    stdout_console.print(table)
    if not wide:
        info("Tip: run 'jl deploy get <ID>' for full details · --wide for all columns")


def deployment_detail(dep, *, base_url: str | None = None) -> None:
    """Full detail view including worker info (folds the would-be `health` command)."""
    style = _deployment_status_style(dep.status)
    rows = [
        ("ID", f"[cyan]{escape(dep.deployment_id)}[/cyan]"),
        ("Name", f"[bold]{escape(dep.name or '—')}[/bold]"),
        ("Status", f"[{style}]{escape(dep.status)}[/{style}]"),
        ("Region", region_label(dep.region)),
        ("Framework", escape(dep.framework or "—")),
        ("GPU", f"{escape(_gpu_label(dep.gpus_to_use))} ({dep.gpus_per_worker or '—'}/worker)"),
        ("Workers", f"{_workers_label(dep)} (min-max)"),
        ("Concurrent", str(dep.concurrent_requests) if dep.concurrent_requests is not None else "—"),
        ("Idle timeout", f"{dep.idle_timeout}s" if dep.idle_timeout is not None else "—"),
        ("Wait time", f"{dep.wait_time}s" if dep.wait_time is not None else "—"),
        ("Storage", f"{dep.storage}GB" if dep.storage is not None else "—"),
        ("Model", _model_label(dep)),
    ]
    if dep.managed_model:
        rows.append(("API model", escape(dep.managed_model.api_model_name or "—")))

    other_args = {k: v for k, v in (dep.args or {}).items() if k != "model"}
    if other_args:
        rows.append(("Args", _kv_label(other_args)))

    if dep.env:
        rows.append(("Env", _kv_label(dep.env)))

    workers = dep.workers
    rows.append(("Queue depth", str(dep.queue_depth) if dep.queue_depth is not None else "—"))
    rows.append(
        ("Workers (live)", f"{workers.total} total · {workers.healthy} healthy · {workers.provisioning} provisioning")
    )
    rows.extend(
        (
            f"  worker {w.worker_id if w.worker_id is not None else i}",
            f"{escape(str(w.status))} (last used: {escape(str(w.last_used or '—'))})",
        )
        for i, w in enumerate(workers.list, start=1)
    )

    rows.append(("Total cost", _deployment_cost_cell(dep)))
    rows.append(("Created", _started_label(dep.created_at)))
    rows.append(("Updated", _started_label(dep.updated_at)))
    if dep.error_message:
        rows.append(("Error", f"[red]{escape(dep.error_message)}[/red]"))
    if base_url:
        rows.append(("Base URL", _link_value(base_url)))

    _print_detail_table(rows)


def _kv_label(data: dict) -> str:
    return ", ".join(f"{escape(str(key))}={escape(str(value))}" for key, value in data.items())


def deployment_status_line(status) -> None:
    """One-line status: `IN2 · <id> · running` (status colored)."""
    style = _deployment_status_style(status.status)
    region = region_label(status.region)
    stdout_console.print(f"{region} · {escape(status.deployment_id)} · [{style}]{escape(status.status)}[/{style}]")


def deployment_running_handoff(base_url: str, model: str | None) -> None:
    """Print the base URL, a paste-ready OpenAI snippet, and a first-request note.
    Printed markup-safe so brackets/braces are not mangled."""
    stdout_console.print(f"Base URL: {base_url}", markup=False, soft_wrap=True)
    stdout_console.print(_openai_snippet(base_url, model or "<model>"), markup=False, soft_wrap=True)
    stdout_console.print(
        "Note: the first request may be slow while a worker starts up.",
        markup=False,
    )


def _openai_snippet(base_url: str, model: str, max_tokens: int | None = None) -> str:
    limit = f"    max_tokens={max_tokens},\n" if max_tokens else ""
    return (
        "from openai import OpenAI\n"
        f'client = OpenAI(base_url="{base_url}", api_key="<YOUR_JL_API_KEY>")\n'
        "resp = client.chat.completions.create(\n"
        f'    model="{model}",\n'
        '    messages=[{"role": "user", "content": "Hello"}],\n'
        f"{limit}"
        ")\n"
        "print(resp.choices[0].message.content)"
    )


# ── Token factory ────────────────────────────────────────────────────────────


def _price(value: float, currency: str) -> str:
    # Two decimals unless the API gives more, so a small price like 0.003 isn't shown as 0.00.
    amount = f"{value:.2f}" if value == round(value, 2) else f"{value:g}"
    return f"{currency_symbol(currency)}{amount}"


def _context_label(tokens: int | None) -> str:
    if not tokens:
        return "—"
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    return f"{round(tokens / 1000)}K"


PRICE_FIELDS = {
    "Input": "input_per_million_tokens",
    "Cached": "cached_input_per_million_tokens",
    "Output": "output_per_million_tokens",
}


def _prices(pricing) -> dict[str, str]:
    """Prices per 1M tokens for display; "—" where the API has none."""
    prices = {}
    for label, field in PRICE_FIELDS.items():
        value = getattr(pricing, field) if pricing else None
        prices[label] = "—" if value is None else _price(value, pricing.currency)
    return prices


def models_table(models: list) -> None:
    table = _table("Models · price per 1M tokens", show_lines=True)
    # Name above the ID in one column: a separate Name column gets squeezed out on narrow terminals.
    table.add_column("Model · ID", no_wrap=True)
    for heading in ("Context", "Input", "Cached", "Output"):
        table.add_column(heading, justify="right", no_wrap=True)
    for model in models:
        table.add_row(
            f"{escape(model.name or model.id)}\n[cyan]{escape(model.id)}[/cyan]",
            _context_label(model.context_length),
            *_prices(model.pricing).values(),
        )
    stdout_console.print(table)
    info("Tip: run 'jl models get <ID>' for details and ready-to-use code")


def select_model(models: list):
    rows = []
    for model in models:
        prices = _prices(model.pricing)
        rows.append((model.id, _context_label(model.context_length), prices["Input"], prices["Output"]))
    headings = ("MODEL", "CONTEXT", "INPUT/1M", "OUTPUT/1M")
    return select_row("Select a model:", headings, rows, models)


def _thinking_lines(thinking) -> str:
    if not thinking.supported:
        return "[dim]Not supported[/dim]"
    keys = thinking.template_parameters
    options = []
    if "toggle" in keys:
        options.append((keys["toggle"], "true | false"))
    if "effort" in keys:
        options.append((keys["effort"], " | ".join(thinking.supported_efforts)))
    if not options:
        return "[green]Supported[/green]"
    width = max(len(key) for key, _ in options)
    lines = [f"[yellow]{key:<{width}}[/yellow]   {values}" for key, values in options]
    return "\n".join(["[green]Supported[/green]   [dim]set in chat_template_kwargs[/dim]", *lines])


def _modalities_lines(model) -> str:
    return f"Input    {', '.join(model.input_modalities) or '—'}\nOutput   {', '.join(model.output_modalities) or '—'}"


def model_detail(model, base_url: str) -> None:
    header = f"[bold]{escape(model.name or model.id)}[/bold]   [cyan]{escape(model.id)}[/cyan]"
    if model.description:
        header += f"\n[dim]{escape(model.description)}[/dim]"
    prices = _prices(model.pricing)
    width = max(len(price) for price in prices.values())
    pricing = "\n".join(f"{name:<8}[green]{price:>{width}}[/green]" for name, price in prices.items())

    stdout_console.print()
    stdout_console.print(Padding(header, (0, 0, 1, 2)))
    _print_detail_table(
        [
            ("Context", f"{model.context_length:,} tokens" if model.context_length else "—"),
            ("Modalities", _modalities_lines(model)),
            ("Price per 1M", pricing),
            ("Thinking", _thinking_lines(model.thinking)),
            ("Model card", _link_value(model.model_card_url)),
            ("Base URL", _link_value(base_url)),
        ],
        spaced=True,
    )


def model_snippets(model_id: str, base_url: str) -> None:
    # One field per line, so a narrow terminal doesn't have to wrap the JSON body.
    curl = (
        f"curl {base_url}/chat/completions \\\n"
        '  -H "Authorization: Bearer $JL_API_KEY" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        "  -d '{\n"
        f'    "model": {json.dumps(model_id)},\n'
        '    "messages": [{"role": "user", "content": "Hello"}],\n'
        f'    "max_tokens": {MODELS_DEFAULT_MAX_TOKENS}\n'
        "  }'"
    )
    python = _openai_snippet(base_url, model_id, MODELS_DEFAULT_MAX_TOKENS)
    for title, code, lexer in (("curl", curl, "bash"), ("Python", python, "python")):
        stdout_console.print()
        stdout_console.print(Rule(f"[bold]{title}[/bold]", align="left", style="dim"))
        stdout_console.print()
        stdout_console.print(Syntax(code, lexer, theme="ansi_dark", background_color="default", word_wrap=True))
    stdout_console.print()


def chat_text(text: str) -> None:
    stdout_console.print(text, end="", markup=False, highlight=False, soft_wrap=True)


def chat_thinking(text: str) -> None:
    console.print(text, end="", style="dim italic", markup=False, highlight=False, soft_wrap=True)


def chat_prompt() -> str:
    console.print()
    return console.input("[bold cyan]>[/bold cyan] ")


def chat_usage(usage: dict | None, pricing=None) -> None:
    """Token counts, plus the cost when the prices are known."""
    if not usage:
        return
    tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
    line = f"\n{tokens_in:,} in · {tokens_out:,} out"
    thinking = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if thinking:
        line += f" ({thinking:,} thinking)"
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    cached_price = pricing and pricing.cached_input_per_million_tokens
    if pricing and (cached_price is not None or not cached):
        cost = (
            (tokens_in - cached) * pricing.input_per_million_tokens
            + cached * (cached_price or 0)
            + tokens_out * pricing.output_per_million_tokens
        ) / 1_000_000
        line += f" · {currency_symbol(pricing.currency)}{cost:.6f}"
    info(line)


def resource_label(inst) -> str:
    """Return the compact resource text shown in list/detail views."""
    if is_cpu_vm(inst):
        cores = inst.cores or "—"
        ram = f"{inst.ram}GB" if inst.ram is not None else "—"
        return f"{cores} vCPU / {ram} RAM"
    return f"{inst.num_gpus or 1}x {inst.gpu_type or '—'}"


def instance_type(inst) -> str:
    """Display-only billing type. Reserved wins because backend can return both signals."""
    if getattr(inst, "committed_resource_id", None) or getattr(inst, "reservation_info", None):
        return "reserved"
    if getattr(inst, "is_spot", False):
        return "spot"
    return "on-demand"


def gpu_table(gpus: list, currency: str = "USD", *, show_legend: bool = True) -> None:
    """Render GPU container and GPU VM availability tables."""
    if not gpus:
        info("No GPU data available.")
        return

    sym = currency_symbol(currency)
    container_gpus = [g for g in gpus if g.workload_type in ("container", None)]
    vm_gpus = [g for g in gpus if g.workload_type in ("vm", None)]

    if container_gpus:
        _gpu_subtable(container_gpus, sym, title="GPU Containers", show_spot=True)
    if vm_gpus:
        _gpu_subtable(vm_gpus, sym, title="GPU VMs", show_spot=True)
    if show_legend:
        availability_legend()


def _gpu_subtable(gpus: list, sym: str, title: str, *, show_spot: bool) -> None:
    available = [g for g in gpus if _on_demand_available(g)]
    unavailable = [g for g in gpus if not _on_demand_available(g)]

    table = _table(title=title)
    table.add_column("", no_wrap=True)
    table.add_column("GPU", no_wrap=True)
    table.add_column("Region", no_wrap=True)
    table.add_column("VRAM", justify="right")
    table.add_column("RAM", justify="right")
    table.add_column("CPUs", justify="right")
    table.add_column(f"{sym}/hr", justify="right")
    if show_spot:
        table.add_column("Spot", justify="right")

    for gpu in available:
        row = [
            "[green]●[/green]",
            f"[bold]{gpu.gpu_type}[/bold]",
            region_label(gpu.region),
            f"{gpu.vram}GB" if gpu.vram else "—",
            f"{gpu.ram_per_gpu}GB" if gpu.ram_per_gpu else "—",
            str(gpu.cpus_per_gpu) if gpu.cpus_per_gpu else "—",
            f"[green]{sym}{gpu.price_per_hour:.2f}[/green]" if gpu.price_per_hour else "—",
        ]
        if show_spot:
            row.append(_spot_cell(gpu, sym, empty="—"))
        table.add_row(*row)

    for gpu in unavailable:
        row = [
            "[dim]○[/dim]",
            f"[dim]{gpu.gpu_type}[/dim]",
            f"[dim]{region_label(gpu.region)}[/dim]",
            f"[dim]{gpu.vram}GB[/dim]" if gpu.vram else "[dim]—[/dim]",
            f"[dim]{gpu.ram_per_gpu}GB[/dim]" if gpu.ram_per_gpu else "[dim]—[/dim]",
            f"[dim]{gpu.cpus_per_gpu}[/dim]" if gpu.cpus_per_gpu else "[dim]—[/dim]",
            f"[dim]{sym}{gpu.price_per_hour:.2f}[/dim]" if gpu.price_per_hour else "[dim]—[/dim]",
        ]
        if show_spot:
            row.append(_spot_cell(gpu, sym, empty="[dim]—[/dim]"))
        table.add_row(*row)

    stdout_console.print(table)


def _spot_cell(gpu, sym: str, *, empty: str) -> str:
    """Spot price in green when spot GPUs are free (even if on-demand is full), dimmed otherwise."""
    spot_price = display_spot_price(gpu)
    if spot_price is None:
        return empty
    color = "green" if gpu.spot_free_devices > 0 else "dim"
    return f"[{color}]{sym}{spot_price:.2f}[/{color}]"


def _on_demand_available(gpu) -> bool:
    free = getattr(gpu, "effective_num_free_devices", None)
    if free is None:
        free = getattr(gpu, "num_free_devices", 0)
    return free > 0


def display_spot_price(gpu) -> float | None:
    """Return the spot hourly price when configured for this GPU offering."""
    return getattr(gpu, "spot_price", None)


def availability_legend() -> None:
    """Print the shared available/unavailable marker legend."""
    stdout_console.print(
        "[green]●[/green] available  [dim]○ unavailable[/dim]  [dim](Spot: green = free, dim = full)[/dim]"
    )


def cpu_vm_table(cpu_meta: dict, currency: str = "USD", *, show_legend: bool = True) -> None:
    """Render CPU VM sizes from backend cpu_meta combinations."""
    combinations = cpu_meta.get("combinations") or []
    if not combinations:
        info("No CPU VM data available.")
        return

    sym = currency_symbol(currency)
    rows = []
    has_spot = False
    for combo in combinations:
        region_availability = combo.get("regions") or {}
        spot_region_availability = combo.get("spot_regions") or {}
        spot_price = combo.get("spot_price")
        if spot_price is not None:
            has_spot = True
        all_regions = dict.fromkeys([*region_availability.keys(), *spot_region_availability.keys()])
        for region in all_regions:
            rows.append(
                (
                    int(combo.get("vcpus") or 0),
                    int(combo.get("ram_gb") or 0),
                    region,
                    bool(region_availability.get(region, False)),
                    combo.get("price_per_hour", combo.get("price")),
                    spot_price,
                    bool(spot_region_availability.get(region, False)),
                )
            )

    if not rows:
        info("No CPU VM data available.")
        return

    rows.sort(key=lambda row: (row[0], row[1], region_label(row[2])))
    table = _table(title="CPU VMs")
    table.add_column("", no_wrap=True)
    table.add_column("vCPUs", justify="right")
    table.add_column("RAM", justify="right")
    table.add_column("Region", no_wrap=True)
    table.add_column(f"{sym}/hr", justify="right")
    if has_spot:
        table.add_column("Spot", justify="right")

    for vcpus, ram_gb, region, available, price, spot_price, spot_avail in rows:
        marker = "[green]●[/green]" if available else "[dim]○[/dim]"
        price_cell = f"{sym}{float(price):.2f}" if price is not None else "—"
        if spot_price is not None:
            spot_color = "green" if spot_avail else "dim"
            spot_cell = f"[{spot_color}]{sym}{float(spot_price):.2f}[/{spot_color}]"
        else:
            spot_cell = "[dim]—[/dim]"
        row_cells = (
            [marker, str(vcpus), f"{ram_gb}GB", region_label(region), f"[green]{price_cell}[/green]"]
            if available
            else [
                marker,
                f"[dim]{vcpus}[/dim]",
                f"[dim]{ram_gb}GB[/dim]",
                f"[dim]{region_label(region)}[/dim]",
                f"[dim]{price_cell}[/dim]",
            ]
        )
        if has_spot:
            row_cells.append(spot_cell)
        table.add_row(*row_cells)

    stdout_console.print(table)
    if show_legend:
        availability_legend()


def jsonable_cpu_meta(cpu_meta: dict) -> dict:
    """Return CPU metadata with CLI display region codes and no legacy top-level region."""
    sanitized = dict(cpu_meta)
    sanitized.pop("region", None)
    combinations = []
    for combo in sanitized.get("combinations", []):
        item = dict(combo)
        for key in ("regions", "spot_regions"):
            mapping = item.get(key)
            if isinstance(mapping, dict):
                item[key] = {
                    REGION_DISPLAY_CODES[region]: available
                    for region, available in mapping.items()
                    if region in REGION_DISPLAY_CODES
                }
        combinations.append(item)
    if combinations:
        sanitized["combinations"] = combinations
    return sanitized


# ── Messages ─────────────────────────────────────────────────────────────────


def success(msg: str) -> None:
    if state.json_output:
        return
    console.print(f"[green]✓[/green] {escape(msg)}", highlight=False)


def error(msg: str) -> None:
    if state.json_output:
        return
    console.print(f"[red]✗[/red] {escape(msg)}", style="red", highlight=False)


def info(msg: str) -> None:
    if state.json_output:
        return
    console.print(f"[dim]{escape(msg)}[/dim]", highlight=False)


def warning(msg: str) -> None:
    if state.json_output:
        return
    console.print(f"[yellow]![/yellow] {escape(msg)}", highlight=False)


# ── Confirmation ─────────────────────────────────────────────────────────────


def confirm(msg: str, *, skip: bool = False) -> bool:
    """Ask for confirmation. Returns True if confirmed or skip=True (--yes flag).

    In --json mode confirmation cannot be prompted, so a missing --yes is a
    hard error — never a silent decline a script would read as success.
    """
    if skip:
        return True
    if state.json_output:
        die("--json requires --yes")
    try:
        # A Text prompt skips Rich's auto-highlighting, which would color the numbers in msg.
        response = console.input(Text.from_markup(f"[yellow]?[/yellow] {escape(msg)} [dim]\\[y/N][/dim] "))
        return response.strip().lower() in ("y", "yes")
    except (KeyboardInterrupt, EOFError):
        console.print()
        return False


# ── Spinner ──────────────────────────────────────────────────────────────────


def spinner(msg: str):
    """Rich spinner context manager for wrapping API calls. Suppressed in --json mode."""
    if state.json_output:
        return nullcontext()
    return console.status(f"[bold]{msg}[/bold]", spinner="dots")


# ── Helpers ──────────────────────────────────────────────────────────────────


def currency_symbol(currency: str) -> str:
    return "₹" if currency == "INR" else "$"


def _cost_cell(inst, sym: str) -> str:
    """Format cost for table display with contextual color."""
    if inst.cost <= 0:
        return "[dim]—[/dim]"
    return f"[green]{sym}{inst.cost:.2f}[/green]"


def region_label(region: str | None) -> str:
    """Convert backend region IDs to short CLI labels like IN2 and IN3."""
    if not region:
        return "—"
    return region_code(region)


def region_input_label(region: str | None, *, default: str | None = None) -> str:
    """Convert user region input or backend region IDs to short CLI labels."""
    if not region:
        return region_label(default)
    normalized = region.strip()
    internal = REGION_CODE_TO_REGION.get(normalized.lower(), normalized)
    return region_label(internal)


def _status_style(status: str) -> str:
    """Map instance status to a Rich color."""
    return {
        "Running": "green",
        "Paused": "yellow",
        "Failed": "red",
        "Initialised": "blue",
        "Creating": "blue",
        "Resuming": "blue",
        "Pausing": "yellow",
        "Preempting": "bold red",
        "Destroying": "red",
    }.get(status, "white")


def die(msg: str, code: int = 1) -> NoReturn:
    """Print error and exit. Emits JSON to stdout when --json is active."""
    if state.json_output:
        print_json({"error": msg})
    else:
        error(msg)
    sys.exit(code)


def managed_models_table(result) -> None:
    warn_region_errors(result.region_errors)
    table = _table("Managed Models · GPUs and price per worker")
    table.add_column("Slug", style="cyan", no_wrap=True)
    table.add_column("GPU", no_wrap=True)
    table.add_column("Context", justify="right")
    table.add_column("Price/hr", justify="right", style="green", no_wrap=True)
    table.add_column("Region", style="dim", no_wrap=True)
    for model in result.models:
        table.add_row(
            escape(model.model_slug),
            _managed_gpu_label(model),
            _context_label(model.context_length),
            _managed_price_label(model, result.currency),
            region_label(model.region),
        )
    stdout_console.print(table)
    info("Price is per running worker per hour. With 0 workers you pay no GPU cost,")
    info("but a small storage fee applies until you delete the deployment.")
    info("Deploy one: jl deploy managed-models create <SLUG>, or leave out <SLUG> to pick from a list")


def select_managed_model(models: list, currency: str | None):
    rows = [
        (
            model.display_name or model.model_slug,
            model.model_slug,
            _managed_gpu_label(model),
            _context_label(model.context_length),
            _managed_price_label(model, currency),
            region_label(model.region),
        )
        for model in models
    ]
    headings = ("MODEL", "SLUG", "GPU", "CONTEXT", "PRICE/HR", "REGION")
    return select_row("Select a managed model:", headings, rows, models)


def _managed_gpu_label(model) -> str:
    return f"{model.gpus_per_worker or '—'}x {model.gpu_type or '—'}"


def _managed_price_label(model, currency: str | None) -> str:
    if model.price_per_hour is None:
        return "—"
    return f"{currency_symbol(currency or 'USD')}{model.price_per_hour:.2f}"


def managed_cost_label(model, currency: str | None, max_workers: int) -> str:
    """Hourly cost for the create confirmation: per running worker, and the most at max workers."""
    if model.price_per_hour is None:
        return "unknown"
    per_worker = _managed_price_label(model, currency)
    if max_workers <= 1:
        return f"{per_worker}/hr per running worker, plus storage"
    at_max = f"{currency_symbol(currency or 'USD')}{model.price_per_hour * max_workers:.2f}"
    return f"{per_worker}/hr per running worker, up to {at_max}/hr at {max_workers} workers, plus storage"


MANAGED_SETTINGS_HELP = (
    (
        "Worker",
        "A machine with GPUs that runs your model and answers requests. You pay by the hour for each worker while it is on.",
    ),
    (
        "Min workers",
        "How many workers stay on all the time. With 0, nothing runs while nobody uses it, so you pay "
        "no GPU cost. The first request after a quiet time is slower, because a worker has to start.",
    ),
    ("Max workers", "The most workers that can run at once when many requests come in."),
    ("Idle timeout", "How many seconds a worker waits with no requests before it turns off."),
    ("Concurrent", "How many requests one worker answers at the same time."),
    ("Storage", "Each deployment also has a small storage fee until you delete it."),
)


def managed_settings_help() -> None:
    """Explain the scaling settings in plain words, before asking for them."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold", no_wrap=True)
    grid.add_column()
    for name, meaning in MANAGED_SETTINGS_HELP:
        grid.add_row(name, meaning)
    console.print(Panel(grid, title="What these settings mean", title_align="left", border_style=BORDER_STYLE))


def _model_label(dep) -> str:
    managed = dep.managed_model
    if managed:
        return (
            f"{escape(managed.display_name or managed.model_slug)} [dim]({escape(managed.model_slug)}, managed)[/dim]"
        )
    return escape(dep.model or "—")


def warn_region_errors(region_errors: list) -> None:
    for region_error in region_errors:
        warning(f"Could not reach {region_label(region_error.region)}: {region_error.error}")


# ── Interactive prompts ──────────────────────────────────────────────────────

PROMPT_STYLE = questionary.Style(
    [
        ("pointer", "fg:#73daca bold"),
        ("highlighted", "fg:#73daca bold"),  # the row under the cursor
        ("separator", "fg:ansibrightblack bold"),
    ]
)


def can_prompt() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def select_row(message: str, headings: tuple[str, ...], rows: list, values: list) -> Any:
    """Arrow-key picker shown as an aligned table; returns the chosen row's value. Ctrl+C exits.

    Rows are plain text: questionary highlights the row under the cursor only for plain-text titles.
    """
    if not rows:
        die("There is nothing to choose from.")
    widths = [max(len(cell) for cell in column) for column in zip(headings, *rows, strict=True)]

    def pad(cells) -> list[str]:
        return [cell.ljust(width + 2) for cell, width in zip(cells, widths, strict=True)]

    choices = [questionary.Separator("".join(pad(headings)))]
    choices += [
        questionary.Choice(title="".join(pad(row)), value=value) for row, value in zip(rows, values, strict=True)
    ]
    question = questionary.select(message, choices=choices, style=PROMPT_STYLE)
    question.application.erase_when_done = True  # replaced below by the chosen row, one field per line
    choice = question.ask()
    if choice is None:
        raise typer.Exit()
    label_width = max(len(heading) for heading in headings)
    console.print(f"[bold]?[/bold] {message}")
    for heading, cell in zip(headings, rows[values.index(choice)], strict=True):
        console.print(f"  [dim]{heading:<{label_width}}[/dim]   {escape(cell)}", highlight=False)
    return choice


def ask_value(param: str, message: str, value):
    """Ask for a setting, prefilled with its value; a whole number when the value is one.

    A flag given on the command line is kept without asking. The server checks the limits. Ctrl-C exits.
    """
    if cli_options.option_was_explicit(param):
        return value
    number = isinstance(value, int)

    def validate(text: str) -> bool | str:
        if number:
            return text.strip().isdigit() or "Enter a whole number."
        return bool(text.strip()) or "This can't be empty."

    answer = questionary.text(message, default=str(value), validate=validate, style=PROMPT_STYLE).ask()
    if answer is None:
        raise typer.Exit()
    return int(answer) if number else answer.strip()
