"""InfiniBand GPU cluster commands — `jl ib-cluster`.

Thin wrapper over ``client.ib_clusters``: validate inputs before prompting,
fetch live quotes before confirming node launches, call the SDK, and render output.
"""

from __future__ import annotations

import sys
from typing import Annotated

import typer

from jarvislabs.cli import options as cli_options, render, state
from jarvislabs.cli.app import app, get_client
from jarvislabs.constants import CLUSTER_MAX_NODES_PER_ADD, CLUSTER_MIN_NODE_STORAGE_GB
from jarvislabs.exceptions import JarvislabsError, ValidationError
from jarvislabs.ib_clusters import validate_cluster_name, validate_ib_region, validate_node_request

ib_cluster_app = typer.Typer(
    name="ib-cluster",
    help=(
        "Create and manage InfiniBand GPU clusters.\n\n"
        "[dim]Quick examples:[/dim]\n"
        "  [bold]jl ib-cluster fabrics[/bold]                       [rgb(100,100,100)]free nodes per fabric[/rgb(100,100,100)]\n"
        "  [bold]jl ib-cluster create train1 --region IN2 --fabric fabric-1[/bold]\n"
        "                                              [rgb(100,100,100)]create a cluster[/rgb(100,100,100)]\n"
        "  [bold]jl ib-cluster add-nodes <id> --count 2[/bold]      [rgb(100,100,100)]launch IB nodes[/rgb(100,100,100)]\n"
        "  [bold]jl ib-cluster get <id>[/bold]                      [rgb(100,100,100)]nodes, rails, NCCL, hostfile[/rgb(100,100,100)]\n"
        "  [bold]jl ib-cluster hostfile <id> > hostfile[/bold]      [rgb(100,100,100)]export MPI hostfile[/rgb(100,100,100)]\n"
        "  [bold]jl ib-cluster remove-node <id> <mid>[/bold]        [rgb(100,100,100)]destroy one node[/rgb(100,100,100)]\n"
        "  [bold]jl ib-cluster delete <id>[/bold]                   [rgb(100,100,100)]delete an empty cluster[/rgb(100,100,100)]"
    ),
)
app.add_typer(ib_cluster_app, rich_help_panel="Infrastructure")


def _validate_or_die(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValidationError as exc:
        render.die(str(exc))


@ib_cluster_app.command("fabrics")
def ib_cluster_fabrics(
    region: Annotated[
        str | None,
        typer.Option("--region", help="Region to inspect (IN1, IN2 or IN3). Omit to check all IB regions."),
    ] = None,
    gpu: Annotated[str | None, typer.Option("--gpu", "-g", help="Filter to fabrics hosting this GPU type.")] = None,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Show InfiniBand fabrics and free whole-node capacity."""
    cli_options.apply_command_options(json_output=json_output)
    if region is not None:
        _validate_or_die(validate_ib_region, region)
    client = get_client()
    with render.spinner("Fetching InfiniBand fabrics..."):
        fabrics = client.ib_clusters.fabrics(region=region, gpu_type=gpu)

    if state.json_output:
        render.print_json(fabrics)
        return

    render.ib_fabrics_table(fabrics)


@ib_cluster_app.command("list")
def ib_cluster_list(
    json_output: cli_options.JsonOption = False,
) -> None:
    """List active InfiniBand clusters across all regions."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching IB clusters..."):
        clusters = client.ib_clusters.list()

    if state.json_output:
        render.print_json(clusters)
        return

    render.ib_clusters_table(clusters)


@ib_cluster_app.command("get")
def ib_cluster_get(
    cluster_id: Annotated[str, typer.Argument(help="IB cluster ID.")],
    json_output: cli_options.JsonOption = False,
) -> None:
    """Show cluster details, nodes, IB rail status, NCCL env, and hostfile."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching IB cluster..."):
        detail = client.ib_clusters.get(cluster_id)

    if state.json_output:
        render.print_json(detail)
        return

    render.ib_cluster_detail(detail)


@ib_cluster_app.command("hostfile")
def ib_cluster_hostfile(
    cluster_id: Annotated[str, typer.Argument(help="IB cluster ID.")],
    json_output: cli_options.JsonOption = False,
) -> None:
    """Print the MPI/DeepSpeed hostfile for running IB nodes.

    Plain mode exits with code 1 when no IB nodes are running (so redirecting
    `> hostfile` never writes an empty file). `--json` always exits 0 with
    `"hostfile": []` when none are ready yet.
    """
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching IB cluster hostfile..."):
        detail = client.ib_clusters.get(cluster_id)

    entries = (detail.ib_fabric.hostfile if detail.ib_fabric else None) or []
    nccl_env = (detail.ib_fabric.nccl_env if detail.ib_fabric else None) or {}
    if state.json_output:
        render.print_json(
            {
                "cluster_id": detail.cluster_id,
                "hostfile": entries,
                "nccl_env": nccl_env,
            }
        )
        return

    if not entries:
        render.die(f"No running InfiniBand nodes available for hostfile in cluster {cluster_id}.")

    if detail.node_count > len(entries):
        omitted = detail.node_count - len(entries)
        render.warning(
            f"{omitted} of {detail.node_count} node(s) are not Running with active IB rails and were omitted."
        )

    typer.echo(detail.hostfile_text)


@ib_cluster_app.command("create")
def ib_cluster_create(
    name: Annotated[str, typer.Argument(help="Cluster name (max 40 chars; nodes are named '<name>-node-N').")],
    region: Annotated[str, typer.Option("--region", help="Region (IN1, IN2 or IN3).")],
    fabric: Annotated[str, typer.Option("--fabric", help="InfiniBand fabric label (e.g. fabric-1).")],
    fs_id: Annotated[
        int | None, typer.Option("--fs-id", help="Shared filesystem ID mounted at /home/jl_fs on every node.")
    ] = None,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Create an empty InfiniBand cluster pinned to one fabric."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    _validate_or_die(validate_cluster_name, name)
    _validate_or_die(validate_ib_region, region)
    if not fabric.strip():
        render.die("IB cluster creation requires a fabric. Check available fabrics with: jl ib-cluster fabrics")

    region_display = render.region_input_label(region)
    details = [f"name={name.strip()!r}", f"region={region_display}", f"fabric={fabric.strip()}"]
    if fs_id is not None:
        details.append(f"fs_id={fs_id}")
    if not render.confirm(f"Create IB cluster ({', '.join(details)})?", skip=state.yes):
        raise typer.Exit()

    client = get_client()
    with render.spinner("Creating IB cluster..."):
        cluster = client.ib_clusters.create(name=name, region=region, fabric=fabric, fs_id=fs_id)

    if state.json_output:
        render.print_json(cluster)
        return

    render.success(f"IB cluster {cluster.cluster_id} created.")
    render.ib_cluster_summary(cluster)
    render.info(f"Add nodes with: jl ib-cluster add-nodes {cluster.cluster_id} --count 2")


@ib_cluster_app.command("quote")
def ib_cluster_quote(
    cluster_id: Annotated[str, typer.Argument(help="IB cluster ID.")],
    count: Annotated[int, typer.Option("--count", "-c", help=f"Number of nodes (1-{CLUSTER_MAX_NODES_PER_ADD}).")] = 1,
    gpu: Annotated[
        str | None, typer.Option("--gpu", "-g", help="GPU type (auto-detected from fabric if omitted).")
    ] = None,
    storage: Annotated[
        int, typer.Option("--storage", "-s", help=f"Boot disk per node in GB (min {CLUSTER_MIN_NODE_STORAGE_GB}).")
    ] = CLUSTER_MIN_NODE_STORAGE_GB,
    vpc_id: Annotated[str | None, typer.Option("--vpc-id", help="Optional VPC ID.")] = None,
    fs_id: Annotated[int | None, typer.Option("--fs-id", help="Optional filesystem ID.")] = None,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Quote the price of adding nodes to an IB cluster without reserving capacity."""
    cli_options.apply_command_options(json_output=json_output)
    _validate_or_die(validate_node_request, count, storage)
    client = get_client()
    with render.spinner("Fetching price quote..."):
        quote = client.ib_clusters.quote_nodes(
            cluster_id,
            count=count,
            storage=storage,
            gpu_type=gpu,
            vpc_id=vpc_id,
            fs_id=fs_id,
        )

    if state.json_output:
        render.print_json(quote)
        return

    render.ib_cluster_quote(cluster_id, quote, gpu_type=quote.gpu_type or gpu, storage=storage)


@ib_cluster_app.command("add-nodes")
def ib_cluster_add_nodes(
    cluster_id: Annotated[str, typer.Argument(help="IB cluster ID.")],
    count: Annotated[
        int, typer.Option("--count", "-c", help=f"Number of whole-node VMs to launch (1-{CLUSTER_MAX_NODES_PER_ADD}).")
    ] = 1,
    gpu: Annotated[
        str | None, typer.Option("--gpu", "-g", help="GPU type (auto-detected from fabric if omitted).")
    ] = None,
    storage: Annotated[
        int, typer.Option("--storage", "-s", help=f"Boot disk per node in GB (min {CLUSTER_MIN_NODE_STORAGE_GB}).")
    ] = CLUSTER_MIN_NODE_STORAGE_GB,
    name: Annotated[str | None, typer.Option("--name", "-n", help="Custom node name (only with --count 1).")] = None,
    vpc_id: Annotated[
        str | None,
        typer.Option("--vpc-id", help="VPC for the cluster's first node (fixed for the cluster thereafter)."),
    ] = None,
    fs_id: Annotated[
        int | None,
        typer.Option("--fs-id", help="Filesystem ID to mount at /home/jl_fs (defaults to the cluster's filesystem)."),
    ] = None,
    security_groups: cli_options.SecurityGroupsOption = None,
    ssh_keys: cli_options.SSHKeysOption = None,
    detach: Annotated[
        bool, typer.Option("--detach", help="Return right after reserving nodes instead of waiting until Running.")
    ] = False,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Add one or more whole-node IB VMs to a cluster (all-or-nothing placement)."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    _validate_or_die(validate_node_request, count, storage, name=name)

    if not state.yes and state.json_output:
        render.die("--json requires --yes")

    client = get_client()
    resolved_gpu = gpu

    if not state.yes:
        with render.spinner("Fetching cluster and price quote..."):
            cluster = client.ib_clusters.get(cluster_id)
            resolved_gpu = client.ib_clusters.resolve_node_gpu_type(cluster, gpu)
            quote = client.ib_clusters.quote_nodes(
                cluster_id,
                count=count,
                storage=storage,
                gpu_type=resolved_gpu,
                vpc_id=vpc_id,
                fs_id=fs_id,
            )

        noun = "node" if count == 1 else "nodes"
        details = [
            f"region={render.region_label(cluster.region)}",
            f"storage={storage}GB/node",
            f"est. {render.format_cluster_quote(quote)}",
        ]
        if name:
            details.append(f"name={name.strip()!r}")
        if vpc_id:
            details.append(f"vpc={vpc_id}")
        if fs_id is not None:
            details.append(f"fs_id={fs_id}")
        if security_groups:
            details.append(f"security_groups={','.join(security_groups)}")
        if ssh_keys:
            details.append(f"ssh_keys={','.join(ssh_keys)}")
        prompt = f"Add {count} {resolved_gpu} {noun} to IB cluster {cluster.name!r} ({', '.join(details)})?"
        if not render.confirm(prompt, skip=False):
            raise typer.Exit()

    with render.spinner(f"Reserving {count} node(s) in IB cluster {cluster_id}..."):
        result = client.ib_clusters.add_nodes(
            cluster_id,
            count=count,
            storage=storage,
            gpu_type=resolved_gpu,
            name=name,
            vpc_id=vpc_id,
            fs_id=fs_id,
            # An empty list would leave the nodes open to all traffic. None means the default group.
            security_group_ids=security_groups or None,
            ssh_key_ids=ssh_keys or None,
        )

    launched_ids = [node.machine_id for node in result.nodes]
    next_step = f"Check status with: jl ib-cluster get {cluster_id}"

    if detach:
        if state.json_output:
            render.print_json(result)
            return
        noun = "node is" if result.count == 1 else "nodes are"
        render.success(f"{result.count} {noun} launching in IB cluster {cluster_id}.")
        render.ib_cluster_launched_nodes(result)
        render.info(next_step)
        return

    render.info(
        f"Reserved {result.count} node(s) ({', '.join(str(mid) for mid in launched_ids)}). "
        "You can press Ctrl-C at any time; the nodes keep building.\n"
        f"{next_step}"
    )
    try:
        with render.spinner(f"Waiting for {result.count} node(s) to reach Running..."):
            detail = client.ib_clusters.wait_for_nodes(cluster_id, launched_ids)
    except KeyboardInterrupt:
        if state.json_output:
            render.print_json(result)
        else:
            render.info(f"Stopped waiting. The nodes are still building.\n{next_step}")
        raise typer.Exit() from None
    except JarvislabsError as exc:
        if state.json_output:
            render.print_json(
                {
                    "error": str(exc),
                    "reserved": True,
                    "cluster_id": cluster_id,
                    "region": render.region_label(result.region),
                    "launched_nodes": result.nodes,
                }
            )
            sys.exit(1)
        render.error(str(exc))
        render.warning(
            f"Reserved node IDs: {', '.join(str(mid) for mid in launched_ids)} — "
            f"inspect with 'jl ib-cluster get {cluster_id}' before retrying."
        )
        sys.exit(1)

    if state.json_output:
        render.print_json({**detail.model_dump(), "launched_nodes": result.nodes})
        return

    noun = "node is" if result.count == 1 else "nodes are"
    render.success(f"{result.count} {noun} Running in IB cluster {detail.name}.")
    render.ib_cluster_detail(detail)


@ib_cluster_app.command("remove-node")
def ib_cluster_remove_node(
    cluster_id: Annotated[str, typer.Argument(help="IB cluster ID.")],
    machine_id: Annotated[int, typer.Argument(help="Node machine ID to remove.")],
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Remove a node from an IB cluster (permanently destroys the VM)."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    if not render.confirm(
        f"Remove node {machine_id} from IB cluster {cluster_id}? This permanently destroys the VM.",
        skip=state.yes,
    ):
        raise typer.Exit()

    client = get_client()
    with render.spinner(f"Removing node {machine_id} from IB cluster {cluster_id}..."):
        client.ib_clusters.remove_node(cluster_id, machine_id)

    if state.json_output:
        render.print_json({"success": True, "cluster_id": cluster_id, "machine_id": machine_id, "status": "destroying"})
        return

    render.success(f"Removal started for node {machine_id} in IB cluster {cluster_id}.")
    render.info(f"Wait until 'jl ib-cluster get {cluster_id}' shows 0 nodes before deleting the cluster.")


@ib_cluster_app.command("delete")
def ib_cluster_delete(
    cluster_id: Annotated[str, typer.Argument(help="IB cluster ID to delete.")],
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Delete an empty IB cluster. Remove all nodes first."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    if not render.confirm(
        f"Delete IB cluster {cluster_id}? (Its VPC and filesystem are kept.)",
        skip=state.yes,
    ):
        raise typer.Exit()

    client = get_client()
    with render.spinner(f"Deleting IB cluster {cluster_id}..."):
        client.ib_clusters.delete(cluster_id)

    if state.json_output:
        render.print_json({"success": True, "cluster_id": cluster_id})
        return

    render.success(f"IB cluster {cluster_id} deleted.")
