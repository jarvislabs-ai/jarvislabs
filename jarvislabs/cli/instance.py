"""Machine commands — lifecycle, SSH, exec, and file transfer (registered on root app)."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated

import typer

from jarvislabs.cli import options as cli_options, render, state
from jarvislabs.cli.app import app, get_client
from jarvislabs.cli.options import option_was_explicit
from jarvislabs.constants import (
    DEFAULT_INSTANCE_NAME,
    DEFAULT_MOUNT_DIR,
    DEFAULT_NUM_GPUS,
    DEFAULT_STORAGE_GB,
    DEFAULT_TEMPLATE,
    LEGACY_MOUNT_PATH,
    VM_MOUNT_ROOT,
)
from jarvislabs.exceptions import SSHError, ValidationError
from jarvislabs.instances import CLUSTER_FS_RESUME_ERROR, VM_FS_MAX, check_repeats, fill_folders, is_cpu_vm
from jarvislabs.models import FilesystemMount
from jarvislabs.ssh import (
    build_remote_shell_command,
    build_scp_command,
    harden_ssh_parts,
    parse_ssh_command,
    split_ssh_command,
)

if TYPE_CHECKING:
    from jarvislabs.client import Client
    from jarvislabs.models import Instance

_MACHINE_PANEL = "Machine Management"
_FS_HELP = (
    f"Filesystem to attach, as ID or, on a VM, ID:FOLDER. On a VM it mounts at {VM_MOUNT_ROOT}FOLDER "
    f"(default: {VM_MOUNT_ROOT}fs_ID); repeat --fs for up to 3. On a container it mounts at {LEGACY_MOUNT_PATH}."
)
_RESUME_FS_HELP = (
    "Filesystem to attach, as ID or, on a VM, ID:FOLDER. On a VM it adds this filesystem at "
    f"{VM_MOUNT_ROOT}FOLDER (default: {VM_MOUNT_ROOT}fs_ID), or moves an attached one to "
    f"{VM_MOUNT_ROOT}FOLDER; other attached filesystems keep their current paths (including {LEGACY_MOUNT_PATH}). "
    f"On a container it replaces the filesystem at {LEGACY_MOUNT_PATH}."
)
_ACCESS_PANEL = "Remote Access"


def _require_running_for_ssh(machine_id: int, status: str) -> None:
    if status == "Preempting":
        render.warning(f"Instance {machine_id} is preempting — SSH will disconnect when pause begins.")
        return
    if status != "Running":
        if status == "Paused":
            render.die(f"Instance {machine_id} is paused. Resume it first: jl resume {machine_id}")
        if status in {"Creating", "Resuming"}:
            render.die(f"Instance {machine_id} is not ready yet (status: {status}). Wait for it to reach Running.")
        render.die(f"Instance {machine_id} is not available for SSH (status: {status}).")


def _ssh_parts_or_die(inst: Instance) -> list[str]:
    try:
        return harden_ssh_parts(split_ssh_command(inst.ssh_command))
    except SSHError:
        render.die(f"Cannot parse SSH command: {inst.ssh_command}")


def _resolve_ssh(machine_id: int) -> tuple[Instance, list[str]]:
    client = get_client()
    with render.spinner("Fetching instance..."):
        inst = client.instances.get(machine_id)

    _require_running_for_ssh(machine_id, inst.status)

    if not inst.ssh_command:
        render.die(f"Instance {machine_id} has no SSH command (status: {inst.status}).")

    return inst, _ssh_parts_or_die(inst)


def remote_home(ssh_command: str | None) -> str:
    """Derive the remote home/workspace directory from the SSH command.

    Containers run as root and use /home as a workspace.
    VMs run as a regular user (ubuntu, cloud, …) whose home is /home/<user>.
    """
    if ssh_command:
        try:
            info = parse_ssh_command(ssh_command)
            if info.user and info.user != "root":
                return f"/home/{info.user}"
        except SSHError:
            pass
    return "/home"


def default_upload_dest(source: Path, ssh_command: str | None = None) -> str:
    name = source.name or source.resolve().name
    return f"{remote_home(ssh_command)}/{name}"


def _default_download_dest(source: str) -> str:
    cleaned = source.rstrip("/")
    name = PurePosixPath(cleaned).name
    if not name:
        raise ValueError(f"Cannot infer a local destination from remote path: {source}")
    return name


def _transfer_json(parts: list[str], payload: dict) -> None:
    """Run a transfer command captured and emit the JSON result. Exits nonzero on failure."""
    completed = subprocess.run(parts, capture_output=True, text=True, check=False)
    render.print_json(payload | {"exit_code": completed.returncode})
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def parse_fs(values: list[str] | None, fs_id: int | None = None) -> list[FilesystemMount]:
    """Turn --fs values ("7" or "7:datasets"), and the older --fs-id, into filesystems."""
    mounts = [FilesystemMount(fs_id=fs_id)] if fs_id is not None else []
    for value in values or []:
        fs, sep, folder = value.partition(":")
        if not re.fullmatch(r"[0-9]+", fs) or (sep and not folder):
            render.die(f"--fs takes ID or ID:FOLDER (e.g. --fs 7:datasets), got {value!r}.")
        mounts.append(FilesystemMount(fs_id=int(fs), mount_path=f"{VM_MOUNT_ROOT}{folder}" if folder else None))
    return mounts


def container_fs(requested: list[FilesystemMount]) -> int | None:
    """Return the one filesystem ID a container takes from --fs, or None when none was given."""
    if len(requested) > 1:
        render.die("A container takes one filesystem.")
    if requested and requested[0].mount_path not in (None, LEGACY_MOUNT_PATH, f"{VM_MOUNT_ROOT}{DEFAULT_MOUNT_DIR}"):
        render.die(f"A container's filesystem is always at {LEGACY_MOUNT_PATH}.")
    return requested[0].fs_id if requested else None


def _ids(fs_ids: list[int]) -> str:
    """Name filesystems for a message: "7", "7 and 8", "7, 8 and 9", or "no filesystems"."""
    names = [str(i) for i in fs_ids]
    if not names:
        return "no filesystems"
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _too_many(fs_ids: list[int]) -> str:
    return f"A VM can have up to {VM_FS_MAX} filesystems, and this would give it {len(fs_ids)}: {_ids(fs_ids)}."


def merge_vm_fs(
    inst: Instance, requested: list[FilesystemMount], remove: list[int], no_fs: bool
) -> list[FilesystemMount]:
    """Return the filesystems a VM has after resume: its own, less --remove-fs or --no-fs, plus --fs."""
    current = {f.fs_id: f for f in inst.filesystems}
    for fs_id in remove:
        if fs_id not in current:
            render.die(f"Filesystem {fs_id} is not on instance {inst.machine_id}. It has {_ids(list(current))}.")
    merged = {} if no_fs else {i: f for i, f in current.items() if i not in remove}
    for f in requested:
        # --fs ID on a filesystem the VM has keeps its mount path; --fs ID:FOLDER moves it.
        if f.mount_path is not None or f.fs_id not in merged:
            merged[f.fs_id] = f
    if len(merged) > VM_FS_MAX:
        render.die(
            f"{_too_many(list(merged))} It has {_ids(list(current))}. Attach fewer, or detach some with --remove-fs."
        )
    return fill_folders(list(merged.values()), inst.filesystems)


def fs_change(before: list[FilesystemMount], after: list[FilesystemMount]) -> str:
    """Describe the filesystems for the confirm prompt, marking each one kept, added, moved or removed."""
    old = {f.fs_id: f.mount_path for f in before}
    parts = []
    for f in after:
        if f.fs_id not in old:
            parts.append(f"{f.fs_id} {f.mount_path} (added)")
        elif old[f.fs_id] != f.mount_path:
            parts.append(f"{f.fs_id} {old[f.fs_id]} → {f.mount_path} (moved)")
        else:
            parts.append(f"{f.fs_id} {f.mount_path} (kept)")
    kept = {f.fs_id for f in after}
    parts += [f"{i} {p} (removed)" for i, p in old.items() if i not in kept]
    return "fs: " + (", ".join(parts) or "none")


def resolve_vm_template(vm: bool, template: str, http_ports: str) -> str:
    """Validate the --vm/--template/--http-ports combination. VMs use the "vm" template."""
    if vm:
        if template != DEFAULT_TEMPLATE:
            render.die("--vm and --template cannot be used together.")
        template = "vm"
        if http_ports:
            render.die("--http-ports is not supported with --vm. VMs are SSH-only.")
    if template.strip().lower() == "vm" and not vm:
        render.die("Use --vm instead of --template vm.")
    return template


@app.command("list", rich_help_panel=_MACHINE_PANEL)
def instance_list(
    json_output: cli_options.JsonOption = False,
) -> None:
    """List all instances."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching instances..."):
        instances = client.instances.list()
        currency = client.account.currency()

    if state.json_output:
        render.print_json(instances)
        return

    render.instances_table(instances, currency)


@app.command("get", rich_help_panel=_MACHINE_PANEL)
def instance_get(
    machine_id: Annotated[int, typer.Argument(help="Instance ID.")],
    json_output: cli_options.JsonOption = False,
) -> None:
    """Show details of a specific instance."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching instance..."):
        inst = client.instances.get(machine_id)
        currency = client.account.currency()

    if state.json_output:
        render.print_json(inst)
        return

    render.instance_detail(inst, currency)


@app.command("create", rich_help_panel=_MACHINE_PANEL)
def instance_create(
    gpu: Annotated[str | None, typer.Option("--gpu", "-g", help="GPU type (e.g. H100, A100, L4).")] = None,
    vm: Annotated[bool, typer.Option("--vm", help="Create a VM instance (SSH-only, no container).")] = False,
    cpu: Annotated[bool, typer.Option("--cpu", help="Create a CPU VM. Requires --vm.")] = False,
    vcpus: Annotated[int | None, typer.Option("--vcpus", help="CPU VM vCPU count.")] = None,
    ram: Annotated[int | None, typer.Option("--ram", help="CPU VM RAM in GB.")] = None,
    template: Annotated[
        str, typer.Option("--template", "-t", help="Framework template for container instances.")
    ] = DEFAULT_TEMPLATE,
    storage: Annotated[int, typer.Option("--storage", "-s", help="Storage in GB.")] = DEFAULT_STORAGE_GB,
    name: Annotated[str, typer.Option("--name", "-n", help="Instance name.")] = DEFAULT_INSTANCE_NAME,
    num_gpus: Annotated[int, typer.Option("--num-gpus", help="Number of GPUs.")] = DEFAULT_NUM_GPUS,
    region: Annotated[str | None, typer.Option("--region", help="Optional region pin (IN1, IN2, IN3).")] = None,
    http_ports: Annotated[
        str, typer.Option("--http-ports", help="Comma-separated HTTP ports to expose (e.g. 7860,8080).")
    ] = "",
    script_id: Annotated[str | None, typer.Option("--script-id", help="Startup script ID to run on launch.")] = None,
    script_args: Annotated[str, typer.Option("--script-args", help="Arguments passed to startup script.")] = "",
    fs_id: Annotated[int | None, typer.Option("--fs-id", hidden=True)] = None,
    fs: Annotated[list[str] | None, typer.Option("--fs", help=_FS_HELP)] = None,
    spot: Annotated[
        bool,
        typer.Option("--spot", help="Create a preemptible spot instance (GPU container, GPU VM, or CPU VM)."),
    ] = False,
    vpc_id: Annotated[
        str | None,
        typer.Option("--vpc-id", help="VPC to place the VM in. Defaults to the region's default VPC."),
    ] = None,
    security_groups: cli_options.SecurityGroupsOption = None,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Create a new GPU or CPU instance (container or VM)."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)

    if cpu:
        if not vm:
            render.die("--cpu requires --vm.")
        if gpu is not None:
            render.die("--cpu cannot be used with --gpu.")
        if (vcpus is None) != (ram is None):
            render.die("CPU VM sizing requires both --vcpus and --ram.")
        if option_was_explicit("template"):
            render.die("--template is not supported with CPU VMs.")
        if option_was_explicit("num_gpus"):
            render.die("--num-gpus is not supported with CPU VMs.")
        if option_was_explicit("storage") and storage < DEFAULT_STORAGE_GB:
            render.die(f"CPU VMs require at least {DEFAULT_STORAGE_GB}GB storage.")
        if http_ports:
            render.die("--http-ports is not supported with CPU VMs.")
        if script_id is not None or script_args:
            render.die("Startup scripts are not supported with CPU VMs.")

    template = resolve_vm_template(vm, template, http_ports)
    if not cpu and gpu is None:
        render.die("GPU type is required. Use --gpu <type>, or use --vm --cpu for a CPU VM.")
    if vpc_id and not vm:
        render.die("--vpc-id requires --vm. Containers cannot join a VPC.")
    if security_groups and not vm:
        render.die("--security-group requires --vm. Containers do not support security groups.")
    if fs_id is not None and fs:
        render.die("--fs-id cannot be used with --fs.")
    requested = parse_fs(fs, fs_id)
    if vm:
        filesystems = fill_folders(requested) if (requested and fs_id is None) else None
    else:
        filesystems, fs_id = None, container_fs(requested)

    client = get_client() if cpu else None
    if security_groups and region is None and vpc_id is None:
        # A VM and its security groups share a region.
        client = client or get_client()
        with render.spinner("Resolving security group..."):
            region = client.security_groups.get(security_groups[0]).region
    resolved_cpu_region: str | None = None
    if cpu:
        # A VM and its VPC share a region, so the VPC decides before plan resolution.
        if vpc_id and region is None:
            with render.spinner("Resolving VPC..."):
                region = client.vpcs.get(vpc_id).region
        with render.spinner("Resolving CPU VM plan..."):
            plan_kwargs = {"vcpus": vcpus, "ram": ram, "region": region}
            if spot:
                plan_kwargs["is_spot"] = True
            vcpus, ram, resolved_cpu_region = client.instances.resolve_cpu_vm_plan(**plan_kwargs)
        region = resolved_cpu_region

    if cpu:
        details = [
            f"cpu={vcpus} vCPU / {ram}GB RAM",
            f"storage={storage}GB",
            f"name={name!r}",
            f"region={render.region_label(resolved_cpu_region)}",
        ]
        if spot:
            details.append("spot=true")
    else:
        details = [f"gpu={num_gpus}x {gpu}", f"template={template}", f"storage={storage}GB", f"name={name!r}"]
        if spot:
            details.append("spot=true")
    if region and not cpu:
        details.append(f"region={render.region_input_label(region)}")
    if http_ports:
        details.append(f"http_ports={http_ports!r}")
    if script_id:
        details.append(f"script_id={script_id}")
    if script_args:
        details.append(f"script_args={script_args!r}")
    if requested:
        mounts = filesystems or (
            fill_folders(requested) if cpu else [FilesystemMount(fs_id=fs_id, mount_path=LEGACY_MOUNT_PATH)]
        )
        details.append("fs: " + ", ".join(f"{f.fs_id} {f.mount_path}" for f in mounts))
    if vpc_id:
        details.append(f"vpc={vpc_id}")
    if security_groups:
        details.append(f"security_groups={','.join(security_groups)}")
    noun = "CPU VM" if cpu else ("VM" if template == "vm" else "instance")
    if spot and (template == "vm" or cpu):
        nvme_note = " (ephemeral local NVMe SSD is wiped on pause)" if not cpu else ""
        render.warning(f"Spot VMs have a 60s grace period before automatic pause{nvme_note} and always resume as Spot.")
    prompt = f"Create {noun} ({', '.join(details)})?"
    if not render.confirm(prompt, skip=state.yes):
        raise typer.Exit()

    if client is None:
        client = get_client()
    with render.spinner(f"Creating {noun} — this may take a few seconds..."):
        inst = client.instances.create(
            gpu_type=gpu,
            num_gpus=num_gpus,
            template=template,
            cpu=cpu,
            vcpus=vcpus,
            ram=ram,
            storage=storage,
            name=name,
            region=region,
            http_ports=http_ports,
            script_id=script_id,
            script_args=script_args,
            fs_id=fs_id,
            filesystems=filesystems,
            is_spot=spot,
            vpc_id=vpc_id,
            # An empty list would leave the VM open to all traffic. None means the default group.
            security_group_ids=security_groups or None,
        )

    _show_launch_result(inst, client, "Instance" if noun == "instance" else noun)


def _show_launch_result(inst: Instance, client: Client, label: str) -> None:
    message = f"{label} {inst.machine_id} is {inst.status}."
    running = inst.status == "Running"
    if state.json_output:
        render.print_json(inst if running else inst.model_dump() | {"error": message})
    else:
        if running:
            render.success(message)
        render.instance_detail(inst, client.account.currency())
    if not running:
        raise typer.Exit(code=1)


@app.command("rename", rich_help_panel=_MACHINE_PANEL)
def instance_rename(
    machine_id: Annotated[int, typer.Argument(help="Instance ID to rename.")],
    name: Annotated[str, typer.Option("--name", "-n", help="New instance name.")],
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Rename an instance."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    if not render.confirm(f"Rename instance {machine_id} to {name!r}?", skip=state.yes):
        raise typer.Exit()

    client = get_client()
    with render.spinner("Renaming instance..."):
        client.instances.get(machine_id)
        client.instances.rename(machine_id, name)

    if state.json_output:
        render.print_json({"success": True, "machine_id": machine_id, "name": name})
        return

    render.success(f"Instance {machine_id} renamed to {name!r}.")


@app.command("pause", rich_help_panel=_MACHINE_PANEL)
def instance_pause(
    machine_id: Annotated[int, typer.Argument(help="Instance ID to pause.")],
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Pause a running instance. Its storage is still billed while it is paused."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    client = get_client()
    with render.spinner("Checking instance..."):
        client.instances.get(machine_id)

    if not render.confirm(f"Pause instance {machine_id}?", skip=state.yes):
        raise typer.Exit()

    with render.spinner("Pausing instance..."):
        client.instances.pause(machine_id)

    if state.json_output:
        render.print_json({"success": True, "machine_id": machine_id})
        return

    render.success(f"Instance {machine_id} paused.")


@app.command("resume", rich_help_panel=_MACHINE_PANEL)
def instance_resume(
    machine_id: Annotated[int, typer.Argument(help="Instance ID to resume.")],
    gpu: Annotated[str | None, typer.Option("--gpu", "-g", help="Resume with a different GPU type.")] = None,
    num_gpus: Annotated[int | None, typer.Option("--num-gpus", help="Change number of GPUs.")] = None,
    vcpus: Annotated[int | None, typer.Option("--vcpus", help="CPU VM vCPU count.")] = None,
    ram: Annotated[int | None, typer.Option("--ram", help="CPU VM RAM in GB.")] = None,
    storage: Annotated[
        int | None, typer.Option("--storage", "-s", help="Expand storage (GB). Can only increase.")
    ] = None,
    name: Annotated[str | None, typer.Option("--name", "-n", help="Rename instance.")] = None,
    http_ports: Annotated[
        str, typer.Option("--http-ports", help="Comma-separated HTTP ports to expose (e.g. 7860,8080).")
    ] = "",
    script_id: Annotated[str | None, typer.Option("--script-id", help="Startup script ID to use on resume.")] = None,
    script_args: Annotated[
        str | None, typer.Option("--script-args", help="Arguments passed to startup script.")
    ] = None,
    fs_id: Annotated[int | None, typer.Option("--fs-id", hidden=True)] = None,
    fs: Annotated[list[str] | None, typer.Option("--fs", help=_RESUME_FS_HELP)] = None,
    remove_fs: Annotated[
        list[int] | None, typer.Option("--remove-fs", help="Detach this filesystem from the VM. Repeatable.")
    ] = None,
    no_fs: Annotated[
        bool,
        typer.Option(
            "--no-fs",
            help="Detach all filesystems from the VM. Together with --fs, attach only those; "
            "one the VM already had keeps its mount path.",
        ),
    ] = False,
    spot: Annotated[
        bool,
        typer.Option(
            "--spot",
            help=(
                "Resume a container as spot (containers default to on-demand). "
                "VMs cannot switch tiers and always resume in their original Spot/On-Demand tier."
            ),
        ),
    ] = False,
    vpc_id: Annotated[
        str | None,
        typer.Option("--vpc-id", help="Move the VM into this VPC on resume. Omit to keep its current VPC."),
    ] = None,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Resume a paused instance. Optionally swap GPU, expand storage, rename, or change filesystems."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    if (vcpus is None) != (ram is None):
        render.die("CPU VM sizing requires both --vcpus and --ram.")
    remove_fs = remove_fs or []
    if fs_id is not None and (fs or remove_fs or no_fs):
        render.die("--fs-id cannot be used with --fs, --remove-fs or --no-fs.")
    requested = parse_fs(fs, fs_id)
    # Checks that need no instance run first. Folder rules wait: a container takes no folder but jl_fs.
    check_repeats(requested)
    if no_fs and len(requested) > VM_FS_MAX:
        render.die(f"{_too_many([f.fs_id for f in requested])} Attach fewer.")
    if no_fs and remove_fs:
        render.die("--remove-fs cannot be used with --no-fs.")
    for f in requested:
        if f.fs_id in remove_fs:
            render.die(f"Filesystem {f.fs_id} can't be both removed and attached.")
    filesystems: list[FilesystemMount] | None = None
    fs_line = None
    client: Client | None = None
    if requested or remove_fs or no_fs:
        client = get_client()
        with render.spinner("Checking instance..."):
            inst = client.instances.get(machine_id)
        if inst.status == "Preempting":
            render.die(
                f"Instance {machine_id} is currently preempting and pausing. "
                f"Wait until status is Paused, then run: jl resume {machine_id}"
            )
        if inst.status != "Paused":
            render.die(f"Can only resume a Paused instance (current status: {inst.status})")
        if inst.cluster_id:
            render.die(CLUSTER_FS_RESUME_ERROR)
        if inst.template == "vm" and fs_id is None:
            filesystems = merge_vm_fs(inst, requested, remove_fs, no_fs)
            fs_line = fs_change(inst.filesystems, filesystems)
        else:
            # A container, or --fs-id on a VM, which keeps its meaning for existing scripts:
            # only this filesystem (at /home/jl_fs on containers/GPU VMs, or default mount path on CPU VMs).
            if remove_fs or no_fs:
                render.die("--remove-fs and --no-fs are only for VMs. Use --fs to replace a container's filesystem.")
            fs_id = container_fs(requested)
            target_mounts = (
                fill_folders([FilesystemMount(fs_id=fs_id)], inst.filesystems)
                if is_cpu_vm(inst)
                else [FilesystemMount(fs_id=fs_id, mount_path=LEGACY_MOUNT_PATH)]
            )
            fs_line = fs_change(inst.filesystems, target_mounts)
    changes: list[str] = []
    if gpu:
        changes.append(f"gpu={gpu}")
    if num_gpus is not None:
        changes.append(f"num_gpus={num_gpus}")
    if vcpus is not None and ram is not None:
        changes.append(f"cpu={vcpus} vCPU / {ram}GB RAM")
    if storage is not None:
        changes.append(f"storage={storage}GB")
    if name is not None:
        changes.append(f"name={name!r}")
    if http_ports:
        changes.append(f"http_ports={http_ports!r}")
    if script_id is not None:
        changes.append(f"script_id={script_id}")
    if script_args is not None:
        changes.append(f"script_args={script_args!r}")
    if fs_line:
        changes.append(fs_line)
    if spot:
        changes.append("spot=true")
    if vpc_id:
        changes.append(f"vpc={vpc_id}")

    details = ", ".join(changes) if changes else "current configuration"
    if not render.confirm(f"Resume instance {machine_id} with {details}?", skip=state.yes):
        raise typer.Exit()

    if client is None:
        client = get_client()
    with render.spinner("Resuming instance..."):
        inst = client.instances.resume(
            machine_id,
            gpu_type=gpu,
            num_gpus=num_gpus,
            vcpus=vcpus,
            ram=ram,
            storage=storage,
            name=name,
            http_ports=http_ports,
            script_id=script_id,
            script_args=script_args,
            fs_id=fs_id,
            filesystems=filesystems,
            is_spot=spot if option_was_explicit("spot") else None,
            vpc_id=vpc_id,
        )

    if inst.machine_id != machine_id:
        render.warning(f"Instance ID changed: {machine_id} → {inst.machine_id}")

    _show_launch_result(inst, client, "Instance")


@app.command("destroy", rich_help_panel=_MACHINE_PANEL)
def instance_destroy(
    machine_id: Annotated[int, typer.Argument(help="Instance ID to destroy.")],
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Permanently destroy an instance."""
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    client = get_client()
    with render.spinner("Checking instance..."):
        client.instances.get(machine_id)

    if not render.confirm(
        f"Destroy instance {machine_id}? This cannot be undone.",
        skip=state.yes,
    ):
        raise typer.Exit()

    with render.spinner("Destroying instance..."):
        client.instances.destroy(machine_id)

    if state.json_output:
        render.print_json({"success": True, "machine_id": machine_id})
        return

    render.success(f"Instance {machine_id} destroyed.")


@app.command("ssh", rich_help_panel=_ACCESS_PANEL)
def instance_ssh(
    machine_id: Annotated[int, typer.Argument(help="Instance ID.")],
    print_command: Annotated[
        bool, typer.Option("--print-command", "-p", help="Print SSH command instead of connecting.")
    ] = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """SSH into a running instance."""
    cli_options.apply_command_options(json_output=json_output)
    client = get_client()
    with render.spinner("Fetching instance..."):
        inst = client.instances.get(machine_id)

    if not inst.ssh_command:
        render.die(f"Instance {machine_id} has no SSH command (status: {inst.status}).")

    if print_command:
        render.stdout_console.print(inst.ssh_command, markup=False, highlight=False)
        return

    if state.json_output:
        render.print_json({"ssh_command": inst.ssh_command})
        return

    _require_running_for_ssh(machine_id, inst.status)

    parts = _ssh_parts_or_die(inst)

    render.info(f"Connecting to {machine_id}...")
    raise SystemExit(subprocess.call(parts))


@app.command(
    "exec",
    rich_help_panel=_ACCESS_PANEL,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def instance_exec(
    ctx: typer.Context,
    machine_id: Annotated[int, typer.Argument(help="Instance ID.")],
    json_output: cli_options.JsonOption = False,
) -> None:
    """Execute a command on a running instance."""
    cli_options.apply_command_options(json_output=json_output)
    if not ctx.args:
        render.die(f"No command specified. Use -- to separate: jl exec {machine_id} -- <command>")

    _, parts = _resolve_ssh(machine_id)
    try:
        remote_command = build_remote_shell_command(ctx.args)
    except (SSHError, ValidationError):
        render.die(f"Cannot prepare SSH command for instance {machine_id}.")

    command_label = shlex.join(ctx.args)
    parts.append(remote_command)

    if state.json_output:
        completed = subprocess.run(parts, capture_output=True, text=True, check=False)
        render.print_json(
            {
                "machine_id": machine_id,
                "command": command_label,
                "exit_code": completed.returncode,
                "stdout": getattr(completed, "stdout", ""),
                "stderr": getattr(completed, "stderr", ""),
            }
        )
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
        return

    render.info(f"Executing on {machine_id}: {command_label}")
    exit_code = subprocess.call(parts)
    if exit_code != 0:
        if exit_code == 255:
            render.warning(f"SSH or remote command failed on {machine_id} (exit code 255).")
        else:
            render.warning(f"Command on {machine_id} exited with code {exit_code}.")
    raise SystemExit(exit_code)


@app.command("upload", rich_help_panel=_ACCESS_PANEL)
def instance_upload(
    machine_id: Annotated[int, typer.Argument(help="Instance ID.")],
    source: Annotated[
        Path, typer.Argument(exists=True, readable=True, resolve_path=True, help="Local file or directory to upload.")
    ],
    dest: Annotated[
        str | None, typer.Argument(help="Remote destination path. Defaults to remote home directory.")
    ] = None,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Upload a local file or directory to a running instance."""
    cli_options.apply_command_options(json_output=json_output)
    inst, ssh_parts = _resolve_ssh(machine_id)
    remote_dest = dest or default_upload_dest(source, inst.ssh_command)
    recursive = source.is_dir()

    if dest is not None:
        if recursive:
            remote_prep = remote_dest.rstrip("/") or remote_dest
        else:
            remote_prep = PurePosixPath(remote_dest).parent.as_posix()
        prep_command = build_remote_shell_command(["mkdir", "-p", remote_prep])
        if subprocess.call([*ssh_parts, prep_command]) != 0:
            render.die(f"Failed to prepare remote destination {remote_prep}.")

    try:
        parts = build_scp_command(
            inst.ssh_command,
            source=str(source),
            dest=remote_dest,
            upload=True,
            recursive=recursive,
        )
    except SSHError:
        render.die(f"Cannot prepare upload command for instance {machine_id}.")

    if state.json_output:
        _transfer_json(
            parts,
            {
                "machine_id": machine_id,
                "direction": "upload",
                "source": str(source),
                "dest": remote_dest,
                "recursive": recursive,
            },
        )
        return

    render.info(f"Uploading to {machine_id}: {source} -> {remote_dest}")
    raise SystemExit(subprocess.call(parts))


@app.command("download", rich_help_panel=_ACCESS_PANEL)
def instance_download(
    machine_id: Annotated[int, typer.Argument(help="Instance ID.")],
    source: Annotated[str, typer.Argument(help="Remote file or directory to download.")],
    dest: Annotated[
        Path | None, typer.Argument(resolve_path=True, help="Local destination path. Defaults to ./<name>.")
    ] = None,
    recursive: Annotated[bool, typer.Option("--recursive", "-r", help="Download directories recursively.")] = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Download a remote file or directory from a running instance."""
    cli_options.apply_command_options(json_output=json_output)
    inst, _ = _resolve_ssh(machine_id)

    try:
        local_dest = dest or Path(_default_download_dest(source))
    except ValueError as exc:
        render.die(str(exc))

    try:
        parts = build_scp_command(
            inst.ssh_command,
            source=source,
            dest=str(local_dest),
            upload=False,
            recursive=recursive,
        )
    except SSHError:
        render.die(f"Cannot prepare download command for instance {machine_id}.")

    if state.json_output:
        _transfer_json(
            parts,
            {
                "machine_id": machine_id,
                "direction": "download",
                "source": source,
                "dest": str(local_dest),
                "recursive": recursive,
            },
        )
        return

    render.info(f"Downloading from {machine_id}: {source} -> {local_dest}")
    raise SystemExit(subprocess.call(parts))
