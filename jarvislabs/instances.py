"""Instance lifecycle resource: list, create, pause, resume, destroy, rename."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

from jarvislabs.constants import (
    DEFAULT_INSTANCE_NAME,
    DEFAULT_NUM_GPUS,
    DEFAULT_POLL_TIMEOUT_S,
    DEFAULT_REGION,
    DEFAULT_STORAGE_GB,
    DEFAULT_TEMPLATE,
    FETCH_RETRY_INTERVAL_S,
    LEGACY_MOUNT_PATH,
    POLL_INTERVAL_S,
    RETRY_STATUS_CODES,
    VM_MOUNT_ROOT,
)
from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.models import FilesystemMount, Instance, InstanceListResponse, StatusResponse
from jarvislabs.regions import normalize_region, region_base_url, region_code
from jarvislabs.responses import _backend_msg, _declared_failure, _normalize_success
from jarvislabs.server_meta import (
    _check_gpu_in_region,
    _resolve_region,
    _validate_create_region,
    choose_cpu_vm_plan,
)
from jarvislabs.vpcs import Vpcs

if TYPE_CHECKING:
    from collections.abc import Iterable

    from jarvislabs.ssh_keys import SSHKeys
    from jarvislabs.transport import Transport

_INSTANCE_NAME_RE = re.compile(r"[a-zA-Z0-9 _-]+\Z")
_MOUNT_DIR_RE = re.compile(r"[a-zA-Z0-9_-]+\Z")
MOUNT_DIR_MAX_LENGTH = 33
VM_FS_MAX = 3
CLUSTER_FS_RESUME_ERROR = "Cluster nodes keep their cluster filesystem and cannot change filesystems on resume."


def _validate_instance_name(name: str) -> None:
    if not name or not name.strip():
        raise ValidationError("Instance name cannot be empty")
    if len(name) > 40:
        raise ValidationError("Instance name must be 40 characters or fewer")
    if not _INSTANCE_NAME_RE.fullmatch(name):
        raise ValidationError(
            f"Instance name contains unsupported characters: {name!r}. "
            "Only letters, numbers, spaces, hyphens, and underscores are allowed."
        )


def _validate_vpc_template(vpc_id: str | None, template: str) -> None:
    if vpc_id is not None and template != "vm":
        raise ValidationError("VPCs are only supported for VM instances — containers cannot join a VPC.")


def _resolve_vpc_region(transport: Transport, vpc_id: str, region: str | None) -> str:
    """Return the VPC's region, validating any requested region against it."""
    vpc = Vpcs(transport).get(vpc_id)
    if region and region != vpc.region:
        raise ValidationError(
            f"VPC {vpc_id} is in {region_code(vpc.region)}, "
            f"but the instance region is {region_code(region)}. "
            "A VM and its VPC must be in the same region."
        )
    return vpc.region


def _resolve_security_group_region(
    transport: Transport,
    security_group_ids: list[str],
    region: str | None,
) -> str:
    """Return the security groups' region, validating any requested region against them."""
    from jarvislabs.security_groups import SecurityGroups, _has_id

    all_groups = SecurityGroups(transport).list()
    resolved = region
    for sg_id in dict.fromkeys(security_group_ids):
        sg = next((g for g in all_groups if _has_id(g, sg_id)), None)
        if sg is None:
            raise NotFoundError(f"Security group {sg_id} not found. Check the ID with: jl security-group list")
        if resolved and resolved != sg.region:
            raise ValidationError(
                f"Security group {sg_id} is in {region_code(sg.region)}, "
                f"but the instance region is {region_code(resolved)}. "
                "A VM and its security groups must be in the same region."
            )
        resolved = sg.region
    assert resolved is not None
    return resolved


def _ensure_filesystem_exists(transport: Transport, fs_id: int, region: str | None = None) -> None:
    _ensure_filesystems_exist(transport, [fs_id], region)


def _ensure_filesystems_exist(transport: Transport, fs_ids: Iterable[int], region: str | None = None) -> None:
    resp = transport.request("GET", "filesystem/list")
    if not isinstance(resp, list):
        raise APIError(0, "Failed to fetch filesystems: unexpected response")
    regions = {int(item.get("fs_id", -1)): item.get("region") for item in resp if isinstance(item, dict)}

    for fs_id in fs_ids:
        if fs_id not in regions:
            raise ValidationError(f"Filesystem {fs_id} not found. Check the ID with: jl filesystem list")
        fs_region = regions[fs_id]
        if region and fs_region and fs_region != region:
            raise ValidationError(
                f"Filesystem {fs_id} is in {region_code(fs_region)}, "
                f"but the instance is in {region_code(region)}. "
                f"Filesystems can only be attached to instances in the same region."
            )


def _validate_mount_path(fs_id: int, mount_path: str, current_paths: dict[int, str | None]) -> None:
    if mount_path == LEGACY_MOUNT_PATH:
        if current_paths.get(fs_id) != LEGACY_MOUNT_PATH:
            raise ValidationError(
                f"New VM filesystems mount under {VM_MOUNT_ROOT}; "
                f"{LEGACY_MOUNT_PATH} cannot be used for filesystem {fs_id}."
            )
        return
    if not mount_path.startswith(VM_MOUNT_ROOT):
        raise ValidationError(f"VM filesystem mount_path must start with {VM_MOUNT_ROOT}, got {mount_path!r}.")
    folder = mount_path[len(VM_MOUNT_ROOT) :]
    if not _MOUNT_DIR_RE.fullmatch(folder):
        raise ValidationError(f"The folder name '{folder}' can only use letters, digits, '_' and '-'.")
    if len(folder) > MOUNT_DIR_MAX_LENGTH:
        raise ValidationError(f"The folder name '{folder}' is longer than {MOUNT_DIR_MAX_LENGTH} characters.")


def check_repeats(requested: list[FilesystemMount]) -> None:
    """Check that no filesystem is listed twice."""
    seen_ids: set[int] = set()
    for f in requested:
        if f.fs_id in seen_ids:
            raise ValidationError(
                f"Filesystem {f.fs_id} is listed twice. A filesystem can be attached at one folder only."
            )
        seen_ids.add(f.fs_id)


def _check_mount_paths(
    mounts: Iterable[tuple[int, str]],
    current_paths: dict[int, str | None],
) -> None:
    seen: set[str] = set()
    for fs_id, mount_path in mounts:
        _validate_mount_path(fs_id, mount_path, current_paths)
        lowered = mount_path.lower()
        if lowered in seen:
            raise ValidationError(f"Two filesystems can't use the same mount path, {lowered}.")
        seen.add(lowered)


def fill_folders(requested: list[FilesystemMount], current: Iterable[FilesystemMount] = ()) -> list[FilesystemMount]:
    """Return the requested filesystems with each mount path filled in and checked.

    A filesystem without a mount_path keeps the path it has on this VM (current), or
    else gets /home/jl_filesystems/fs_<fs_id>.
    """
    if len(requested) > VM_FS_MAX:
        raise ValidationError(f"A VM can have up to {VM_FS_MAX} filesystems.")
    check_repeats(requested)
    current_paths = {f.fs_id: f.mount_path for f in current}
    _check_mount_paths(
        [(f.fs_id, f.mount_path) for f in requested if f.mount_path is not None],
        current_paths,
    )
    paths = {f.fs_id: f.mount_path if f.mount_path is not None else current_paths.get(f.fs_id) for f in requested}
    used = {p.lower() for p in paths.values() if p is not None}
    resolved: dict[int, str] = {}
    for fs_id, mount_path in paths.items():
        if mount_path is None:
            default_path = f"{VM_MOUNT_ROOT}fs_{fs_id}"
            if default_path.lower() in used:
                raise ValidationError(
                    f"Give filesystem {fs_id} its own folder (mount_path; with jl, --fs {fs_id}:FOLDER)."
                )
            mount_path = default_path
            used.add(default_path.lower())
        resolved[fs_id] = mount_path
    _check_mount_paths(resolved.items(), current_paths)
    return [FilesystemMount(fs_id=fs_id, mount_path=path) for fs_id, path in resolved.items()]


def _prepare_create_filesystems(
    transport: Transport,
    requested: list[FilesystemMount],
    region: str,
) -> list[FilesystemMount]:
    """Fill mount paths for VM create and check each filesystem exists in region."""
    mounts = fill_folders(requested)
    if mounts:
        _ensure_filesystems_exist(transport, [f.fs_id for f in mounts], region)
    return mounts


def _format_mounts(mounts: Iterable[FilesystemMount]) -> str:
    parts = [f"{m.fs_id} {m.mount_path}" if m.mount_path else str(m.fs_id) for m in mounts]
    return ", ".join(parts) if parts else "none"


def _verify_vm_filesystems(instance: Instance, requested: list[FilesystemMount]) -> None:
    """Raise APIError if attached filesystems differ from what was requested."""
    expected = {(m.fs_id, m.mount_path) for m in requested}
    actual = {(m.fs_id, m.mount_path) for m in instance.filesystems}
    if actual != expected:
        raise APIError(
            0,
            f"VM {instance.machine_id} started, but its attached filesystems do not match the request "
            f"(requested: {_format_mounts(requested)}; attached: {_format_mounts(instance.filesystems)}). "
            f"Check it with: jl get {instance.machine_id}",
        )


def _check_filesystem_options(fs_id: int | None, filesystems: list[FilesystemMount] | None, is_vm: bool) -> None:
    if filesystems is None:
        return
    if not is_vm:
        raise ValidationError("Only VMs take a filesystems list. Give a container its one filesystem with fs_id.")
    if fs_id is not None:
        raise ValidationError("Give either fs_id or filesystems, not both.")


def is_cpu_vm(instance: Instance) -> bool:
    """Return True when an instance row represents a CPU VM."""
    return getattr(instance, "template", None) == "vm" and getattr(instance, "gpu_type", None) == "CPU"


def _vm_resume_spot(instance: Instance, is_spot: bool | None) -> bool:
    paused_spot = instance.is_spot is True
    if is_spot is not None and is_spot != paused_spot:
        tier = "Spot" if paused_spot else "On-Demand"
        raise ValidationError(
            f"VM {instance.machine_id} can only resume as {tier}. "
            "Resume without specifying a tier, or create a new VM to change tiers."
        )
    return paused_spot


def _lifecycle_endpoint(instance: Instance, action: str) -> str:
    """Pick the backend endpoint for a lifecycle action (pause/destroy) by instance kind."""
    if is_cpu_vm(instance):
        return f"templates/vm/cpu/{action}"
    if instance.template == "vm":
        return f"templates/vm/{action}"
    return f"misc/{action}"


class Instances:
    """Instance lifecycle: list, create, pause, resume, destroy."""

    def __init__(self, transport: Transport, ssh_keys: SSHKeys) -> None:
        self._t = transport
        self._ssh_keys = ssh_keys

    def list(self) -> list[Instance]:
        return _fetch_instances(self._t)

    def get(self, machine_id: int) -> Instance:
        return _get_instance(self._t, machine_id)

    def _require_ssh_key(self) -> None:
        if not self._ssh_keys.list():
            raise ValidationError(
                "VM instances require at least one SSH key. Add one with: jl ssh-key add <pubkey-file> --name 'my-key'"
            )

    def resolve_cpu_vm_plan(
        self,
        *,
        vcpus: int | None = None,
        ram: int | None = None,
        region: str | None = None,
        is_spot: bool = False,
    ) -> tuple[int, int, str]:
        """Resolve the CPU VM size and region from backend cpu_meta before prompting."""
        return choose_cpu_vm_plan(
            self._t,
            vcpus=vcpus,
            ram=ram,
            region=normalize_region(region),
            is_spot=is_spot,
        )

    def create(
        self,
        *,
        gpu_type: str | None = None,
        num_gpus: int = DEFAULT_NUM_GPUS,
        template: str = DEFAULT_TEMPLATE,
        cpu: bool = False,
        vcpus: int | None = None,
        ram: int | None = None,
        storage: int = DEFAULT_STORAGE_GB,
        name: str = DEFAULT_INSTANCE_NAME,
        disk_type: str = "ssd",
        http_ports: str = "",
        script_id: str | None = None,
        script_args: str = "",
        fs_id: int | None = None,
        filesystems: list[FilesystemMount] | None = None,
        arguments: str = "",
        region: str | None = None,
        is_spot: bool = False,
        vpc_id: str | None = None,
        security_group_ids: list[str] | None = None,
    ) -> Instance:
        """Create a GPU instance by default, or a CPU VM when cpu=True.

        filesystems attaches up to three filesystems to a VM under
        /home/jl_filesystems/ (default: /home/jl_filesystems/fs_<id>). fs_id
        attaches one (at /home/jl_fs on containers and GPU VMs, or
        /home/jl_filesystems/fs_<id> on CPU VMs).

        The CLI and SDK both use this as their main create entrypoint. CPU VMs
        use a different backend endpoint, so cpu=True explicitly routes into
        the CPU VM flow after rejecting options that only apply to GPU creates.

        ``security_group_ids`` is for VMs only. None joins the region's default
        group; an empty list joins none, which leaves the VM open to all traffic.
        """
        _validate_vpc_template(vpc_id, template)
        if security_group_ids is not None and template != "vm":
            raise ValidationError("Security groups are only supported for VM instances.")
        _check_filesystem_options(
            fs_id,
            filesystems if (template == "vm" or filesystems or fs_id is not None) else None,
            template == "vm",
        )
        if cpu:
            if template != "vm":
                raise ValidationError("CPU instances must be created as VMs. Use: jl create --vm --cpu")
            if gpu_type:
                raise ValidationError("--cpu cannot be used with --gpu.")
            if num_gpus != 1:
                raise ValidationError("--num-gpus is not supported with CPU VMs.")
            if disk_type != "ssd":
                raise ValidationError("--disk-type is not supported with CPU VMs.")
            if http_ports:
                raise ValidationError("--http-ports is not supported with CPU VMs.")
            if script_id is not None or script_args:
                raise ValidationError("Startup scripts are not supported with CPU VMs.")
            if arguments:
                raise ValidationError("--arguments is not supported with CPU VMs.")
            return self.create_cpu_vm(
                vcpus=vcpus,
                ram=ram,
                storage=storage,
                name=name,
                region=region,
                is_spot=is_spot,
                vpc_id=vpc_id,
                security_group_ids=security_group_ids,
                filesystems=filesystems if fs_id is None else [FilesystemMount(fs_id=fs_id)],
            )

        if not gpu_type:
            raise ValidationError("gpu_type is required (e.g. 'A100', 'H100', 'L4')")
        if name:
            _validate_instance_name(name)

        region = normalize_region(region)
        if vpc_id is not None:
            region = _resolve_vpc_region(self._t, vpc_id, region)
        if security_group_ids:
            region = _resolve_security_group_region(self._t, security_group_ids, region)
        if region is None:
            region = _resolve_region(self._t, gpu_type=gpu_type, num_gpus=num_gpus, template=template, is_spot=is_spot)
        else:
            _validate_create_region(
                self._t,
                region=region,
                template=template,
                gpu_type=gpu_type,
                num_gpus=num_gpus,
                is_spot=is_spot,
            )

        if template == "vm":
            self._require_ssh_key()
        if fs_id is not None:
            _ensure_filesystem_exists(self._t, fs_id, region=region)

        payload: dict = {
            "gpu_type": gpu_type,
            "num_gpus": num_gpus,
            "hdd": storage,
            "region": region,
            "name": name,
            "is_spot": is_spot,
            "duration": "hour",
            "disk_type": disk_type,
            "http_ports": http_ports,
            "script_id": script_id,
            "script_args": script_args,
            "fs_id": fs_id,
            "arguments": arguments,
        }
        if vpc_id is not None:
            payload["vpc_id"] = vpc_id
        if security_group_ids is not None:
            payload["security_group_ids"] = security_group_ids
        requested_mounts: list[FilesystemMount] | None = None
        if filesystems:
            requested_mounts = _prepare_create_filesystems(self._t, filesystems, region)
            payload["filesystems"] = [f.model_dump() for f in requested_mounts]
        elif template == "vm" and fs_id is not None:
            requested_mounts = [FilesystemMount(fs_id=fs_id, mount_path=LEGACY_MOUNT_PATH)]

        base_url = region_base_url(region)
        resp = self._t.request(
            "POST",
            f"templates/{template}/create",
            json=payload,
            base_url=base_url,
        )

        machine_id = resp.get("machine_id")
        if not machine_id:
            raise APIError(0, f"Instance creation failed: {_backend_msg(resp)}")

        # Poll until running, then fetch full instance details
        _poll_until_running(self._t, machine_id, region)
        created = _get_instance(self._t, machine_id, retries=3)
        if requested_mounts is not None:
            _verify_vm_filesystems(created, requested_mounts)
        return created

    def create_cpu_vm(
        self,
        *,
        vcpus: int | None,
        ram: int | None,
        storage: int,
        name: str,
        region: str | None,
        is_spot: bool = False,
        vpc_id: str | None = None,
        security_group_ids: list[str] | None = None,
        filesystems: list[FilesystemMount] | None = None,
    ) -> Instance:
        """Create a CPU VM through the dedicated backend endpoint.

        CPU VM plans are resolved from backend cpu_meta so the CLI does not
        duplicate the backend's allowed vCPU/RAM combinations.
        """
        if (vcpus is None) != (ram is None):
            raise ValidationError("CPU VM sizing requires both --vcpus and --ram.")
        if storage < DEFAULT_STORAGE_GB:
            raise ValidationError(f"CPU VMs require at least {DEFAULT_STORAGE_GB}GB storage.")
        if name:
            _validate_instance_name(name)
        self._require_ssh_key()

        normalized_region = normalize_region(region)
        if vpc_id is not None:
            normalized_region = _resolve_vpc_region(self._t, vpc_id, normalized_region)
        if security_group_ids:
            normalized_region = _resolve_security_group_region(self._t, security_group_ids, normalized_region)
        selected_vcpus, selected_ram, selected_region = choose_cpu_vm_plan(
            self._t,
            vcpus=vcpus,
            ram=ram,
            region=normalized_region,
            is_spot=is_spot,
        )

        payload: dict = {
            "num_cpus": 1,
            "vcpus": selected_vcpus,
            "ram_gb": selected_ram,
            "hdd": storage,
            "region": selected_region,
            "name": name,
            "is_spot": is_spot,
            "duration": "hour",
            "disk_type": "ssd",
        }
        if vpc_id is not None:
            payload["vpc_id"] = vpc_id
        if security_group_ids is not None:
            payload["security_group_ids"] = security_group_ids
        requested_mounts: list[FilesystemMount] | None = None
        if filesystems:
            requested_mounts = _prepare_create_filesystems(self._t, filesystems, selected_region)
            payload["filesystems"] = [f.model_dump() for f in requested_mounts]

        resp = self._t.request(
            "POST",
            "templates/vm/cpu/create",
            json=payload,
            base_url=region_base_url(selected_region),
        )

        machine_id = resp.get("machine_id")
        if not machine_id:
            raise APIError(0, f"CPU VM creation failed: {_backend_msg(resp)}")

        _poll_until_running(self._t, machine_id, selected_region)
        created = _get_instance(self._t, machine_id, retries=3)
        if requested_mounts is not None:
            _verify_vm_filesystems(created, requested_mounts)
        return created

    def pause(self, machine_id: int) -> bool:
        instance = _get_instance(self._t, machine_id)
        if instance.status == "Preempting":
            raise ValidationError(f"Instance {machine_id} is already preempting and pausing automatically.")
        base_url = region_base_url(instance.region or DEFAULT_REGION)
        endpoint = _lifecycle_endpoint(instance, "pause")

        resp = self._t.request(
            "POST",
            endpoint,
            params={"machine_id": machine_id},
            base_url=base_url,
        )
        if not _normalize_success(resp):
            raise APIError(0, f"Failed to pause instance: {_backend_msg(resp)}")
        return True

    def resume(
        self,
        machine_id: int,
        *,
        gpu_type: str | None = None,
        num_gpus: int | None = None,
        storage: int | None = None,
        name: str | None = None,
        http_ports: str = "",
        script_id: str | None = None,
        script_args: str | None = None,
        fs_id: int | None = None,
        filesystems: list[FilesystemMount] | None = None,
        vcpus: int | None = None,
        ram: int | None = None,
        is_spot: bool | None = None,
        vpc_id: str | None = None,
    ) -> Instance:
        """Resume a paused instance, optionally changing its configuration.

        For VMs, ``is_spot=None`` preserves the VM's original Spot/On-Demand
        tier; passing an explicit mismatched boolean raises ``ValidationError``.
        For containers, ``is_spot=None`` defaults to On-Demand (``False``).

        On a VM, filesystems=None keeps its filesystems, a list replaces them and []
        removes them all. Existing filesystems keep their mount_path (including
        /home/jl_fs) unless moved under /home/jl_filesystems/. fs_id replaces them
        all with that one (at /home/jl_fs on containers and GPU VMs, or
        /home/jl_filesystems/fs_<id> on CPU VMs).
        Cluster nodes cannot change filesystems on resume.
        """
        instance = _get_instance(self._t, machine_id)
        if instance.status == "Preempting":
            raise ValidationError(
                f"Instance {machine_id} is currently preempting and pausing. "
                f"Wait until status is Paused, then run: jl resume {machine_id}"
            )
        if instance.status != "Paused":
            raise ValidationError(f"Can only resume a Paused instance (current status: {instance.status})")
        if name:
            _validate_instance_name(name)
        _validate_vpc_template(vpc_id, instance.template)
        _check_filesystem_options(fs_id, filesystems, instance.template == "vm")
        if instance.cluster_id and (filesystems is not None or fs_id is not None):
            raise ValidationError(CLUSTER_FS_RESUME_ERROR)
        if vpc_id is not None:
            _resolve_vpc_region(self._t, vpc_id, instance.region or DEFAULT_REGION)
        # Resume is region-locked — backend always uses instance's original region
        region = instance.region or DEFAULT_REGION
        base_url = region_base_url(region)
        is_vm = instance.template == "vm"

        if is_cpu_vm(instance):
            if gpu_type is not None:
                raise ValidationError("--gpu is not supported when resuming CPU VMs.")
            if num_gpus is not None:
                raise ValidationError("--num-gpus is not supported when resuming CPU VMs.")
            if http_ports:
                raise ValidationError("--http-ports is not supported when resuming CPU VMs.")
            if script_id is not None or script_args is not None:
                raise ValidationError("Startup scripts are not supported when resuming CPU VMs.")
            return self.resume_cpu_vm(
                instance,
                machine_id=machine_id,
                storage=storage,
                name=name,
                vcpus=vcpus,
                ram=ram,
                is_spot=is_spot,
                vpc_id=vpc_id,
                # fs_id on a CPU VM replaces its filesystems with only this one.
                filesystems=filesystems if fs_id is None else [FilesystemMount(fs_id=fs_id)],
            )

        effective_is_spot = _vm_resume_spot(instance, is_spot) if is_vm else bool(is_spot)
        if vcpus is not None or ram is not None:
            raise ValidationError("--vcpus and --ram are only supported for CPU VMs.")
        # For containers, check a newly attached filesystem before resuming.
        if not is_vm and fs_id is not None and fs_id not in {f.fs_id for f in instance.filesystems}:
            _ensure_filesystem_exists(self._t, fs_id, region=region)

        # Warn early if the requested GPU isn't available in this region
        if gpu_type and gpu_type != instance.gpu_type:
            _check_gpu_in_region(
                self._t,
                gpu_type,
                num_gpus or instance.num_gpus or 1,
                region,
                resume_only=True,
                template=instance.template,
                require_spot=effective_is_spot,
            )
        if effective_is_spot:
            effective_spot_gpu = gpu_type or instance.gpu_type
            if not effective_spot_gpu:
                raise ValidationError("Cannot resume as spot because the instance GPU type is unknown.")
            _check_gpu_in_region(
                self._t,
                effective_spot_gpu,
                num_gpus or instance.num_gpus or 1,
                region,
                resume_only=True,
                template=instance.template,
                require_spot=True,
            )
        if is_vm:
            self._require_ssh_key()

        payload: dict = {
            "machine_id": machine_id,
            "gpu_type": gpu_type or instance.gpu_type,
            "num_gpus": num_gpus or instance.num_gpus,
            "is_spot": effective_is_spot,
            "hdd": storage or instance.storage_gb,
            "name": name or instance.name,
            "duration": "hour",
            "script_id": script_id,
            "http_ports": http_ports,
            "script_args": script_args or "",
            "arguments": "",
        }
        # A VM resume sends fs_id or filesystems only when the caller asks to change them.
        if not is_vm:
            payload["fs_id"] = fs_id if fs_id is not None else instance.fs_id
        elif fs_id is not None:
            payload["fs_id"] = fs_id
        # Omitted vpc_id keeps the VM's current VPC.
        if vpc_id is not None:
            payload["vpc_id"] = vpc_id
        requested_mounts: list[FilesystemMount] | None = None
        if filesystems is not None:
            requested_mounts = fill_folders(filesystems, instance.filesystems)
            payload["filesystems"] = [f.model_dump() for f in requested_mounts]
        elif is_vm and fs_id is not None:
            requested_mounts = [FilesystemMount(fs_id=fs_id, mount_path=LEGACY_MOUNT_PATH)]

        resp = self._t.request(
            "POST",
            f"templates/{instance.template}/resume",
            json=payload,
            base_url=base_url,
        )

        mid = resp.get("machine_id")
        if not mid:
            raise APIError(0, f"Failed to resume instance: {_backend_msg(resp)}")

        _poll_until_running(self._t, mid, region)
        resumed = _get_instance(self._t, mid, retries=3)
        if requested_mounts is not None:
            _verify_vm_filesystems(resumed, requested_mounts)
        return resumed

    def resume_cpu_vm(
        self,
        instance: Instance,
        *,
        machine_id: int,
        storage: int | None,
        name: str | None,
        vcpus: int | None,
        ram: int | None,
        is_spot: bool | None = None,
        vpc_id: str | None = None,
        filesystems: list[FilesystemMount] | None = None,
    ) -> Instance:
        """Resume a CPU VM in its original Spot or On-Demand tier."""
        if instance.cluster_id and filesystems is not None:
            raise ValidationError(CLUSTER_FS_RESUME_ERROR)
        is_spot = _vm_resume_spot(instance, is_spot)
        if (vcpus is None) != (ram is None):
            raise ValidationError("CPU VM sizing requires both --vcpus and --ram.")
        if storage is not None and storage < DEFAULT_STORAGE_GB:
            raise ValidationError(f"CPU VMs require at least {DEFAULT_STORAGE_GB}GB storage.")
        if vcpus is not None and ram is not None:
            choose_cpu_vm_plan(self._t, vcpus=vcpus, ram=ram, region=instance.region, is_spot=is_spot)
        elif is_spot and instance.cores and instance.ram:
            choose_cpu_vm_plan(
                self._t,
                vcpus=instance.cores,
                ram=instance.ram,
                region=instance.region,
                is_spot=True,
            )
        self._require_ssh_key()

        payload: dict = {
            "machine_id": machine_id,
            "num_cpus": 1,
            "hdd": storage or instance.storage_gb,
            "name": name or instance.name,
            "is_spot": is_spot,
        }
        if vcpus is not None and ram is not None:
            payload["vcpus"] = vcpus
            payload["ram_gb"] = ram
        if vpc_id is not None:
            payload["vpc_id"] = vpc_id

        region = instance.region or DEFAULT_REGION
        requested_mounts: list[FilesystemMount] | None = None
        if filesystems is not None:
            requested_mounts = fill_folders(filesystems, instance.filesystems)
            payload["filesystems"] = [f.model_dump() for f in requested_mounts]
        resp = self._t.request(
            "POST",
            "templates/vm/cpu/resume",
            json=payload,
            base_url=region_base_url(region),
        )

        mid = resp.get("machine_id")
        if not mid:
            raise APIError(0, f"Failed to resume CPU VM: {_backend_msg(resp)}")

        _poll_until_running(self._t, mid, region)
        resumed = _get_instance(self._t, mid, retries=3)
        if requested_mounts is not None:
            _verify_vm_filesystems(resumed, requested_mounts)
        return resumed

    def destroy(self, machine_id: int) -> bool:
        instance = _get_instance(self._t, machine_id)
        if instance.status == "Preempting":
            raise ValidationError(
                f"Instance {machine_id} is currently preempting and pausing. "
                f"Wait until status is Paused, then run: jl destroy {machine_id}"
            )
        base_url = region_base_url(instance.region or DEFAULT_REGION)
        endpoint = _lifecycle_endpoint(instance, "destroy")

        try:
            resp = self._t.request(
                "POST",
                endpoint,
                params={"machine_id": machine_id},
                base_url=base_url,
            )
        except APIError as exc:
            if _wait_until_instance_destroying_or_missing(self._t, machine_id):
                return True
            raise exc

        if not _normalize_success(resp):
            if _wait_until_instance_destroying_or_missing(self._t, machine_id):
                return True
            raise APIError(0, f"Failed to destroy instance: {_backend_msg(resp)}")
        return True

    def rename(self, machine_id: int, name: str) -> bool:
        _validate_instance_name(name)

        resp = self._t.request(
            "PUT",
            "machines/machine_name",
            params={"machine_id": machine_id, "machine_name": name},
        )
        if _declared_failure(resp):
            raise APIError(0, f"Failed to rename instance: {_backend_msg(resp)}")
        return True


def _poll_until_running(transport: Transport, machine_id: int, region: str) -> None:
    """Poll /misc/status until Running or Failed. Raises on failure/timeout."""
    base_url = region_base_url(region)
    deadline = time.monotonic() + DEFAULT_POLL_TIMEOUT_S
    transient_errors = 0
    max_transient_errors = 5

    while time.monotonic() < deadline:
        try:
            resp = transport.request(
                "GET",
                "misc/status",
                params={"machine_id": machine_id},
                base_url=base_url,
            )
            status = StatusResponse(**resp)
            transient_errors = 0  # reset on success
        except NotFoundError:
            # 404 = no ErrorLog row yet → still creating, keep polling
            transient_errors = 0
            time.sleep(POLL_INTERVAL_S)
            continue
        except APIError as exc:
            # Only retry transient errors (timeouts, server errors, rate limits).
            # Permanent errors (400, 422, etc.) should fail immediately.
            if exc.status_code not in RETRY_STATUS_CODES | {0}:
                raise
            transient_errors += 1
            if transient_errors >= max_transient_errors:
                raise
            time.sleep(POLL_INTERVAL_S)
            continue

        if status.status in {"Running", "Preempting"}:
            return
        if status.status == "Paused":
            raise APIError(
                0,
                f"Instance {machine_id} transitioned to Paused before becoming Running "
                f"(it may have been preempted). Check it with: jl get {machine_id}",
            )
        if status.status == "Failed":
            code_hint = f" (code={status.code})" if status.code else ""
            raise APIError(0, f"Instance creation failed: {status.error or 'unknown error'}{code_hint}")

        time.sleep(POLL_INTERVAL_S)

    raise APIError(
        0,
        f"Timed out after {DEFAULT_POLL_TIMEOUT_S}s waiting for instance {machine_id} to start. "
        f"It may still come up shortly. Check it with: jl get {machine_id}",
    )


def _fetch_instances(transport: Transport) -> list[Instance]:
    """Fetch all instances."""
    resp = transport.request("GET", "users/fetch")
    if not _normalize_success(resp):
        raise APIError(0, f"Failed to fetch instances: {_backend_msg(resp)}")
    parsed = InstanceListResponse(**resp)
    return parsed.instances


def _get_instance(transport: Transport, machine_id: int, *, retries: int = 0) -> Instance:
    """Fetch a specific instance by machine_id, or raise NotFoundError.

    retries > 0 is used after create/resume to handle brief fetch delays.
    """
    for attempt in range(retries + 1):
        try:
            resp = transport.request("GET", f"users/fetch/{machine_id}")
            if not _normalize_success(resp):
                raise NotFoundError(f"Instance {machine_id} not found")
            instance_data = resp.get("instance")
            if not instance_data:
                raise NotFoundError(f"Instance {machine_id} not found")
            return Instance(**instance_data)
        except NotFoundError as err:
            if attempt < retries:
                time.sleep(FETCH_RETRY_INTERVAL_S)
                continue
            raise NotFoundError(f"Instance {machine_id} not found. Check the ID with: jl list") from err


def _wait_until_instance_destroying_or_missing(
    transport: Transport,
    machine_id: int,
    *,
    retries: int = 20,
    poll_interval_s: float = 1.0,
) -> bool:
    """Return True when the instance is gone or destroy has clearly started."""
    for attempt in range(retries + 1):
        try:
            inst = _get_instance(transport, machine_id)
        except NotFoundError:
            return True
        if str(getattr(inst, "status", "")).lower() == "destroying":
            return True

        if attempt < retries:
            time.sleep(poll_interval_s)

    return False
