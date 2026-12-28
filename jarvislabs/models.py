"""Pydantic models for parsing backend responses.

Request payloads are built as plain dicts in client.py — no Pydantic models
for outbound data. Validation lives as simple if-checks in the client layer.
"""

from __future__ import annotations

import builtins
import re
from datetime import datetime
from typing import Annotated, Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator

from jarvislabs.constants import LEGACY_MOUNT_PATH
from jarvislabs.regions import region_code

# Region fields serialize their internal id to a display code (IN1/IN2/IN3) in
# model dumps, while the attribute keeps the raw id. Two variants preserve each
# field's required/optional contract.
RegionCode = Annotated[str, PlainSerializer(region_code)]
OptionalRegionCode = Annotated[str | None, PlainSerializer(region_code)]

# ── Account ──────────────────────────────────────────────────────────────────


class Balance(BaseModel):
    balance: float
    grants: float


class UserInfo(BaseModel):
    user_id: str
    name: str | None = None
    address1: str | None = None
    address2: str | None = None
    city: str | None = None
    country: str | None = None
    phone_number: str | None = None
    state: str | None = None
    zip_code: str | None = None
    tax_id: str | None = None


class ResourceMetrics(BaseModel):
    running_instances: int
    paused_instances: int
    running_vms: int
    paused_vms: int
    deployments: int
    filesystems: int


# ── SSH Keys ─────────────────────────────────────────────────────────────────


class SSHKey(BaseModel):
    ssh_key: str
    key_name: str
    key_id: str
    user_id: str | None = None


# ── Scripts ──────────────────────────────────────────────────────────────────


class StartupScript(BaseModel):
    script_id: int
    script_name: str | None = None


# ── Filesystems ──────────────────────────────────────────────────────────────


class Filesystem(BaseModel):
    fs_id: int
    fs_name: str | None = None
    storage: int | None = None
    region: OptionalRegionCode = None


class FilesystemMount(BaseModel):
    """A filesystem on a VM and the path where it is mounted.

    When creating or resuming, leave mount_path as None to get the default path
    (/home/jl_filesystems/fs_<fs_id>); on resume, a filesystem the VM already
    has keeps its mount_path.
    """

    fs_id: int
    mount_path: str | None = None


# ── VPCs ─────────────────────────────────────────────────────────────────────


class Vpc(BaseModel):
    vpc_id: str
    name: str | None = None
    region: RegionCode
    cidr: str | None = None
    gateway_ip: str | None = None
    is_default: bool = False
    status: str | None = None


class VpcIP(BaseModel):
    """A private IP allocated in a VPC, and the machine holding it."""

    private_ip: str
    machine_id: int | None = None
    status: str | None = None
    mac_address: str | None = None
    lsp_name: str | None = None


# ── Security Groups ──────────────────────────────────────────────────────────


class SecurityGroupRule(BaseModel):
    """One allow rule. For ICMP, the ports hold the type and code."""

    id: int | None = None
    direction: str
    protocol: str
    port_min: int | None = None
    port_max: int | None = None
    remote_cidr: str | None = None
    description: str | None = None


class SecurityGroup(BaseModel):
    sg_id: str
    name: str | None = None
    region: RegionCode
    status: str | None = None
    is_default: bool = False
    rules: list[SecurityGroupRule] = Field(default_factory=list)
    attached_count: int = 0


class InstanceSecurityGroups(BaseModel):
    """A VM's security groups. ``groups`` is empty when the VM is in none, so all traffic is allowed.

    ``enforced`` is False when the rules only take effect the next time the VM is resumed.
    """

    enforced: bool
    groups: list[SecurityGroup]


# ── InfiniBand Clusters ──────────────────────────────────────────────────────


class FabricCapacity(BaseModel):
    """Free whole-node capacity per GPU type on one InfiniBand fabric."""

    model_config = ConfigDict(extra="ignore")

    fabric: str
    available_nodes: dict[str, int] = Field(default_factory=dict)
    region: OptionalRegionCode = None


class IBCluster(BaseModel):
    """An InfiniBand cluster grouping whole-node GPU VMs on one fabric and VPC."""

    model_config = ConfigDict(extra="ignore")

    cluster_id: str
    name: str
    region: RegionCode
    fabric: str | None = None
    fs_id: int | None = None
    vpc_id: str | None = None
    status: str = "active"
    status_updated_at: datetime | None = None
    created_at: datetime | None = None


class IBClusterNode(BaseModel):
    """A whole-node GPU VM belonging to an InfiniBand cluster."""

    model_config = ConfigDict(extra="ignore")

    machine_id: int
    name: str
    status: str
    gpu_type: str | None = None
    num_gpus: int | None = None
    private_ip: str | None = None
    public_ip: str | None = None
    ssh: str | None = None

    @model_validator(mode="after")
    def normalize_connection_details(self) -> IBClusterNode:
        # Public IPs are released on pause/stop; keep private_ip since cluster nodes always live in a VPC.
        if self.status not in {"Running", "Preempting"}:
            self.public_ip = None
            self.ssh = None
        return self


class IBFabricInfo(BaseModel):
    """InfiniBand fabric summary for a cluster."""

    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    rails_up: int = 0
    rails_total: int = 0
    state: str | None = None
    rate_gbps: int = 0


class IBFabricNode(BaseModel):
    """Per-node InfiniBand rail and bootstrap IP status."""

    model_config = ConfigDict(extra="ignore")

    machine_id: int
    name: str
    status: str
    bootstrap_ip: str | None = None
    rails_up: int = 0


class IBHostfileEntry(BaseModel):
    """One hostfile entry (`<ip> slots=<slots>`) for a running IB node."""

    model_config = ConfigDict(extra="ignore")

    ip: str
    slots: int


class IBFabric(BaseModel):
    """InfiniBand fabric details: rail status, NCCL env, and hostfile."""

    model_config = ConfigDict(extra="ignore")

    cluster_id: str | None = None
    region: OptionalRegionCode = None
    ib_enabled: bool = False
    fabric: IBFabricInfo | None = None
    nodes: list[IBFabricNode] = Field(default_factory=list)
    nccl_env: dict[str, str] = Field(default_factory=dict)
    hostfile: list[IBHostfileEntry] | None = None


class IBClusterDetail(IBCluster):
    """Full cluster detail: metadata, member nodes, and IB fabric details."""

    nodes: list[IBClusterNode] = Field(default_factory=list)
    node_count: int = 0
    ib_fabric: IBFabric | None = None

    @property
    def hostfile_text(self) -> str:
        """MPI/DeepSpeed hostfile lines (`<ip> slots=<N>`) for running IB nodes."""
        entries = (self.ib_fabric.hostfile if self.ib_fabric else None) or []
        return "\n".join(f"{entry.ip} slots={entry.slots}" for entry in entries)


class IBClusterNodesQuote(BaseModel):
    """Price quote for adding nodes to an InfiniBand cluster."""

    model_config = ConfigDict(extra="ignore")

    count: int
    billing: str
    currency: str
    per_node: float
    total: float
    gpu_type: str | None = None


class IBClusterLaunchedNode(BaseModel):
    """One node reserved by an add-nodes call."""

    model_config = ConfigDict(extra="ignore")

    machine_id: int
    name: str


class IBClusterAddNodesResult(BaseModel):
    """Response from launching one or more nodes in an InfiniBand cluster."""

    model_config = ConfigDict(extra="ignore")

    cluster_id: str
    machine_id: int
    name: str
    num_gpus: int
    count: int
    region: OptionalRegionCode = None
    nodes: list[IBClusterLaunchedNode] = Field(default_factory=list)


# ── Templates ─────────────────────────────────────────────────────────────────


class Template(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    description: str | None = None
    category: str | None = None
    versions: str | None = None


# ── Server Meta (for auto-routing + GPU availability) ─────────────────────────


class ServerMetaGPU(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gpu_type: str
    region: RegionCode
    num_free_devices: int = 0
    effective_num_free_devices: int | None = None
    spot_num_free_devices: int | None = None
    price_per_hour: float | None = None
    spot_price: float | None = None
    vram: str | None = None
    arc: str | None = None
    cpus_per_gpu: int | None = None
    ram_per_gpu: int | None = None
    workload_type: str | None = None

    @field_validator("spot_price")
    @classmethod
    def _normalize_spot_price(cls, price: float | None) -> float | None:
        return price if price is not None and price > 0 else None

    @field_validator("num_free_devices", "effective_num_free_devices", mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> int:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 0
        return int(v)

    @property
    def spot_free_devices(self) -> int:
        """Free GPUs a spot instance can use; falls back to num_free_devices if the backend omits the spot count."""
        return self.num_free_devices if self.spot_num_free_devices is None else self.spot_num_free_devices


class ServerMetaResponse(BaseModel):
    server_meta: list[ServerMetaGPU] = Field(default_factory=list)
    cpu_meta: dict[str, Any] = Field(default_factory=dict)


# ── Instance ─────────────────────────────────────────────────────────────────


class Instance(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    machine_id: int
    cost: float = 0.0
    runtime: str | int = Field(default=0, validation_alias=AliasChoices("runtime", "duration"))
    gpu_type: str | None = None
    ram: int | None = None
    storage_gb: int | None = Field(default=None, validation_alias=AliasChoices("storage_gb", "hdd"))
    cores: int | None = None
    template: str = Field(validation_alias=AliasChoices("template", "framework"))
    framework_id: str | None = None
    version: str | None = None
    fs_id: int | None = None
    filesystems: list[FilesystemMount] = Field(default_factory=list)
    num_gpus: int | None = None
    url: str | None = None
    ssh_command: str | None = Field(default=None, validation_alias=AliasChoices("ssh_command", "ssh_str"))
    status: str
    paused_image_size: float | None = Field(default=None, validation_alias=AliasChoices("paused_image_size", "v_size"))
    endpoints: list[str] | None = None
    name: str | None = Field(default=None, validation_alias=AliasChoices("name", "instance_name"))
    is_reserved: bool | None = None
    is_spot: bool | None = None
    preemption_deadline: str | None = None
    committed_resource_id: int | None = None
    reservation_info: dict[str, Any] | None = None
    billing_frequency: str | None = Field(default=None, validation_alias=AliasChoices("billing_frequency", "frequency"))
    vs_url: str | None = None
    deployment_id: str | None = None
    user_id: str | None = None
    disk_type: str | None = None
    public_ip: str | None = None
    private_ip: str | None = None
    vpc_id: str | None = None
    cluster_id: str | None = None
    http_ports: str | None = None
    region: OptionalRegionCode = None

    @field_validator("filesystems", mode="before")
    @classmethod
    def _coerce_filesystems(cls, v: Any) -> Any:
        return [] if v is None else v

    @field_validator("ram", "storage_gb", "cores", mode="before")
    @classmethod
    def _coerce_int(cls, v: Any) -> int | None:
        if v is None:
            return None
        if isinstance(v, str):
            v = re.sub(r"[a-zA-Z]+$", "", v.strip())
            return int(v) if v else None
        return int(v)

    @model_validator(mode="after")
    def read_fs_id_as_filesystems(self) -> Instance:
        # An instance with fs_id but no filesystems has that filesystem at /home/jl_fs.
        if not self.filesystems and self.fs_id is not None:
            self.filesystems = [FilesystemMount(fs_id=self.fs_id, mount_path=LEGACY_MOUNT_PATH)]
        return self

    @model_validator(mode="after")
    def normalize_connection_details(self) -> Instance:
        if self.status in {"Running", "Preempting"}:
            return self

        # Hide connection details while the instance is unavailable.
        self.public_ip = None
        self.ssh_command = None
        self.url = None
        self.vs_url = None
        self.endpoints = None

        # VPC private IPs remain reserved across pause/resume. Private IPs for
        # containers and non-VPC VMs are released, so their stale values are hidden.
        if not self.vpc_id:
            self.private_ip = None

        return self


# ── Response wrappers ────────────────────────────────────────────────────────


class InstanceListResponse(BaseModel):
    success: str | bool
    instances: list[Instance] = Field(default_factory=list)


class StatusResponse(BaseModel):
    status: str
    error: str | None = None
    code: int | str | None = None

    @field_validator("error", mode="before")
    @classmethod
    def _coerce_error_none(cls, v: Any) -> str | None:
        if v is None:
            return None
        if isinstance(v, str):
            raw = v.strip()
            if raw.lower() in {"none", "null", ""}:
                return None
            return raw
        return str(v)

    @field_validator("code", mode="before")
    @classmethod
    def _coerce_code_none(cls, v: Any) -> int | str | None:
        if v is None:
            return None
        if isinstance(v, str):
            raw = v.strip()
            if raw.lower() in {"none", "null", ""}:
                return None
            return raw
        return v


# ── Deployments ──────────────────────────────────────────────────────────────


class WorkerInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # worker_id can be null for a worker that is still being set up.
    worker_id: int | None = None
    status: str
    last_used: str | None = None


class Workers(BaseModel):
    model_config = ConfigDict(extra="ignore")

    total: int = 0
    healthy: int = 0
    provisioning: int = 0
    # Named `list` to match the API; use builtins.list for the annotation.
    list: builtins.list[WorkerInfo] = Field(default_factory=list)


class Deployment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deployment_id: str
    name: str | None = None
    status: str
    error_message: str | None = None
    region: OptionalRegionCode = None
    framework: str | None = None
    gpus_to_use: dict | None = None
    gpus_per_worker: int | None = None
    min_workers: int | None = None
    max_workers: int | None = None
    concurrent_requests: int | None = None
    idle_timeout: int | None = None
    wait_time: int | None = None
    storage: int | None = None
    args: dict | None = None
    env: dict | None = None
    # Set for managed deployments.
    managed_model: ManagedModelSummary | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    workers: Workers = Field(default_factory=Workers)
    queue_depth: int | None = None
    # Total accrued cost of the deployment so far (compute + storage), in `currency`.
    total_cost: float = 0.0
    currency: str = "USD"

    @property
    def model(self) -> str | None:
        return (self.args or {}).get("model")

    @property
    def served_model(self) -> str | None:
        """Model name inference clients must use: the managed model's API name, else the
        served-model-name arg when set, else the model id."""
        if self.managed_model:
            return self.managed_model.api_model_name
        return (self.args or {}).get("served-model-name") or self.model


class DeploymentSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deployment_id: str
    name: str | None = None
    status: str
    region: OptionalRegionCode = None
    start_time: datetime | None = None
    framework: str | None = None
    min_workers: int | None = None
    max_workers: int | None = None
    gpus_to_use: dict | None = None
    concurrent_requests: int | None = None
    gpus_per_worker: int | None = None
    error_message: str | None = None
    managed_model: ManagedModelSummary | None = None
    total_cost: float = 0.0
    currency: str = "USD"


class DeploymentStatus(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deployment_id: str
    region: OptionalRegionCode = None
    status: str


class RegionError(BaseModel):
    region: RegionCode
    error: str


class DeploymentListResult(BaseModel):
    deployments: list[DeploymentSummary] = Field(default_factory=list)
    region_errors: list[RegionError] = Field(default_factory=list)


class _ManagedModelFacts(BaseModel):
    """Facts about a managed model, shared by catalog entries and deployment records."""

    model_config = ConfigDict(extra="ignore")
    model_slug: str
    display_name: str | None = None
    description: str | None = None
    context_length: int | None = None
    model_card_url: str | None = None


class ManagedModelSummary(_ManagedModelFacts):
    """The managed model behind a deployment (``managed_model`` in a deployment record)."""

    # The model name to send in requests to the deployment.
    api_model_name: str | None = None


class ManagedModel(_ManagedModelFacts):
    """A catalog entry: a managed model offered in one region."""

    region: OptionalRegionCode = None
    gpu_type: str | None = None
    gpus_per_worker: int | None = None
    concurrent_requests: int | None = None
    # Cost of one running worker per hour (GPU price x GPUs per worker); filled in by the CLI catalog.
    price_per_hour: float | None = None


class ManagedModelListResult(BaseModel):
    models: list[ManagedModel] = Field(default_factory=list)
    region_errors: list[RegionError] = Field(default_factory=list)
    currency: str | None = None


class ModelPricing(BaseModel):
    currency: str
    input_per_million_tokens: float
    cached_input_per_million_tokens: float | None = None
    output_per_million_tokens: float


class ModelThinking(BaseModel):
    supported: bool = False
    supports_toggle: bool = False
    supported_efforts: list[str] = Field(default_factory=list)
    # Keys to set in chat_template_kwargs: "toggle" and/or "effort" -> the model's parameter name.
    template_parameters: dict[str, str] = Field(default_factory=dict)


class ModelInfo(BaseModel):
    id: str
    name: str | None = None
    description: str | None = None
    context_length: int | None = None
    model_card_url: str | None = None
    input_modalities: list[str] = Field(default_factory=list)
    output_modalities: list[str] = Field(default_factory=list)
    thinking: ModelThinking = Field(default_factory=ModelThinking)
    pricing: ModelPricing | None = None

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls(cls, data: Any) -> Any:
        # The API sends null for metadata a model doesn't have yet; use the defaults instead.
        return {key: value for key, value in data.items() if value is not None} if isinstance(data, dict) else data
