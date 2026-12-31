"""InfiniBand cluster resource — multi-node GPU clusters pinned to one IB fabric.

list() returns clusters from every region in one call; region-scoped calls
(fabrics, create, get, quote, add/remove nodes, delete) route to the
cluster's own region.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

from jarvislabs.constants import (
    CLUSTER_MAX_NODES_PER_ADD,
    CLUSTER_MIN_NODE_STORAGE_GB,
    DEFAULT_POLL_TIMEOUT_S,
    IB_CLUSTER_REGIONS,
    POLL_INTERVAL_S,
    RETRY_STATUS_CODES,
)
from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.instances import _wait_until_instance_destroying_or_missing
from jarvislabs.models import (
    FabricCapacity,
    IBCluster,
    IBClusterAddNodesResult,
    IBClusterDetail,
    IBClusterNodesQuote,
    StatusResponse,
)
from jarvislabs.regions import normalize_region, region_base_url, region_code
from jarvislabs.responses import _backend_msg, _declared_failure
from jarvislabs.ssh_keys import SSHKeys

if TYPE_CHECKING:
    from jarvislabs.transport import Transport

_NAME_RE = re.compile(r"[a-zA-Z0-9 _-]+\Z")
_CLUSTER_NAME_MAX_LEN = 40
_NODE_NAME_MAX_LEN = 50
_TERMINAL_NON_RUNNING_STATUSES = frozenset({"Paused", "Stopped", "Destroying", "Restarted", "Resumed"})
_MAX_NODE_POLL_RETRIES = 5


def validate_ib_region(region: str) -> str:
    """Validate and normalize a region for InfiniBand clusters."""
    internal_region = normalize_region(region)
    if internal_region is None:
        supported = ", ".join(region_code(r) or r for r in IB_CLUSTER_REGIONS)
        raise ValidationError(f"Region is required. Supported InfiniBand regions: {supported}.")
    if internal_region not in IB_CLUSTER_REGIONS:
        supported = ", ".join(region_code(r) or r for r in IB_CLUSTER_REGIONS)
        raise ValidationError(
            f"Region {region_code(internal_region)} does not support InfiniBand clusters. "
            f"Supported regions: {supported}."
        )
    return internal_region


def validate_cluster_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise ValidationError("Cluster name cannot be empty.")
    if len(cleaned) > _CLUSTER_NAME_MAX_LEN:
        raise ValidationError(f"Cluster name must be {_CLUSTER_NAME_MAX_LEN} characters or fewer.")
    if not _NAME_RE.fullmatch(cleaned):
        raise ValidationError(
            f"Cluster name contains unsupported characters: {cleaned!r}. "
            "Only letters, numbers, spaces, hyphens, and underscores are allowed."
        )
    return cleaned


def validate_node_request(count: int, storage: int, name: str | None = None) -> None:
    if not 1 <= count <= CLUSTER_MAX_NODES_PER_ADD:
        raise ValidationError(f"Node count must be between 1 and {CLUSTER_MAX_NODES_PER_ADD}.")
    if storage < CLUSTER_MIN_NODE_STORAGE_GB:
        raise ValidationError(
            f"Cluster nodes require at least {CLUSTER_MIN_NODE_STORAGE_GB}GB storage (got {storage}GB)."
        )
    if name is not None and name.strip():
        cleaned = name.strip()
        if count > 1:
            raise ValidationError("A custom node name can only be used when adding 1 node.")
        if len(cleaned) > _NODE_NAME_MAX_LEN:
            raise ValidationError(f"Node name must be {_NODE_NAME_MAX_LEN} characters or fewer.")
        if not _NAME_RE.fullmatch(cleaned):
            raise ValidationError(
                f"Node name contains unsupported characters: {cleaned!r}. "
                "Only letters, numbers, spaces, hyphens, and underscores are allowed."
            )


class IBClusters:
    """Manage InfiniBand GPU clusters: fabrics, lifecycle, quotes, and nodes."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def list(self) -> list[IBCluster]:
        """List active InfiniBand clusters across all regions."""
        resp = self._t.request("GET", "cluster/list")
        if not isinstance(resp, list):
            raise APIError(0, "Failed to fetch IB clusters: unexpected response")
        return [IBCluster(**item) for item in resp]

    def fabrics(self, region: str | None = None, *, gpu_type: str | None = None) -> list[FabricCapacity]:
        """List InfiniBand fabrics and their free whole-node capacity.

        When ``region`` is omitted, queries all InfiniBand-enabled regions.
        """
        if region is not None:
            internal_region = validate_ib_region(region)
            return self._fetch_region_fabrics(internal_region, gpu_type=gpu_type)

        results: list[FabricCapacity] = []
        for reg in IB_CLUSTER_REGIONS:
            try:
                results.extend(self._fetch_region_fabrics(reg, gpu_type=gpu_type))
            except APIError as exc:
                if exc.status_code == 400:
                    continue
                raise
        return results

    def get(self, cluster_id: str) -> IBClusterDetail:
        """Fetch cluster metadata, member nodes, and IB fabric details."""
        cluster = self._find_cluster(cluster_id)
        return self._fetch_detail(cluster_id, cluster.region)

    def create(self, name: str, region: str, fabric: str, *, fs_id: int | None = None) -> IBCluster:
        """Create an empty InfiniBand cluster pinned to one fabric."""
        cleaned_name = validate_cluster_name(name)
        internal_region = validate_ib_region(region)
        cleaned_fabric = fabric.strip()
        if not cleaned_fabric:
            raise ValidationError(
                "IB cluster creation requires a fabric. Check available fabrics with: jl ib-cluster fabrics"
            )

        payload: dict[str, object] = {
            "name": cleaned_name,
            "region": internal_region,
            "fabric": cleaned_fabric,
        }
        if fs_id is not None:
            payload["fs_id"] = fs_id

        resp = self._t.request(
            "POST",
            "cluster/create",
            json=payload,
            base_url=region_base_url(internal_region),
        )
        if not isinstance(resp, dict) or "cluster_id" not in resp:
            raise APIError(0, f"Failed to create IB cluster: {_backend_msg(resp)}")
        return IBCluster(**resp)

    def resolve_node_gpu_type(self, cluster: IBCluster, gpu_type: str | None = None) -> str:
        """Determine or normalize the GPU type for quoting or adding nodes.

        When ``gpu_type`` is supplied, matches casing against the cluster's
        fabric capacity keys (or uppercases as fallback so e.g. ``h200`` becomes
        ``H200``). When omitted, infers from existing nodes or the cluster's
        homogeneous fabric; raises ValidationError when still indeterminable.
        """
        fabric_keys: list[str] = []
        if cluster.fabric:
            for row in self._fetch_region_fabrics(cluster.region):
                if row.fabric == cluster.fabric:
                    fabric_keys = list(row.available_nodes)
                    break

        if gpu_type and gpu_type.strip():
            raw = gpu_type.strip()
            for key in fabric_keys:
                if key.lower() == raw.lower():
                    return key
            return raw.upper()

        if len(fabric_keys) == 1:
            return fabric_keys[0]

        detail = (
            cluster if isinstance(cluster, IBClusterDetail) else self._fetch_detail(cluster.cluster_id, cluster.region)
        )
        for node in detail.nodes:
            if node.gpu_type:
                return node.gpu_type

        raise ValidationError(
            f"Could not determine the GPU type for IB cluster {cluster.cluster_id}. "
            "Specify gpu_type explicitly (e.g. 'H200' or 'H100')."
        )

    def quote_nodes(
        self,
        cluster_id: str,
        *,
        count: int = 1,
        storage: int = CLUSTER_MIN_NODE_STORAGE_GB,
        gpu_type: str | None = None,
        vpc_id: str | None = None,
        fs_id: int | None = None,
    ) -> IBClusterNodesQuote:
        """Quote the price of adding ``count`` nodes without reserving capacity."""
        validate_node_request(count, storage)
        cluster = self._find_cluster(cluster_id)
        resolved_gpu = self.resolve_node_gpu_type(cluster, gpu_type)
        payload = _build_node_payload(
            count=count,
            storage=storage,
            gpu_type=resolved_gpu,
            vpc_id=vpc_id,
            fs_id=fs_id,
        )
        resp = self._t.request(
            "POST",
            f"cluster/{cluster_id}/nodes/quote",
            json=payload,
            base_url=region_base_url(cluster.region),
        )
        if not isinstance(resp, dict) or "total" not in resp:
            raise APIError(0, f"Failed to quote IB cluster nodes: {_backend_msg(resp)}")
        return IBClusterNodesQuote(**{**resp, "gpu_type": resolved_gpu})

    def add_nodes(
        self,
        cluster_id: str,
        *,
        count: int = 1,
        storage: int = CLUSTER_MIN_NODE_STORAGE_GB,
        gpu_type: str | None = None,
        name: str | None = None,
        vpc_id: str | None = None,
        fs_id: int | None = None,
        security_group_ids: list[str] | None = None,
        ssh_key_ids: list[str] | None = None,
    ) -> IBClusterAddNodesResult:
        """Reserve and start launching ``count`` whole-node VMs in the cluster.

        Placement is all-or-nothing, then nodes are built in parallel. Call
        ``wait_for_nodes`` to wait until every node reaches Running.
        ``security_group_ids`` and ``ssh_key_ids`` work as in ``Instances.create``.
        """
        validate_node_request(count, storage, name=name)
        cluster = self._find_cluster(cluster_id)
        resolved_gpu = self.resolve_node_gpu_type(cluster, gpu_type)
        payload = _build_node_payload(
            count=count,
            storage=storage,
            gpu_type=resolved_gpu,
            name=name,
            vpc_id=vpc_id,
            fs_id=fs_id,
            security_group_ids=security_group_ids,
            ssh_ids=None if ssh_key_ids is None else SSHKeys(self._t).ssh_ids(ssh_key_ids),
        )
        resp = self._t.request(
            "POST",
            f"cluster/{cluster_id}/nodes",
            json=payload,
            base_url=region_base_url(cluster.region),
        )
        if not isinstance(resp, dict) or "machine_id" not in resp:
            raise APIError(0, f"Failed to add nodes to IB cluster: {_backend_msg(resp)}")
        result = IBClusterAddNodesResult(**{**resp, "region": cluster.region})
        if len(result.nodes) != count:
            raise APIError(
                0,
                f"Incomplete launch response for IB cluster {cluster_id}: "
                f"expected {count} node(s), got {len(result.nodes)}. "
                f"Check status with: jl ib-cluster get {cluster_id}",
            )
        return result

    def wait_for_nodes(
        self,
        cluster_id: str,
        machine_ids: list[int],
        *,
        timeout: float = DEFAULT_POLL_TIMEOUT_S,
    ) -> IBClusterDetail:
        """Poll until every launched node reaches Running or fails, then verify against cluster detail."""
        cluster = self._find_cluster(cluster_id)
        requested_ids = list(dict.fromkeys(machine_ids))
        if not requested_ids:
            return self._fetch_detail(cluster_id, cluster.region)

        base_url = region_base_url(cluster.region)
        pending = list(requested_ids)
        running: list[int] = []
        failed: dict[int, str] = {}
        transient_errors: dict[int, int] = {}
        not_found_errors: dict[int, int] = {}
        deadline = time.monotonic() + timeout

        while pending and time.monotonic() < deadline:
            for mid in list(pending):
                if time.monotonic() >= deadline:
                    break
                try:
                    resp = self._t.request("GET", "misc/status", params={"machine_id": mid}, base_url=base_url)
                    status = StatusResponse(**resp)
                    transient_errors[mid] = 0
                    not_found_errors[mid] = 0
                except NotFoundError:
                    not_found_errors[mid] = not_found_errors.get(mid, 0) + 1
                    if not_found_errors[mid] >= _MAX_NODE_POLL_RETRIES:
                        pending.remove(mid)
                        failed[mid] = "machine not found while waiting for startup"
                    continue
                except APIError as exc:
                    if exc.status_code not in RETRY_STATUS_CODES | {0}:
                        raise
                    transient_errors[mid] = transient_errors.get(mid, 0) + 1
                    if transient_errors[mid] >= _MAX_NODE_POLL_RETRIES:
                        raise
                    continue

                if status.status == "Running":
                    pending.remove(mid)
                    running.append(mid)
                elif status.status == "Failed":
                    pending.remove(mid)
                    code_hint = f" (code={status.code})" if status.code else ""
                    failed[mid] = f"{status.error or 'unknown error'}{code_hint}"
                elif status.status in _TERMINAL_NON_RUNNING_STATUSES:
                    pending.remove(mid)
                    failed[mid] = f"transitioned to {status.status} before becoming Running"

            if pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(POLL_INTERVAL_S, remaining))

        if failed or pending:
            parts: list[str] = []
            if failed:
                details = "; ".join(f"node {mid}: {reason}" for mid, reason in failed.items())
                parts.append(f"{len(failed)} node(s) failed ({details})")
            if pending:
                ids = ", ".join(str(mid) for mid in pending)
                parts.append(f"timed out after {int(timeout)}s waiting for {len(pending)} node(s) ({ids})")
            if running:
                parts.append(f"{len(running)} node(s) reached Running")
            raise APIError(
                0,
                f"IB cluster {cluster_id}: {'; '.join(parts)}. "
                f"Nodes were already reserved and may be billing — check status with: jl ib-cluster get {cluster_id}",
            )

        detail = self._fetch_detail(cluster_id, cluster.region)
        nodes_by_id = {node.machine_id: node for node in detail.nodes}
        not_running = [
            f"node {mid} ({nodes_by_id[mid].status if mid in nodes_by_id else 'missing'})"
            for mid in requested_ids
            if mid not in nodes_by_id or nodes_by_id[mid].status != "Running"
        ]
        if not_running:
            raise APIError(
                0,
                f"Not all launched nodes are Running in IB cluster {cluster_id}: {', '.join(not_running)}. "
                f"Check status with: jl ib-cluster get {cluster_id}",
            )
        return detail

    def remove_node(self, cluster_id: str, machine_id: int) -> bool:
        """Start draining/destroying one node out of an IB cluster."""
        cluster = self._find_cluster(cluster_id)
        try:
            resp = self._t.request(
                "DELETE",
                f"cluster/{cluster_id}/nodes/{machine_id}",
                base_url=region_base_url(cluster.region),
            )
        except APIError as exc:
            # On transient 5xx / timeout errors, confirm whether removal is already underway.
            if exc.status_code in RETRY_STATUS_CODES | {0} and _wait_until_instance_destroying_or_missing(
                self._t, machine_id
            ):
                return True
            raise

        if _declared_failure(resp):
            if _wait_until_instance_destroying_or_missing(self._t, machine_id):
                return True
            raise APIError(0, f"Failed to remove node {machine_id}: {_backend_msg(resp)}")
        return True

    def delete(self, cluster_id: str) -> bool:
        """Delete an empty IB cluster. Remove all nodes first."""
        cluster = self._find_cluster(cluster_id)
        resp = self._t.request("DELETE", f"cluster/{cluster_id}", base_url=region_base_url(cluster.region))
        if _declared_failure(resp):
            raise APIError(0, f"Failed to delete IB cluster: {_backend_msg(resp)}")
        return True

    # ── Internals ────────────────────────────────────────────────────────────

    def _fetch_detail(self, cluster_id: str, internal_region: str) -> IBClusterDetail:
        resp = self._t.request("GET", f"cluster/{cluster_id}", base_url=region_base_url(internal_region))
        if not isinstance(resp, dict) or "cluster_id" not in resp:
            raise APIError(0, f"Failed to fetch IB cluster: {_backend_msg(resp)}")
        return IBClusterDetail(**resp)

    def _fetch_region_fabrics(self, internal_region: str, *, gpu_type: str | None = None) -> list[FabricCapacity]:
        params: dict[str, str] = {"region": internal_region}
        if gpu_type and gpu_type.strip():
            params["gpu_type"] = gpu_type.strip()
        resp = self._t.request(
            "GET",
            "cluster/fabrics",
            params=params,
            base_url=region_base_url(internal_region),
        )
        if not isinstance(resp, list):
            raise APIError(0, "Failed to fetch IB fabrics: unexpected response")
        return [FabricCapacity(**{**item, "region": internal_region}) for item in resp]

    def _find_cluster(self, cluster_id: str) -> IBCluster:
        for cluster in self.list():
            if cluster.cluster_id == cluster_id:
                return cluster
        raise NotFoundError(f"IB cluster {cluster_id} not found. Check the ID with: jl ib-cluster list")


def _build_node_payload(
    *,
    count: int,
    storage: int,
    gpu_type: str,
    name: str | None = None,
    vpc_id: str | None = None,
    fs_id: int | None = None,
    security_group_ids: list[str] | None = None,
    ssh_ids: list[int] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "count": count,
        "hdd": storage,
        "gpu_type": gpu_type,
    }
    if name and name.strip():
        payload["name"] = name.strip()
    if vpc_id is not None:
        payload["vpc_id"] = vpc_id
    if security_group_ids is not None:
        payload["security_group_ids"] = security_group_ids
    if ssh_ids is not None:
        payload["ssh_key_ids"] = ssh_ids
    if fs_id is not None:
        payload["fs_id"] = fs_id
    return payload
