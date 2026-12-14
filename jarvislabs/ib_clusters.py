"""InfiniBand cluster resource — multi-node GPU clusters pinned to one IB fabric.

list() reads across all regions from the default backend; every region-scoped
call (fabrics, create, get, quote, add/remove nodes, delete) routes to the
cluster's own region backend.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from jarvislabs.constants import (
    CLUSTER_DEFAULT_GPU_TYPE,
    CLUSTER_MAX_NODES_PER_ADD,
    CLUSTER_MIN_NODE_STORAGE_GB,
    DEFAULT_POLL_TIMEOUT_S,
    IB_CLUSTER_REGIONS,
    POLL_INTERVAL_S,
    RETRY_STATUS_CODES,
)
from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.models import (
    FabricCapacity,
    IBCluster,
    IBClusterAddNodesResult,
    IBClusterDetail,
    IBClusterLaunchedNode,
    IBClusterNodesQuote,
    StatusResponse,
)
from jarvislabs.regions import normalize_region, region_base_url
from jarvislabs.responses import _backend_msg, _declared_failure

if TYPE_CHECKING:
    from jarvislabs.transport import Transport


def _validate_cluster_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise ValidationError("Cluster name cannot be empty.")
    if len(cleaned) > 40:
        raise ValidationError("Cluster name must be 40 characters or fewer.")
    return cleaned


def _validate_node_request(count: int, storage: int, name: str | None = None) -> None:
    if not 1 <= count <= CLUSTER_MAX_NODES_PER_ADD:
        raise ValidationError(f"Node count must be between 1 and {CLUSTER_MAX_NODES_PER_ADD}.")
    if storage < CLUSTER_MIN_NODE_STORAGE_GB:
        raise ValidationError(
            f"Cluster nodes require at least {CLUSTER_MIN_NODE_STORAGE_GB}GB storage (got {storage}GB)."
        )
    if count > 1 and name and name.strip():
        raise ValidationError("A custom node name can only be used when adding 1 node.")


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

        When ``region`` is omitted, queries all IB-enabled regions. When
        ``gpu_type`` is given, filters to fabrics hosting that GPU type.
        """
        if region is not None:
            internal_region = normalize_region(region)
            if internal_region is None:
                raise ValidationError("Region cannot be blank (e.g. 'IN1' or 'IN2').")
            return self._fetch_region_fabrics(internal_region, gpu_type=gpu_type)

        results: list[FabricCapacity] = []
        last_error: APIError | None = None
        succeeded = 0
        for reg in IB_CLUSTER_REGIONS:
            try:
                results.extend(self._fetch_region_fabrics(reg, gpu_type=gpu_type))
                succeeded += 1
            except APIError as exc:
                if exc.status_code == 400:
                    # Region has no IB fabric configured — skip during multi-region scan.
                    succeeded += 1
                    continue
                last_error = exc
        if succeeded == 0 and last_error is not None:
            raise last_error
        return results

    def get(self, cluster_id: str, *, region: str | None = None) -> IBClusterDetail:
        """Fetch cluster metadata, member nodes, and the IB fabric card."""
        resolved_region = self._resolve_region(cluster_id, region)
        resp = self._t.request("GET", f"cluster/{cluster_id}", base_url=region_base_url(resolved_region))
        if not isinstance(resp, dict) or "cluster_id" not in resp:
            raise APIError(0, f"Failed to fetch IB cluster: {_backend_msg(resp)}")
        return IBClusterDetail(**resp)

    def create(self, name: str, region: str, fabric: str, *, fs_id: int | None = None) -> IBCluster:
        """Create an empty InfiniBand cluster pinned to one fabric."""
        cleaned_name = _validate_cluster_name(name)
        internal_region = normalize_region(region)
        if internal_region is None:
            raise ValidationError("IB cluster creation requires a region (e.g. 'IN1' or 'IN2').")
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
        """Determine the GPU type to send when quoting or adding nodes.

        Uses ``gpu_type`` verbatim if supplied; otherwise infers from existing
        nodes or the cluster's homogeneous fabric, falling back to H200.
        """
        if gpu_type and gpu_type.strip():
            return gpu_type.strip()
        if isinstance(cluster, IBClusterDetail):
            for node in cluster.nodes:
                if node.gpu_type:
                    return node.gpu_type
        if cluster.fabric:
            try:
                for row in self._fetch_region_fabrics(cluster.region):
                    if row.fabric == cluster.fabric and row.available_nodes:
                        return next(iter(row.available_nodes))
            except APIError:
                pass
        return CLUSTER_DEFAULT_GPU_TYPE

    def quote_nodes(
        self,
        cluster_id: str,
        *,
        count: int = 1,
        storage: int = CLUSTER_MIN_NODE_STORAGE_GB,
        gpu_type: str | None = None,
        vpc_id: str | None = None,
        fs_id: int | None = None,
        region: str | None = None,
    ) -> IBClusterNodesQuote:
        """Quote the price of adding ``count`` nodes without reserving capacity."""
        _validate_node_request(count, storage)
        resolved_region, resolved_gpu = self._resolve_node_target(cluster_id, region=region, gpu_type=gpu_type)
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
            base_url=region_base_url(resolved_region),
        )
        if not isinstance(resp, dict) or "total" not in resp:
            raise APIError(0, f"Failed to quote IB cluster nodes: {_backend_msg(resp)}")
        return IBClusterNodesQuote(**resp)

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
        region: str | None = None,
    ) -> IBClusterAddNodesResult:
        """Reserve and start launching ``count`` whole-node VMs in the cluster.

        All nodes are claimed atomically on the backend (409 if they don't all
        fit), then built in parallel. Call ``wait_for_nodes`` to wait until
        every node reaches Running.
        """
        _validate_node_request(count, storage, name=name)
        resolved_region, resolved_gpu = self._resolve_node_target(cluster_id, region=region, gpu_type=gpu_type)
        payload = _build_node_payload(
            count=count,
            storage=storage,
            gpu_type=resolved_gpu,
            name=name,
            vpc_id=vpc_id,
            fs_id=fs_id,
        )
        resp = self._t.request(
            "POST",
            f"cluster/{cluster_id}/nodes",
            json=payload,
            base_url=region_base_url(resolved_region),
        )
        if not isinstance(resp, dict) or "machine_id" not in resp:
            raise APIError(0, f"Failed to add nodes to IB cluster: {_backend_msg(resp)}")
        result = IBClusterAddNodesResult(**{**resp, "region": resolved_region})
        if not result.nodes:
            result.nodes = [IBClusterLaunchedNode(machine_id=result.machine_id, name=result.name)]
        return result

    def wait_for_nodes(
        self,
        cluster_id: str,
        machine_ids: list[int],
        *,
        region: str | None = None,
        timeout: float = DEFAULT_POLL_TIMEOUT_S,
    ) -> IBClusterDetail:
        """Poll until every launched node reaches Running or fails, then return cluster detail."""
        resolved_region = self._resolve_region(cluster_id, region)
        if not machine_ids:
            return self.get(cluster_id, region=resolved_region)

        base_url = region_base_url(resolved_region)
        pending = list(dict.fromkeys(machine_ids))
        running: list[int] = []
        failed: dict[int, str] = {}
        deadline = time.monotonic() + timeout
        transient_errors = 0
        max_transient_errors = 5

        while pending and time.monotonic() < deadline:
            for mid in list(pending):
                try:
                    resp = self._t.request("GET", "misc/status", params={"machine_id": mid}, base_url=base_url)
                    status = StatusResponse(**resp)
                    transient_errors = 0
                except NotFoundError:
                    # 404 = no status/error row yet -> still initializing
                    transient_errors = 0
                    continue
                except APIError as exc:
                    if exc.status_code not in RETRY_STATUS_CODES | {0}:
                        raise
                    transient_errors += 1
                    if transient_errors >= max_transient_errors:
                        raise
                    break

                if status.status == "Running":
                    pending.remove(mid)
                    running.append(mid)
                elif status.status == "Failed":
                    pending.remove(mid)
                    code_hint = f" (code={status.code})" if status.code else ""
                    failed[mid] = f"{status.error or 'unknown error'}{code_hint}"
                elif status.status == "Paused":
                    pending.remove(mid)
                    failed[mid] = "transitioned to Paused before becoming Running"

            if pending:
                time.sleep(POLL_INTERVAL_S)

        if failed:
            details = "; ".join(f"node {mid}: {reason}" for mid, reason in failed.items())
            partial = f" ({len(running)} node(s) are Running)" if running else ""
            raise APIError(
                0,
                f"{len(failed)} node(s) failed in IB cluster {cluster_id}{partial}: {details}. "
                f"Check status with: jl ib-cluster get {cluster_id}",
            )
        if pending:
            ids = ", ".join(str(mid) for mid in pending)
            raise APIError(
                0,
                f"Timed out after {int(timeout)}s waiting for {len(pending)} node(s) ({ids}) in IB cluster "
                f"{cluster_id}. They may still come up shortly. Check: jl ib-cluster get {cluster_id}",
            )
        return self.get(cluster_id, region=resolved_region)

    def remove_node(self, cluster_id: str, machine_id: int, *, region: str | None = None) -> bool:
        """Drain one node out of an IB cluster (permanently destroys the VM)."""
        resolved_region = self._resolve_region(cluster_id, region)
        resp = self._t.request(
            "DELETE",
            f"cluster/{cluster_id}/nodes/{machine_id}",
            base_url=region_base_url(resolved_region),
        )
        if _declared_failure(resp):
            raise APIError(0, f"Failed to remove node {machine_id}: {_backend_msg(resp)}")
        return True

    def delete(self, cluster_id: str, *, region: str | None = None) -> bool:
        """Delete an empty IB cluster. Remove all nodes first."""
        resolved_region = self._resolve_region(cluster_id, region)
        resp = self._t.request("DELETE", f"cluster/{cluster_id}", base_url=region_base_url(resolved_region))
        if _declared_failure(resp):
            raise APIError(0, f"Failed to delete IB cluster: {_backend_msg(resp)}")
        return True

    # ── Internals ────────────────────────────────────────────────────────────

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

    def _resolve_region(self, cluster_id: str, region: str | None) -> str:
        if region is not None:
            normalized = normalize_region(region)
            if normalized is None:
                raise ValidationError("Region cannot be blank (e.g. 'IN1' or 'IN2').")
            return normalized
        return self._find_cluster(cluster_id).region

    def _resolve_node_target(self, cluster_id: str, *, region: str | None, gpu_type: str | None) -> tuple[str, str]:
        """Resolve (internal_region, gpu_type) for a node quote or launch."""
        if region is not None:
            resolved_region = normalize_region(region)
            if resolved_region is None:
                raise ValidationError("Region cannot be blank (e.g. 'IN1' or 'IN2').")
            if gpu_type and gpu_type.strip():
                return resolved_region, gpu_type.strip()
            detail = self.get(cluster_id, region=resolved_region)
            return resolved_region, self.resolve_node_gpu_type(detail, gpu_type)

        cluster = self._find_cluster(cluster_id)
        return cluster.region, self.resolve_node_gpu_type(cluster, gpu_type)


def _build_node_payload(
    *,
    count: int,
    storage: int,
    gpu_type: str,
    name: str | None = None,
    vpc_id: str | None = None,
    fs_id: int | None = None,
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
    if fs_id is not None:
        payload["fs_id"] = fs_id
    return payload
