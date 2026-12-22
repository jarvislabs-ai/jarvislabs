"""SDK tests for the InfiniBand clusters resource (`client.ib_clusters`)."""

from __future__ import annotations

from unittest.mock import call, patch

import pytest

from jarvislabs.client import Client
from jarvislabs.constants import CHENNAI_02_REGION, CHENNAI_REGION, INDIA_NOIDA_REGION, REGION_URLS
from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.ib_clusters import IBClusters
from jarvislabs.models import IBCluster, IBClusterDetail, IBClusterNode

_CLUSTER_NOIDA = {
    "cluster_id": "cluster-aaaa1111",
    "name": "train1",
    "region": INDIA_NOIDA_REGION,
    "fabric": "fabric-1",
    "fs_id": 7,
    "vpc_id": "vpc-1111",
    "status": "active",
    "status_updated_at": "2026-08-11T10:30:00",
    "created_at": "2026-08-11T10:30:00",
}

_CLUSTER_H100 = {
    "cluster_id": "cluster-bbbb2222",
    "name": "h100-run",
    "region": INDIA_NOIDA_REGION,
    "fabric": "fabric-2",
    "fs_id": None,
    "vpc_id": None,
    "status": "active",
    "status_updated_at": "2026-08-12T10:30:00",
    "created_at": "2026-08-12T10:30:00",
}

_CLUSTER_DETAIL = {
    **_CLUSTER_NOIDA,
    "nodes": [
        {
            "machine_id": 25048,
            "name": "train1-node-1",
            "status": "Running",
            "gpu_type": "H200",
            "num_gpus": 8,
            "private_ip": "10.101.0.11",
            "public_ip": "203.0.113.10",
            "ssh": "ssh ubuntu@203.0.113.10",
        },
        {
            "machine_id": 25049,
            "name": "train1-node-2",
            "status": "Running",
            "gpu_type": "H200",
            "num_gpus": 8,
            "private_ip": "10.101.0.12",
            "public_ip": "203.0.113.11",
            "ssh": "ssh ubuntu@203.0.113.11",
        },
    ],
    "node_count": 2,
    "ib_fabric": {
        "cluster_id": "cluster-aaaa1111",
        "region": INDIA_NOIDA_REGION,
        "ib_enabled": True,
        "fabric": {
            "name": "fabric-1",
            "rails_up": 16,
            "rails_total": 16,
            "state": "active",
            "rate_gbps": 400,
        },
        "nodes": [
            {
                "machine_id": 25048,
                "name": "train1-node-1",
                "status": "Running",
                "bootstrap_ip": "10.101.0.11",
                "rails_up": 8,
            },
            {
                "machine_id": 25049,
                "name": "train1-node-2",
                "status": "Running",
                "bootstrap_ip": "10.101.0.12",
                "rails_up": 8,
            },
        ],
        "nccl_env": {
            "NCCL_SOCKET_IFNAME": "eth0",
            "NCCL_NET_GDR_LEVEL": "SYS",
        },
        "hostfile": [
            {"ip": "10.101.0.11", "slots": 8},
            {"ip": "10.101.0.12", "slots": 8},
        ],
    },
}


# ── Client wiring & model normalization ──────────────────────────────────────


def test_client_exposes_ib_clusters():
    client = Client(api_key="test-token")
    try:
        assert isinstance(client.ib_clusters, IBClusters)
    finally:
        client.close()


def test_paused_cluster_node_clears_stale_public_ip_and_ssh_but_keeps_private_ip():
    paused = IBClusterNode(
        machine_id=25048,
        name="train1-node-1",
        status="Paused",
        gpu_type="H200",
        num_gpus=8,
        private_ip="10.101.0.11",
        public_ip="203.0.113.10",
        ssh="ssh ubuntu@203.0.113.10",
    )

    assert paused.private_ip == "10.101.0.11"
    assert paused.public_ip is None
    assert paused.ssh is None


def test_running_cluster_node_preserves_connection_details():
    running = IBClusterNode(
        machine_id=25048,
        name="train1-node-1",
        status="Running",
        private_ip="10.101.0.11",
        public_ip="203.0.113.10",
        ssh="ssh ubuntu@203.0.113.10",
    )

    assert running.public_ip == "203.0.113.10"
    assert running.ssh == "ssh ubuntu@203.0.113.10"


# ── list / fabrics / get ─────────────────────────────────────────────────────


class TestIBClusterListAndGet:
    def test_list_uses_default_backend_and_serializes_region_code(self, mock_transport):
        mock_transport.request.return_value = [_CLUSTER_NOIDA, _CLUSTER_H100]

        clusters = IBClusters(mock_transport).list()

        mock_transport.request.assert_called_once_with("GET", "cluster/list")
        assert [c.cluster_id for c in clusters] == ["cluster-aaaa1111", "cluster-bbbb2222"]
        assert clusters[0].region == INDIA_NOIDA_REGION
        assert clusters[0].model_dump()["region"] == "IN2"

    def test_list_rejects_unexpected_response(self, mock_transport):
        mock_transport.request.return_value = {"message": "nope"}

        with pytest.raises(APIError, match="unexpected response"):
            IBClusters(mock_transport).list()

    @pytest.mark.parametrize(
        ("code", "region", "gpu"),
        [("IN2", INDIA_NOIDA_REGION, "H100"), ("IN3", CHENNAI_02_REGION, "B200")],
    )
    def test_fabrics_single_region_with_gpu_filter(self, mock_transport, code, region, gpu):
        mock_transport.request.return_value = [{"fabric": "fabric-2", "available_nodes": {gpu: 4}}]

        fabrics = IBClusters(mock_transport).fabrics(code, gpu_type=gpu)

        mock_transport.request.assert_called_once_with(
            "GET",
            "cluster/fabrics",
            params={"region": region, "gpu_type": gpu},
            base_url=REGION_URLS[region],
        )
        assert len(fabrics) == 1
        assert fabrics[0].fabric == "fabric-2"
        assert fabrics[0].available_nodes == {gpu: 4}
        assert fabrics[0].region == region
        assert fabrics[0].model_dump()["region"] == code

    def test_fabrics_scans_all_ib_regions_when_omitted(self, mock_transport):
        mock_transport.request.side_effect = [
            [{"fabric": "fabric-1", "available_nodes": {"H200": 2}}],
            APIError(400, "Region has no InfiniBand fabric"),
            [{"fabric": "fabric-3", "available_nodes": {"B200": 2}}],
        ]

        fabrics = IBClusters(mock_transport).fabrics()

        assert mock_transport.request.call_args_list == [
            call(
                "GET",
                "cluster/fabrics",
                params={"region": INDIA_NOIDA_REGION},
                base_url=REGION_URLS[INDIA_NOIDA_REGION],
            ),
            call(
                "GET",
                "cluster/fabrics",
                params={"region": CHENNAI_REGION},
                base_url=REGION_URLS[CHENNAI_REGION],
            ),
            call(
                "GET",
                "cluster/fabrics",
                params={"region": CHENNAI_02_REGION},
                base_url=REGION_URLS[CHENNAI_02_REGION],
            ),
        ]
        assert [f.region for f in fabrics] == [INDIA_NOIDA_REGION, CHENNAI_02_REGION]
        assert fabrics[1].available_nodes == {"B200": 2}

    def test_fabrics_surfaces_non_400_outage_during_multi_region_scan(self, mock_transport):
        mock_transport.request.side_effect = [
            APIError(503, "service unavailable"),
            APIError(400, "Region has no InfiniBand fabric"),
        ]

        with pytest.raises(APIError, match="service unavailable"):
            IBClusters(mock_transport).fabrics()

    def test_fabrics_rejects_blank_or_unknown_region(self, mock_transport):
        with pytest.raises(ValidationError, match="Region is required"):
            IBClusters(mock_transport).fabrics("   ")
        with pytest.raises(ValidationError, match="Unknown region"):
            IBClusters(mock_transport).fabrics("mars-01")
        mock_transport.request.assert_not_called()

    def test_get_resolves_region_via_list_and_parses_detail(self, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], _CLUSTER_DETAIL]

        detail = IBClusters(mock_transport).get("cluster-aaaa1111")

        assert mock_transport.request.call_args_list == [
            call("GET", "cluster/list"),
            call("GET", "cluster/cluster-aaaa1111", base_url=REGION_URLS[INDIA_NOIDA_REGION]),
        ]
        assert detail.node_count == 2
        assert detail.ib_fabric is not None
        assert detail.ib_fabric.fabric is not None
        assert detail.ib_fabric.fabric.rails_up == 16
        assert detail.hostfile_text == "10.101.0.11 slots=8\n10.101.0.12 slots=8"

    def test_get_unknown_cluster_raises_not_found(self, mock_transport):
        mock_transport.request.return_value = [_CLUSTER_NOIDA]

        with pytest.raises(NotFoundError, match="cluster-missing"):
            IBClusters(mock_transport).get("cluster-missing")


# ── create ───────────────────────────────────────────────────────────────────


class TestIBClusterCreate:
    @pytest.mark.parametrize(("code", "region"), [("IN2", INDIA_NOIDA_REGION), ("IN3", CHENNAI_02_REGION)])
    def test_create_routes_to_region_with_optional_fs_id(self, mock_transport, code, region):
        mock_transport.request.return_value = {**_CLUSTER_NOIDA, "region": region}

        cluster = IBClusters(mock_transport).create(name="train1", region=code, fabric="fabric-1", fs_id=7)

        mock_transport.request.assert_called_once_with(
            "POST",
            "cluster/create",
            json={"name": "train1", "region": region, "fabric": "fabric-1", "fs_id": 7},
            base_url=REGION_URLS[region],
        )
        assert cluster.cluster_id == "cluster-aaaa1111"
        assert cluster.model_dump()["region"] == code

    def test_create_omits_fs_id_when_unset(self, mock_transport):
        mock_transport.request.return_value = _CLUSTER_H100

        IBClusters(mock_transport).create(name="h100-run", region="IN2", fabric="fabric-2")

        assert mock_transport.request.call_args.kwargs["json"] == {
            "name": "h100-run",
            "region": INDIA_NOIDA_REGION,
            "fabric": "fabric-2",
        }

    def test_create_validates_inputs_before_request(self, mock_transport):
        mgr = IBClusters(mock_transport)
        with pytest.raises(ValidationError, match="cannot be empty"):
            mgr.create(name="  ", region="IN2", fabric="fabric-1")
        with pytest.raises(ValidationError, match="40 characters"):
            mgr.create(name="a" * 41, region="IN2", fabric="fabric-1")
        with pytest.raises(ValidationError, match="unsupported characters"):
            mgr.create(name="train.1", region="IN2", fabric="fabric-1")
        with pytest.raises(ValidationError, match="Region is required"):
            mgr.create(name="train1", region="  ", fabric="fabric-1")
        with pytest.raises(ValidationError, match="Unknown region"):
            mgr.create(name="train1", region="mars-01", fabric="fabric-1")
        with pytest.raises(ValidationError, match="requires a fabric"):
            mgr.create(name="train1", region="IN2", fabric="  ")
        mock_transport.request.assert_not_called()


# ── resolve_node_gpu_type / quote_nodes / add_nodes ──────────────────────────


class TestIBClusterNodes:
    def test_resolve_gpu_type_normalizes_lowercase_against_fabric_key(self, mock_transport):
        cluster = IBCluster(**_CLUSTER_NOIDA)
        mock_transport.request.return_value = [{"fabric": "fabric-1", "available_nodes": {"H200": 2}}]

        assert IBClusters(mock_transport).resolve_node_gpu_type(cluster, "h200") == "H200"

    def test_resolve_gpu_type_uppercases_when_fabric_keys_empty(self, mock_transport):
        cluster = IBCluster(**_CLUSTER_H100)
        mock_transport.request.return_value = [{"fabric": "fabric-2", "available_nodes": {}}]

        assert IBClusters(mock_transport).resolve_node_gpu_type(cluster, "h100") == "H100"

    def test_resolve_gpu_type_infers_from_fabric_or_detail_nodes(self, mock_transport):
        detail = IBClusterDetail(**_CLUSTER_DETAIL)
        mock_transport.request.return_value = [{"fabric": "fabric-1", "available_nodes": {}}]

        assert IBClusters(mock_transport).resolve_node_gpu_type(detail) == "H200"

    def test_resolve_gpu_type_propagates_api_outages(self, mock_transport):
        cluster = IBCluster(**_CLUSTER_H100)
        mock_transport.request.side_effect = APIError(503, "service unavailable")

        with pytest.raises(APIError, match="service unavailable"):
            IBClusters(mock_transport).resolve_node_gpu_type(cluster)

    def test_resolve_gpu_type_falls_back_to_cluster_nodes_when_fabric_empty(self, mock_transport):
        cluster = IBCluster(**_CLUSTER_H100)
        mock_transport.request.side_effect = [
            [{"fabric": "fabric-2", "available_nodes": {}}],
            {
                **_CLUSTER_H100,
                "nodes": [
                    {
                        "machine_id": 100,
                        "name": "h100-run-node-1",
                        "status": "Running",
                        "gpu_type": "H100",
                        "num_gpus": 8,
                    }
                ],
                "node_count": 1,
            },
        ]

        assert IBClusters(mock_transport).resolve_node_gpu_type(cluster) == "H100"

    def test_resolve_gpu_type_raises_sdk_message_without_cli_flag_when_unknown(self, mock_transport):
        cluster = IBCluster(**_CLUSTER_H100)
        mock_transport.request.side_effect = [
            [{"fabric": "fabric-2", "available_nodes": {}}],
            {**_CLUSTER_H100, "nodes": [], "node_count": 0},
        ]

        with pytest.raises(ValidationError, match="Specify gpu_type explicitly") as exc_info:
            IBClusters(mock_transport).resolve_node_gpu_type(cluster)
        assert "--gpu" not in str(exc_info.value)

    def test_quote_nodes_infers_region_and_fabric_gpu_type_and_attaches_gpu_type(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_H100],
            [{"fabric": "fabric-2", "available_nodes": {"H100": 2}}],
            {"count": 2, "billing": "hourly", "currency": "USD", "per_node": 24.0, "total": 48.0},
        ]

        quote = IBClusters(mock_transport).quote_nodes("cluster-bbbb2222", count=2, storage=600)

        assert mock_transport.request.call_args == call(
            "POST",
            "cluster/cluster-bbbb2222/nodes/quote",
            json={"count": 2, "hdd": 600, "gpu_type": "H100"},
            base_url=REGION_URLS[INDIA_NOIDA_REGION],
        )
        assert quote.total == 48.0
        assert quote.per_node == 24.0
        assert quote.gpu_type == "H100"

    def test_add_nodes_normalizes_gpu_and_attaches_region(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            [{"fabric": "fabric-1", "available_nodes": {"H200": 4}}],
            {
                "cluster_id": "cluster-aaaa1111",
                "machine_id": 25048,
                "num_gpus": 8,
                "name": "train1-node-1",
                "count": 2,
                "nodes": [
                    {"machine_id": 25048, "name": "train1-node-1"},
                    {"machine_id": 25049, "name": "train1-node-2"},
                ],
            },
        ]

        result = IBClusters(mock_transport).add_nodes(
            "cluster-aaaa1111", count=2, storage=750, gpu_type="h200", vpc_id="vpc-1111"
        )

        assert mock_transport.request.call_args == call(
            "POST",
            "cluster/cluster-aaaa1111/nodes",
            json={"count": 2, "hdd": 750, "gpu_type": "H200", "vpc_id": "vpc-1111"},
            base_url=REGION_URLS[INDIA_NOIDA_REGION],
        )
        assert result.region == INDIA_NOIDA_REGION
        assert result.model_dump()["region"] == "IN2"
        assert [n.machine_id for n in result.nodes] == [25048, 25049]

    def test_add_nodes_rejects_response_mismatched_with_requested_count(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            [{"fabric": "fabric-1", "available_nodes": {"H200": 4}}],
            {
                "cluster_id": "cluster-aaaa1111",
                "machine_id": 25048,
                "num_gpus": 8,
                "name": "train1-node-1",
                "count": 1,
                "nodes": [{"machine_id": 25048, "name": "train1-node-1"}],
            },
        ]

        with pytest.raises(APIError, match=r"Incomplete launch response.*expected 2 node\(s\), got 1"):
            IBClusters(mock_transport).add_nodes("cluster-aaaa1111", count=2, gpu_type="H200")

    def test_add_nodes_validates_count_storage_and_name(self, mock_transport):
        mgr = IBClusters(mock_transport)
        with pytest.raises(ValidationError, match="between 1 and 16"):
            mgr.add_nodes("cluster-aaaa1111", count=0, gpu_type="H200")
        with pytest.raises(ValidationError, match="between 1 and 16"):
            mgr.add_nodes("cluster-aaaa1111", count=17, gpu_type="H200")
        with pytest.raises(ValidationError, match="at least 500GB"):
            mgr.add_nodes("cluster-aaaa1111", count=1, storage=499, gpu_type="H200")
        with pytest.raises(ValidationError, match="when adding 1 node"):
            mgr.add_nodes("cluster-aaaa1111", count=2, name="custom", gpu_type="H200")
        with pytest.raises(ValidationError, match="unsupported characters"):
            mgr.add_nodes("cluster-aaaa1111", count=1, name="node.1", gpu_type="H200")
        with pytest.raises(ValidationError, match="50 characters"):
            mgr.add_nodes("cluster-aaaa1111", count=1, name="n" * 51, gpu_type="H200")
        mock_transport.request.assert_not_called()


# ── wait_for_nodes ───────────────────────────────────────────────────────────


class TestWaitForNodes:
    def test_polls_until_all_nodes_running_then_verifies_detail(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            NotFoundError("not yet"),  # 25048 initializing
            {"status": "Initialised", "error": None, "code": None},  # 25049
            {"status": "Running", "error": None, "code": None},  # 25048 done
            {"status": "Running", "error": None, "code": None},  # 25049 done
            _CLUSTER_DETAIL,
        ]

        with patch("jarvislabs.ib_clusters.time.sleep"):
            detail = IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048, 25049])

        assert detail.cluster_id == "cluster-aaaa1111"
        assert detail.node_count == 2
        assert mock_transport.request.call_count == 6

    def test_detects_node_no_longer_running_in_final_detail(self, mock_transport):
        drifted_detail = {
            **_CLUSTER_DETAIL,
            "nodes": [
                {**_CLUSTER_DETAIL["nodes"][0], "status": "Paused"},
                _CLUSTER_DETAIL["nodes"][1],
            ],
        }
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            {"status": "Running", "error": None, "code": None},
            {"status": "Running", "error": None, "code": None},
            drifted_detail,
        ]

        with pytest.raises(APIError, match=r"Not all launched nodes are Running.*node 25048 \(Paused\)"):
            IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048, 25049])

    def test_transient_error_on_one_node_does_not_starve_sibling(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            APIError(502, "bad gateway"),  # 25048 transient
            {"status": "Running", "error": None, "code": None},  # 25049 still polled in same round
            {"status": "Running", "error": None, "code": None},  # 25048 succeeds next round
            _CLUSTER_DETAIL,
        ]

        with patch("jarvislabs.ib_clusters.time.sleep"):
            detail = IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048, 25049])

        assert detail.cluster_id == "cluster-aaaa1111"
        assert mock_transport.request.call_count == 5

    def test_stops_mid_round_when_deadline_expires(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            {"status": "Initialised", "error": None, "code": None},  # 25048
        ]

        with (
            patch("jarvislabs.ib_clusters.time.monotonic", side_effect=[0, 1, 2, 601, 601]),
            pytest.raises(APIError, match=r"timed out.*25048, 25049.*already reserved"),
        ):
            IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048, 25049])

        # Second node was not polled once deadline passed
        assert mock_transport.request.call_count == 2

    def test_reports_failed_running_and_pending_together_on_timeout(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            {"status": "Running", "error": None, "code": None},  # 25048 running
            {"status": "Failed", "error": "node provisioning failed", "code": 500},  # 25049 failed
            {"status": "Initialised", "error": None, "code": None},  # 25050 still pending
        ]

        with (
            patch("jarvislabs.ib_clusters.time.monotonic", side_effect=[0, 1, 2, 3, 4, 601]),
            pytest.raises(
                APIError,
                match=r"1 node\(s\) failed.*node 25049: node provisioning failed.*timed out.*25050.*1 node\(s\) reached Running",
            ),
        ):
            IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048, 25049, 25050])

    def test_persistent_404_fails_after_bounded_retries(self, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], *[NotFoundError("Invalid machine ID")] * 5]

        with (
            patch("jarvislabs.ib_clusters.time.sleep"),
            pytest.raises(APIError, match="machine not found while waiting for startup"),
        ):
            IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048])

        assert mock_transport.request.call_count == 6

    @pytest.mark.parametrize("terminal_status", ["Paused", "Stopped", "Destroying"])
    def test_terminal_non_running_status_fails_fast(self, mock_transport, terminal_status):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            {"status": terminal_status, "error": None, "code": None},
        ]

        with pytest.raises(APIError, match=f"transitioned to {terminal_status} before becoming Running"):
            IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048])

        assert mock_transport.request.call_count == 2

    def test_permanent_error_raises_immediately(self, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], APIError(400, "bad request")]

        with pytest.raises(APIError, match="bad request"):
            IBClusters(mock_transport).wait_for_nodes("cluster-aaaa1111", [25048])
        assert mock_transport.request.call_count == 2


# ── remove_node / delete ─────────────────────────────────────────────────────


class TestIBClusterRemoveAndDelete:
    def test_remove_node_routes_to_region(self, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], {"success": True}]

        assert IBClusters(mock_transport).remove_node("cluster-aaaa1111", 25048) is True
        assert mock_transport.request.call_args_list == [
            call("GET", "cluster/list"),
            call("DELETE", "cluster/cluster-aaaa1111/nodes/25048", base_url=REGION_URLS[INDIA_NOIDA_REGION]),
        ]

    @patch("jarvislabs.ib_clusters._wait_until_instance_destroying_or_missing", return_value=True)
    def test_remove_node_recovers_on_gateway_timeout_when_destroying(self, mock_wait, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], APIError(504, "Unknown error")]

        assert IBClusters(mock_transport).remove_node("cluster-aaaa1111", 25048) is True
        mock_wait.assert_called_once_with(mock_transport, 25048)

    @patch("jarvislabs.ib_clusters._wait_until_instance_destroying_or_missing", return_value=False)
    def test_remove_node_reraises_gateway_timeout_if_not_destroying(self, mock_wait, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], APIError(504, "Gateway Timeout")]

        with pytest.raises(APIError, match="Gateway Timeout"):
            IBClusters(mock_transport).remove_node("cluster-aaaa1111", 25048)
        mock_wait.assert_called_once_with(mock_transport, 25048)

    @patch("jarvislabs.ib_clusters._wait_until_instance_destroying_or_missing")
    def test_remove_node_does_not_mask_409_conflict(self, mock_wait, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            APIError(409, "Node 25048 is initialised — wait for it to reach Running"),
        ]

        with pytest.raises(APIError, match="wait for it to reach Running"):
            IBClusters(mock_transport).remove_node("cluster-aaaa1111", 25048)
        mock_wait.assert_not_called()

    @patch("jarvislabs.ib_clusters._wait_until_instance_destroying_or_missing", return_value=False)
    def test_remove_node_raises_on_declared_failure(self, _mock_wait, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], {"success": False, "message": "node is busy"}]

        with pytest.raises(APIError, match="node is busy"):
            IBClusters(mock_transport).remove_node("cluster-aaaa1111", 25048)

    def test_delete_routes_to_region(self, mock_transport):
        mock_transport.request.side_effect = [[_CLUSTER_NOIDA], {"success": True}]

        assert IBClusters(mock_transport).delete("cluster-aaaa1111") is True
        assert mock_transport.request.call_args_list == [
            call("GET", "cluster/list"),
            call("DELETE", "cluster/cluster-aaaa1111", base_url=REGION_URLS[INDIA_NOIDA_REGION]),
        ]

    def test_delete_raises_on_declared_failure(self, mock_transport):
        mock_transport.request.side_effect = [
            [_CLUSTER_NOIDA],
            {"success": False, "message": "Remove all nodes first."},
        ]

        with pytest.raises(APIError, match="Remove all nodes first"):
            IBClusters(mock_transport).delete("cluster-aaaa1111")
