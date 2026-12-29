"""Unit tests for client.py — covers branches unreachable in E2E tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from jarvislabs import regions
from jarvislabs.client import (
    Account,
    Filesystems,
    Instances,
    Scripts,
    SSHKeys,
)
from jarvislabs.constants import (
    CHENNAI_02_REGION,
    CHENNAI_REGION,
    DEFAULT_REGION,
    INDIA_NOIDA_REGION,
    REGION_URLS,
)
from jarvislabs.exceptions import APIError, NotFoundError, ValidationError
from jarvislabs.instances import (
    _fetch_instances,
    _get_instance,
    _poll_until_running,
)
from jarvislabs.models import SSHKey, StatusResponse
from jarvislabs.responses import _normalize_success
from jarvislabs.server_meta import _resolve_region, _validate_create_region

# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_instances(mock_transport):
    return Instances(mock_transport, SSHKeys(mock_transport))


def _make_scripts(mock_transport):
    return Scripts(mock_transport)


def _make_filesystems(mock_transport):
    return Filesystems(mock_transport)


def _make_account(mock_transport):
    return Account(mock_transport)


def _mock_existing_instance():
    m = MagicMock(
        machine_id=10,
        gpu_type="RTX5000",
        num_gpus=1,
        storage_gb=40,
        is_reserved=True,
        fs_id=None,
        template="pytorch",
        region="india-noida-01",
        status="Paused",
    )
    # MagicMock.name is a special descriptor — must set via configure_mock
    m.configure_mock(name="old-name")
    return m


_INST_RESP = {
    "success": True,
    "instance": {
        "machine_id": 42,
        "status": "Running",
        "template": "pytorch",
        "private_ip": "10.11.2.10",
        "vpc_id": None,
    },
}

_DUMMY_KEY = SSHKey(ssh_key="ssh-ed25519 AAA", key_name="test", key_id="k1")


class TestAccount:
    def test_gpu_availability_keeps_active_regions(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "A100", "region": "india-01", "num_free_devices": 8, "workload_type": "container"},
                {
                    "gpu_type": "RTX-PRO6000",
                    "region": CHENNAI_REGION,
                    "num_free_devices": 4,
                    "workload_type": "container",
                },
                {"gpu_type": "L4", "region": "india-noida-01", "num_free_devices": 8, "workload_type": "container"},
                {"gpu_type": "B200", "region": CHENNAI_02_REGION, "num_free_devices": 2, "workload_type": "vm"},
            ]
        }

        availability = _make_account(mock_transport).gpu_availability()

        assert [(gpu.gpu_type, gpu.region) for gpu in availability] == [
            ("RTX-PRO6000", CHENNAI_REGION),
            ("L4", "india-noida-01"),
            ("B200", CHENNAI_02_REGION),
        ]
        assert [gpu.num_free_devices for gpu in availability] == [4, 8, 2]


# ── _normalize_success ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"success": True}, True),
        ({"success": False}, False),
        ({"success": "True"}, True),
        ({"success": "true"}, True),
        ({"success": "False"}, False),
        ({"success": "false"}, False),
        ({"sucess": True}, True),
        ({"sucess": "True"}, True),
        ({}, False),
        ({"success": 0}, False),
        ({"success": 1}, True),
        ({"other_key": True}, False),
    ],
    ids=[
        "bool-true",
        "bool-false",
        "str-True",
        "str-true",
        "str-False",
        "str-false",
        "typo-bool",
        "typo-str",
        "empty",
        "int-zero",
        "int-one",
        "wrong-key",
    ],
)
def test_normalize_success(data, expected):
    assert _normalize_success(data) is expected


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        (None, None),
        ("IN1", "india-chennai-01"),
        ("IN2", "india-noida-01"),
        ("IN3", "india-chennai-02"),
        ("in3", "india-chennai-02"),
        ("india-chennai-02", "india-chennai-02"),
        ("in1", "india-chennai-01"),
        ("in2", "india-noida-01"),
        ("india-chennai-01", "india-chennai-01"),
        ("india-noida-01", "india-noida-01"),
    ],
)
def test_normalize_region_input(region, expected):
    assert regions.normalize_region(region) == expected


@pytest.mark.parametrize("region", ["XX9", "moon-01", "india-01", "EU1", "europe-01"])
def test_normalize_region_input_rejects_unknown(region):
    with pytest.raises(ValidationError, match="Unknown region"):
        regions.normalize_region(region)


# ── _region_url ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("india-chennai-01", REGION_URLS["india-chennai-01"]),
        ("india-noida-01", REGION_URLS["india-noida-01"]),
        (CHENNAI_02_REGION, REGION_URLS[CHENNAI_02_REGION]),
        (None, REGION_URLS[DEFAULT_REGION]),
    ],
    ids=["chennai", "noida", "chennai-02", "none"],
)
def test_region_url(region, expected):
    assert regions.region_base_url(region) == expected


def test_region_url_rejects_unknown_region():
    with pytest.raises(ValidationError, match="Unknown region"):
        regions.region_base_url("unknown-region")


# ── _resolve_region ──────────────────────────────────────────────────────────


class TestResolveRegion:
    # ── Fallback tests (API down) ───────────────────────────────────────────

    def test_fallback_h100_goes_to_in2(self, mock_transport):
        """H100 exists in IN2 — fallback should be IN2."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == INDIA_NOIDA_REGION

    def test_fallback_h200_goes_to_in2(self, mock_transport):
        """No hardcoded GPU→region fallback anymore — server_meta down means IN2 for any GPU."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="H200", num_gpus=1) == INDIA_NOIDA_REGION

    def test_fallback_rtx_pro6000_goes_to_in2(self, mock_transport):
        """No hardcoded GPU→region fallback anymore — server_meta down means IN2 for any GPU."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="RTX-PRO6000", num_gpus=1) == INDIA_NOIDA_REGION

    def test_fallback_rtx5000_goes_to_in2(self, mock_transport):
        """RTX5000 is no longer in the fallback map — defaults to IN2 when server_meta is down."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="RTX5000", num_gpus=1) == INDIA_NOIDA_REGION

    def test_fallback_l4_goes_to_in2(self, mock_transport):
        """L4 is in IN2, not in fallback map — defaults to IN2."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="L4", num_gpus=1) == INDIA_NOIDA_REGION

    def test_fallback_unknown_gpu_goes_to_in2(self, mock_transport):
        """Unknown GPU not in map defaults to IN2."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="NEW_GPU", num_gpus=1) == INDIA_NOIDA_REGION

    # ── VM fallback tests (API down + VM clamp) ────────────────────────────

    def test_vm_fallback_l4_goes_to_in2(self, mock_transport):
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="L4", num_gpus=1, template="vm") == INDIA_NOIDA_REGION

    def test_vm_fallback_h200_goes_to_in2(self, mock_transport):
        """VM fallback also defaults to IN2 now that the GPU→region map is gone."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="H200", num_gpus=1, template="vm") == INDIA_NOIDA_REGION

    def test_vm_fallback_rtx5000_goes_to_in2(self, mock_transport):
        """RTX5000 is not in the fallback map — VM fallback defaults to IN2."""
        mock_transport.request.side_effect = Exception("network error")
        assert _resolve_region(mock_transport, gpu_type="RTX5000", num_gpus=1, template="vm") == INDIA_NOIDA_REGION

    # ── Empty candidates ────────────────────────────────────────────────────

    def test_empty_candidates_h100(self, mock_transport):
        mock_transport.request.return_value = {"server_meta": []}
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == INDIA_NOIDA_REGION

    def test_empty_candidates_h200(self, mock_transport):
        mock_transport.request.return_value = {"server_meta": []}
        assert _resolve_region(mock_transport, gpu_type="H200", num_gpus=1) == INDIA_NOIDA_REGION

    def test_empty_candidates_rtx_pro6000(self, mock_transport):
        mock_transport.request.return_value = {"server_meta": []}
        assert _resolve_region(mock_transport, gpu_type="RTX-PRO6000", num_gpus=1) == INDIA_NOIDA_REGION

    # ── Priority sorting tests (API works) ──────────────────────────────────

    def test_b200_vm_routes_to_in3(self, mock_transport):
        """B200 is only in IN3 (india-chennai-02), VM only."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "B200", "region": "india-chennai-02", "workload_type": "vm", "num_free_devices": 8},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="B200", num_gpus=8, template="vm") == "india-chennai-02"

    def test_b200_container_is_rejected(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "B200", "region": "india-chennai-02", "workload_type": "vm", "num_free_devices": 8},
            ]
        }
        with pytest.raises(ValidationError, match="not available for container"):
            _resolve_region(mock_transport, gpu_type="B200", num_gpus=1)

    def test_h100_prefers_in2_over_in3(self, mock_transport):
        """Backend returns IN3 first, but priority sort should pick IN2."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "num_free_devices": 4},
                {"gpu_type": "H100", "region": "india-noida-01", "num_free_devices": 4},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-noida-01"

    def test_h100_8gpu_prefers_in2(self, mock_transport):
        """8x H100 should still prefer IN2 when IN2 has capacity."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "num_free_devices": 8},
                {"gpu_type": "H100", "region": "india-noida-01", "num_free_devices": 8},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=8) == "india-noida-01"

    def test_h100_falls_to_in3_when_in2_full(self, mock_transport):
        """IN2 has no capacity → should fall through to IN3."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "num_free_devices": 8},
                {"gpu_type": "H100", "region": "india-noida-01", "num_free_devices": 0},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-chennai-02"

    def test_on_demand_routing_uses_effective_capacity(self, mock_transport):
        """On-demand can use GPUs currently occupied by preemptible spot instances."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "num_free_devices": 1},
                {
                    "gpu_type": "H100",
                    "region": "india-noida-01",
                    "num_free_devices": 0,
                    "effective_num_free_devices": 1,
                },
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-noida-01"

    def test_spot_routing_uses_normal_free_capacity(self, mock_transport):
        """Spot can only use GPUs that are actually free right now."""
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "L4",
                    "region": "india-noida-01",
                    "num_free_devices": 0,
                    "effective_num_free_devices": 8,
                    "spot_price": 0.29,
                },
                {"gpu_type": "L4", "region": "india-chennai-02", "num_free_devices": 1, "spot_price": 0.35},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="L4", num_gpus=1, is_spot=True) == "india-chennai-02"

    def test_spot_routing_uses_spot_capacity(self, mock_transport):
        """GPUs on spot-only hosts count for spot even when on-demand has none."""
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "L4",
                    "region": "india-noida-01",
                    "num_free_devices": 0,
                    "spot_num_free_devices": 2,
                    "spot_price": 0.29,
                },
                {
                    "gpu_type": "L4",
                    "region": "india-chennai-02",
                    "num_free_devices": 1,
                    "spot_num_free_devices": 0,
                    "spot_price": 0.35,
                },
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="L4", num_gpus=1, is_spot=True) == "india-noida-01"

    def test_spot_routing_raises_when_only_effective_capacity_exists(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "H100",
                    "region": "india-noida-01",
                    "num_free_devices": 0,
                    "effective_num_free_devices": 7,
                    "spot_price": 1.19,
                },
            ]
        }

        with pytest.raises(ValidationError, match="No free spot H100 GPUs"):
            _resolve_region(mock_transport, gpu_type="H100", num_gpus=1, is_spot=True)

    def test_single_region_candidate(self, mock_transport):
        """H200 only in IN3 — returns IN3."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H200", "region": "india-chennai-02", "num_free_devices": 3},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H200", num_gpus=1) == "india-chennai-02"

    def test_all_full_returns_highest_priority(self, mock_transport):
        """No capacity anywhere → returns highest-priority region."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "num_free_devices": 0},
                {"gpu_type": "H100", "region": "india-noida-01", "num_free_devices": 0},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-noida-01"

    def test_in2_preferred_over_in1(self, mock_transport):
        """A100 in both IN2 and IN1 — should pick IN2."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "A100", "region": "india-chennai-01", "num_free_devices": 4},
                {"gpu_type": "A100", "region": "india-noida-01", "num_free_devices": 4},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="A100", num_gpus=1) == "india-noida-01"

    def test_in1_preferred_over_in3(self, mock_transport):
        """GPU in both IN1 and IN3 should pick IN1 after IN2."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "A6000", "region": "india-chennai-02", "num_free_devices": 4},
                {"gpu_type": "A6000", "region": "india-chennai-01", "num_free_devices": 4},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="A6000", num_gpus=1) == "india-chennai-01"

    def test_unknown_region_sorts_last(self, mock_transport):
        """Unknown region should sort after all known regions."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "unknown-region", "num_free_devices": 8},
                {"gpu_type": "H100", "region": "india-noida-01", "num_free_devices": 8},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-noida-01"

    def test_unknown_only_region_is_not_routable(self, mock_transport):
        """Backend rows for regions this CLI cannot route to must not fall through to IN2."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "A100", "region": "india-01", "num_free_devices": 8},
            ]
        }
        with pytest.raises(ValidationError, match="not available in any supported region"):
            _resolve_region(mock_transport, gpu_type="A100", num_gpus=1)

    def test_gpu_type_none(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "num_free_devices": 5},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type=None, num_gpus=1) == INDIA_NOIDA_REGION

    # ── VM routing tests (API works) ────────────────────────────────────────

    def test_vm_filters_out_unsupported_regions(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "L4", "region": "unknown-region", "num_free_devices": 8},
                {"gpu_type": "L4", "region": "india-noida-01", "num_free_devices": 2},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="L4", num_gpus=1, template="vm") == INDIA_NOIDA_REGION

    def test_vm_raises_when_gpu_only_has_container_rows(self, mock_transport):
        """GPU with only container inventory should fail early, not silently fall back."""
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "RTX-PRO6000",
                    "region": CHENNAI_REGION,
                    "num_free_devices": 8,
                    "workload_type": "container",
                },
            ]
        }
        with pytest.raises(ValidationError, match="VM support is not available"):
            _resolve_region(mock_transport, gpu_type="RTX-PRO6000", num_gpus=1, template="vm")

    # ── workload_type filtering tests ──────────────────────────────────────

    def test_container_ignores_vm_only_entries(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "vm", "num_free_devices": 8},
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "container", "num_free_devices": 2},
            ]
        }
        # Container routing should use the container entry (2 free), not the vm entry (8 free)
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-noida-01"

    def test_container_raises_when_only_vm_entries(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "vm", "num_free_devices": 8},
            ]
        }
        with pytest.raises(ValidationError, match="not available for container"):
            _resolve_region(mock_transport, gpu_type="H100", num_gpus=1)

    def test_vm_ignores_container_only_entries(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "container", "num_free_devices": 8},
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "vm", "num_free_devices": 3},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1, template="vm") == "india-noida-01"

    def test_vm_raises_when_only_container_entries(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "container", "num_free_devices": 8},
            ]
        }
        with pytest.raises(ValidationError, match="VM support is not available"):
            _resolve_region(mock_transport, gpu_type="H100", num_gpus=1, template="vm")

    def test_null_workload_type_matches_both(self, mock_transport):
        """Legacy entries with workload_type=None work for both container and VM."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-noida-01", "num_free_devices": 4},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1) == "india-noida-01"
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1, template="vm") == "india-noida-01"

    def test_vm_picks_null_over_nothing(self, mock_transport):
        """IN3 entry with workload_type=null (supports both) should serve VM routing."""
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "H100", "region": "india-chennai-02", "workload_type": None, "num_free_devices": 4},
                {"gpu_type": "H100", "region": "india-noida-01", "workload_type": "container", "num_free_devices": 8},
            ]
        }
        assert _resolve_region(mock_transport, gpu_type="H100", num_gpus=1, template="vm") == "india-chennai-02"


# ── _poll_until_running ──────────────────────────────────────────────────────


class TestPollUntilRunning:
    def test_running_immediately(self, mock_transport):
        mock_transport.request.return_value = {"status": "Running", "error": None, "code": None}
        _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")
        assert mock_transport.request.call_count == 1

    def test_status_none_strings_are_coerced(self):
        status = StatusResponse(status="Running", error="None", code="None")
        assert status.error is None
        assert status.code is None

    def test_404_then_running(self, mock_transport):
        mock_transport.request.side_effect = [
            NotFoundError("not found"),
            {"status": "Running", "error": None, "code": None},
        ]
        with patch("jarvislabs.instances.time.sleep"):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")
        assert mock_transport.request.call_count == 2

    def test_failed_raises(self, mock_transport):
        mock_transport.request.return_value = {"status": "Failed", "error": "out of memory", "code": 500}
        with pytest.raises(APIError, match="creation failed"):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")

    def test_timeout_raises(self, mock_transport):
        mock_transport.request.return_value = {"status": "Creating", "error": None, "code": None}
        with (
            patch("jarvislabs.instances.time.monotonic", side_effect=[0, 500, 601]),
            patch("jarvislabs.instances.time.sleep"),
            pytest.raises(APIError, match=r"Timed out.*jl get 1"),
        ):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")

    def test_in3_uses_same_timeout(self, mock_transport):
        mock_transport.request.return_value = {"status": "Creating", "error": None, "code": None}
        with (
            patch("jarvislabs.instances.time.monotonic", side_effect=[0, 500, 601]),
            patch("jarvislabs.instances.time.sleep"),
            pytest.raises(APIError, match=r"Timed out.*jl get 1"),
        ):
            _poll_until_running(mock_transport, machine_id=1, region=CHENNAI_02_REGION)

    def test_transient_api_errors_tolerated(self, mock_transport):
        mock_transport.request.side_effect = [
            APIError(502, "bad gateway"),
            APIError(500, "server error"),
            {"status": "Running", "error": None, "code": None},
        ]
        with patch("jarvislabs.instances.time.sleep"):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")
        assert mock_transport.request.call_count == 3

    def test_repeated_transient_errors_raises(self, mock_transport):
        mock_transport.request.side_effect = [APIError(502, "bad gateway")] * 5
        with (
            patch("jarvislabs.instances.time.sleep"),
            pytest.raises(APIError, match="bad gateway"),
        ):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")

    def test_permanent_api_error_raises_immediately(self, mock_transport):
        mock_transport.request.side_effect = APIError(400, "bad request")
        with pytest.raises(APIError, match="bad request"):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")
        assert mock_transport.request.call_count == 1

    def test_notfound_resets_transient_counter(self, mock_transport):
        mock_transport.request.side_effect = [
            APIError(502, "bad gateway"),
            APIError(502, "bad gateway"),
            NotFoundError("not found"),  # resets counter
            APIError(502, "bad gateway"),
            APIError(502, "bad gateway"),
            {"status": "Running", "error": None, "code": None},
        ]
        with patch("jarvislabs.instances.time.sleep"):
            _poll_until_running(mock_transport, machine_id=1, region="india-noida-01")
        assert mock_transport.request.call_count == 6


# ── _fetch_instances ─────────────────────────────────────────────────────────


class TestFetchInstances:
    def test_normal(self, mock_transport):
        mock_transport.request.return_value = {
            "success": True,
            "instances": [
                {"machine_id": 1, "status": "Running", "template": "pytorch"},
                {
                    "machine_id": 2,
                    "status": "Paused",
                    "template": "vm",
                    "public_ip": "203.0.113.10",
                    "private_ip": "10.0.0.2",
                    "vpc_id": "vpc-abc123",
                    "ssh_command": "ssh root@203.0.113.10",
                },
            ],
        }
        result = _fetch_instances(mock_transport)
        assert len(result) == 2
        assert result[0].machine_id == 1
        assert result[1].status == "Paused"
        assert result[1].public_ip is None
        assert result[1].private_ip == "10.0.0.2"
        assert result[1].vpc_id == "vpc-abc123"
        assert result[1].ssh_command is None

    def test_empty(self, mock_transport):
        mock_transport.request.return_value = {"success": True, "instances": []}
        assert _fetch_instances(mock_transport) == []


# ── _get_instance ────────────────────────────────────────────────────────────


class TestGetInstance:
    def test_success(self, mock_transport):
        mock_transport.request.return_value = _INST_RESP
        instance = _get_instance(mock_transport, 42)
        assert instance.machine_id == 42
        assert instance.private_ip == "10.11.2.10"
        assert instance.vpc_id is None

    def test_not_found(self, mock_transport):
        mock_transport.request.return_value = {"success": False}
        with pytest.raises(NotFoundError):
            _get_instance(mock_transport, 99)

    def test_retries_success_on_second(self, mock_transport):
        mock_transport.request.side_effect = [NotFoundError("lag"), _INST_RESP]
        with patch("jarvislabs.instances.time.sleep"):
            assert _get_instance(mock_transport, 42, retries=2).machine_id == 42

    def test_retries_all_fail(self, mock_transport):
        mock_transport.request.side_effect = NotFoundError("gone")
        with patch("jarvislabs.instances.time.sleep"), pytest.raises(NotFoundError):
            _get_instance(mock_transport, 42, retries=2)
        assert mock_transport.request.call_count == 3


# ── Scripts ───────────────────────────────────────────────────────────────────


class TestScripts:
    def test_list_parses_script_meta(self, mock_transport):
        mock_transport.request.return_value = {
            "success": True,
            "script_meta": [{"script_id": 11, "script_name": "bootstrap"}],
        }

        scripts = _make_scripts(mock_transport).list()
        assert len(scripts) == 1
        assert scripts[0].script_id == 11
        assert scripts[0].script_name == "bootstrap"

    def test_list_handles_empty(self, mock_transport):
        mock_transport.request.return_value = {"success": True, "script_meta": []}
        scripts = _make_scripts(mock_transport).list()
        assert scripts == []

    def test_add_uses_multipart_and_query_params(self, mock_transport):
        mock_transport.request.return_value = {"message": "Script added successfully."}
        _make_scripts(mock_transport).add(b"echo hi", name="init-script")

        kwargs = mock_transport.request.call_args.kwargs
        assert kwargs["params"] == {"name": "init-script"}
        filename, content, mime = kwargs["files"]["script"]
        assert filename == "startup.sh"
        assert content == b"echo hi"
        assert mime == "application/x-sh"

    def test_update_uses_multipart_and_script_id(self, mock_transport):
        mock_transport.request.return_value = {"message": "Script added successfully."}
        _make_scripts(mock_transport).update(7, b"echo updated")

        kwargs = mock_transport.request.call_args.kwargs
        assert kwargs["params"] == {"script_id": 7}
        filename, content, mime = kwargs["files"]["script"]
        assert filename == "startup.sh"
        assert content == b"echo updated"
        assert mime == "application/x-sh"

    def test_remove_uses_delete_query(self, mock_transport):
        mock_transport.request.return_value = {"message": "Script deleted successfully."}
        _make_scripts(mock_transport).remove(9)

        mock_transport.request.assert_called_with("DELETE", "scripts/", params={"script_id": 9})

    def test_add_rejects_empty_script(self, mock_transport):
        with pytest.raises(ValidationError, match="cannot be empty"):
            _make_scripts(mock_transport).add(b"   \n")


class TestFilesystems:
    def test_list_parses_filesystems(self, mock_transport):
        mock_transport.request.return_value = [
            {"fs_id": 1, "fs_name": "data", "storage": 100},
            {"fs_id": 2, "fs_name": "models", "storage": 200},
        ]

        items = _make_filesystems(mock_transport).list()
        assert len(items) == 2
        assert items[0].fs_id == 1
        assert items[0].fs_name == "data"
        assert items[0].storage == 100

    def test_get_returns_matching_filesystem(self, mock_transport):
        mock_transport.request.return_value = [
            {"fs_id": 1, "fs_name": "data", "storage": 100, "region": "india-noida-01"},
            {"fs_id": 2, "fs_name": "models", "storage": 200, "region": "india-chennai-01"},
        ]

        fs = _make_filesystems(mock_transport).get(2)

        assert fs.fs_name == "models"
        assert fs.region == "india-chennai-01"

    def test_get_missing_filesystem_raises_not_found(self, mock_transport):
        mock_transport.request.return_value = [{"fs_id": 1, "fs_name": "data", "storage": 100}]

        with pytest.raises(NotFoundError, match="Filesystem 999 not found"):
            _make_filesystems(mock_transport).get(999)

    def test_create_uses_expected_payload(self, mock_transport):
        mock_transport.request.return_value = {"fs_id": 15}
        fs_id = _make_filesystems(mock_transport).create("data", 120)

        assert fs_id == 15
        mock_transport.request.assert_called_with(
            "POST",
            "filesystem/create",
            json={"fs_name": "data", "storage": 120, "region": "india-noida-01"},
            base_url="https://backendn.jarvislabs.net/",
        )

    def test_create_with_region(self, mock_transport):
        mock_transport.request.return_value = {"fs_id": 16}
        fs_id = _make_filesystems(mock_transport).create("data", 120, region="IN1")

        assert fs_id == 16
        mock_transport.request.assert_called_with(
            "POST",
            "filesystem/create",
            json={"fs_name": "data", "storage": 120, "region": "india-chennai-01"},
            base_url="https://backendc.jarvislabs.net/",
        )

    def test_create_rejects_unknown_region(self, mock_transport):
        with pytest.raises(ValidationError, match="Unknown region"):
            _make_filesystems(mock_transport).create("data", 100, region="XX9")

    def test_edit_raises_for_regionless_filesystem(self, mock_transport):
        mock_transport.request.return_value = [{"fs_id": 7, "fs_name": "old", "storage": 100}]
        with pytest.raises(ValidationError, match="no region set"):
            _make_filesystems(mock_transport).edit(7, 200)

    def test_remove_raises_for_missing_filesystem(self, mock_transport):
        mock_transport.request.return_value = [
            {"fs_id": 99, "fs_name": "other", "storage": 50, "region": "india-chennai-01"}
        ]
        with pytest.raises(NotFoundError, match="not found"):
            _make_filesystems(mock_transport).remove(7)

    def test_create_validates_inputs(self, mock_transport):
        with pytest.raises(ValidationError, match="cannot be empty"):
            _make_filesystems(mock_transport).create("", 100)
        with pytest.raises(ValidationError, match="30 characters or fewer"):
            _make_filesystems(mock_transport).create("x" * 31, 100)
        with pytest.raises(ValidationError, match="between 50GB and 2048GB"):
            _make_filesystems(mock_transport).create("data", 49)

    def test_edit_uses_expected_payload(self, mock_transport):
        mock_transport.request.side_effect = [
            [{"fs_id": 7, "fs_name": "data", "storage": 100, "region": "india-noida-01"}],  # list for _fs_region
            {"message": "Filesystem updated successfully", "fs_id": 21},  # edit
        ]
        fs_id = _make_filesystems(mock_transport).edit(7, 180)

        assert fs_id == 21
        mock_transport.request.assert_called_with(
            "POST",
            "filesystem/edit",
            json={"fs_id": 7, "storage": 180},
            base_url="https://backendn.jarvislabs.net/",
        )

    def test_edit_in1_filesystem_routes_to_chennai_backend(self, mock_transport):
        mock_transport.request.side_effect = [
            [{"fs_id": 7, "fs_name": "data", "storage": 100, "region": "india-chennai-01"}],  # list for _fs_region
            {"message": "Filesystem updated successfully", "fs_id": 21},  # edit
        ]
        fs_id = _make_filesystems(mock_transport).edit(7, 200)

        assert fs_id == 21
        mock_transport.request.assert_called_with(
            "POST",
            "filesystem/edit",
            json={"fs_id": 7, "storage": 200},
            base_url=REGION_URLS["india-chennai-01"],
        )

    def test_remove_uses_expected_query(self, mock_transport):
        mock_transport.request.side_effect = [
            [{"fs_id": 9, "fs_name": "data", "storage": 100, "region": "india-chennai-01"}],  # list for _fs_region
            {"success": True},  # delete
        ]
        ok = _make_filesystems(mock_transport).remove(9)
        assert ok is True
        mock_transport.request.assert_called_with(
            "POST", "filesystem/delete", params={"fs_id": 9}, base_url="https://backendc.jarvislabs.net/"
        )

    def test_remove_raises_when_backend_reports_failure(self, mock_transport):
        mock_transport.request.side_effect = [
            [{"fs_id": 9, "fs_name": "data", "storage": 100, "region": "india-chennai-01"}],  # list for _fs_region
            {"success": False, "error": "busy"},  # delete
        ]
        with pytest.raises(APIError, match="Failed to remove filesystem"):
            _make_filesystems(mock_transport).remove(9)


# ── create() payload ─────────────────────────────────────────────────────────


class TestCreatePayload:
    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_all_params(self, _poll, mock_get, mock_transport):
        mock_transport.request.side_effect = [
            {"server_meta": []},
            [{"fs_id": 7}],
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(
            gpu_type="RTX5000",
            num_gpus=1,
            template="pytorch",
            storage=50,
            name="test",
            disk_type="ssd",
            http_ports="8080,9090",
            script_id="s1",
            script_args="--flag",
            fs_id=7,
            arguments="--arg",
        )

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["gpu_type"] == "RTX5000"
        assert payload["hdd"] == 50
        assert payload["is_spot"] is False
        assert "is_reserved" not in payload
        assert payload["disk_type"] == "ssd"
        assert payload["http_ports"] == "8080,9090"
        assert payload["script_id"] == "s1"
        assert payload["script_args"] == "--flag"
        assert payload["fs_id"] == 7
        assert payload["arguments"] == "--arg"

    @patch("jarvislabs.server_meta._check_gpu_in_region")
    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    @patch("jarvislabs.instances._resolve_region")
    def test_explicit_region_code_is_normalized(self, _resolve, _poll, mock_get, mock_check_region, mock_transport):
        mock_transport.request.return_value = {"machine_id": 1}
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(gpu_type="RTX5000", region="IN2")

        _resolve.assert_not_called()
        mock_check_region.assert_called_once_with(
            mock_transport, "RTX5000", 1, "india-noida-01", template="pytorch", require_spot=False
        )
        assert mock_transport.request.call_args.kwargs["json"]["region"] == "india-noida-01"
        assert mock_transport.request.call_args.kwargs["base_url"] == REGION_URLS["india-noida-01"]

    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_create_spot_sends_is_spot(self, _poll, mock_get, mock_transport):
        mock_transport.request.side_effect = [
            {
                "server_meta": [
                    {
                        "gpu_type": "L4",
                        "region": "india-noida-01",
                        "num_free_devices": 8,
                        "spot_price": 0.29,
                        "workload_type": "container",
                    }
                ]
            },
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(gpu_type="L4", region="IN2", is_spot=True)

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["is_spot"] is True
        assert "is_reserved" not in payload

    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_cpu_vm_create_uses_cpu_endpoint_and_backend_plans(self, _poll, mock_get, mock_transport):
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            {
                "server_meta": [],
                "cpu_meta": {
                    "combinations": [
                        {
                            "vcpus": 4,
                            "ram_gb": 16,
                            "price": 0.12,
                            "available": True,
                            "regions": {"india-noida-01": True},
                        }
                    ]
                },
            },
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(template="vm", cpu=True, storage=100)

        assert mock_transport.request.call_args.args == ("POST", "templates/vm/cpu/create")
        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["num_cpus"] == 1
        assert payload["vcpus"] == 4
        assert payload["ram_gb"] == 16
        assert payload["hdd"] == 100
        assert payload["region"] == "india-noida-01"
        assert "fs_id" not in payload

    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_cpu_vm_create_with_fs_id_infers_region_and_sends_fs_id(self, _poll, mock_get, mock_transport):
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            [{"fs_id": 7, "fs_name": "shared", "storage": 50, "region": CHENNAI_REGION}],
            {
                "server_meta": [],
                "cpu_meta": {
                    "combinations": [
                        {
                            "vcpus": 4,
                            "ram_gb": 16,
                            "price": 0.12,
                            "available": True,
                            "regions": {"india-noida-01": True, CHENNAI_REGION: True},
                        }
                    ]
                },
            },
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(template="vm", cpu=True, storage=100, fs_id=7)

        assert mock_transport.request.call_args.args == ("POST", "templates/vm/cpu/create")
        assert mock_transport.request.call_args.kwargs["base_url"] == REGION_URLS[CHENNAI_REGION]
        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["region"] == CHENNAI_REGION
        assert payload["fs_id"] == 7

    def test_cpu_vm_create_with_mismatched_fs_region_raises(self, mock_transport):
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            [{"fs_id": 7, "fs_name": "shared", "storage": 50, "region": CHENNAI_REGION}],
        ]

        with pytest.raises(ValidationError, match="same region"):
            _make_instances(mock_transport).create(template="vm", cpu=True, storage=100, region="IN2", fs_id=7)

    def test_cpu_vm_create_with_missing_fs_id_raises(self, mock_transport):
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            [{"fs_id": 7, "fs_name": "shared", "storage": 50, "region": CHENNAI_REGION}],
        ]

        with pytest.raises(NotFoundError, match="Filesystem 999 not found"):
            _make_instances(mock_transport).create(template="vm", cpu=True, storage=100, fs_id=999)

    def test_old_region_is_unknown(self, mock_transport):
        with pytest.raises(ValidationError, match="Unknown region"):
            _make_instances(mock_transport).create(gpu_type="L4", region="india-01")
        mock_transport.request.assert_not_called()

    def test_vm_region_validation_uses_workload_type_for_in1(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "RTX-PRO6000",
                    "region": CHENNAI_REGION,
                    "num_free_devices": 6,
                    "workload_type": "container",
                },
            ]
        }

        with pytest.raises(ValidationError, match="available for containers in IN1"):
            _validate_create_region(
                mock_transport,
                region=CHENNAI_REGION,
                template="vm",
                gpu_type="RTX-PRO6000",
                num_gpus=1,
            )

    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_instances_create_with_in1_region_routes_to_chennai(self, _poll, mock_get, mock_transport):
        mock_transport.request.side_effect = [
            {
                "server_meta": [
                    {
                        "gpu_type": "RTX-PRO6000",
                        "region": CHENNAI_REGION,
                        "num_free_devices": 6,
                        "workload_type": "container",
                    },
                ]
            },
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(gpu_type="RTX-PRO6000", region="IN1")

        assert mock_transport.request.call_args.kwargs["json"]["region"] == CHENNAI_REGION
        assert mock_transport.request.call_args.kwargs["base_url"] == REGION_URLS[CHENNAI_REGION]

    @patch("jarvislabs.server_meta._check_gpu_in_region")
    def test_create_region_uses_generic_unavailable_message(self, mock_check, mock_transport):
        mock_check.side_effect = ValidationError("RTX5000 is not available in IN3.")

        with pytest.raises(ValidationError, match="RTX5000 is not available in IN3\\."):
            _validate_create_region(
                mock_transport,
                region="india-chennai-02",
                template="pytorch",
                gpu_type="RTX5000",
                num_gpus=1,
            )

    def test_on_demand_region_validation_uses_effective_capacity(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "H100",
                    "region": "india-noida-01",
                    "num_free_devices": 0,
                    "effective_num_free_devices": 1,
                },
            ]
        }

        _validate_create_region(
            mock_transport,
            region="india-noida-01",
            template="pytorch",
            gpu_type="H100",
            num_gpus=1,
        )

    def test_spot_region_validation_uses_normal_free_capacity(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {
                    "gpu_type": "L4",
                    "region": "india-noida-01",
                    "num_free_devices": 0,
                    "effective_num_free_devices": 8,
                    "spot_price": 0.29,
                },
            ]
        }

        with pytest.raises(ValidationError, match="No free spot L4 GPUs in IN2"):
            _validate_create_region(
                mock_transport,
                region="india-noida-01",
                template="pytorch",
                gpu_type="L4",
                num_gpus=1,
                is_spot=True,
            )

    def test_resume_region_unavailable_message_mentions_paused_instances(self, mock_transport):
        mock_transport.request.return_value = {
            "server_meta": [
                {"gpu_type": "RTX5000", "region": CHENNAI_REGION, "num_free_devices": 8},
            ]
        }

        with patch("jarvislabs.instances._get_instance") as mock_get:
            existing = _mock_existing_instance()
            existing.gpu_type = "L4"
            existing.region = "india-noida-01"
            mock_get.return_value = existing

            with pytest.raises(ValidationError, match="Paused instances can only resume in their original region"):
                _make_instances(mock_transport).resume(10, gpu_type="RTX5000")

    @patch("jarvislabs.instances._resolve_region", return_value="india-noida-01")
    def test_invalid_fs_id_raises(self, _region, mock_transport):
        mock_transport.request.return_value = [{"fs_id": 7}]

        with pytest.raises(NotFoundError, match="Filesystem 999 not found"):
            _make_instances(mock_transport).create(gpu_type="RTX5000", fs_id=999)

        mock_transport.request.assert_called_once_with("GET", "filesystem/list")

    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_create_keeps_explicit_storage(self, _poll, mock_get, mock_transport):
        mock_transport.request.return_value = {"machine_id": 1}
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(gpu_type="H200", storage=20)
        assert mock_transport.request.call_args.kwargs["json"]["hdd"] == 20

    @patch("jarvislabs.instances._resolve_region", return_value="india-noida-01")
    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_vm_create_l4_keeps_explicit_storage(self, _poll, mock_get, _region, mock_transport):
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(gpu_type="L4", template="vm", storage=40)
        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["hdd"] == 40
        assert payload["gpu_type"] == "L4"

    @patch("jarvislabs.instances._resolve_region", return_value="india-noida-01")
    @patch("jarvislabs.instances._get_instance")
    @patch("jarvislabs.instances._poll_until_running")
    def test_vm_create_a100_keeps_explicit_storage(self, _poll, mock_get, _region, mock_transport):
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            {"machine_id": 1},
        ]
        mock_get.return_value = MagicMock(machine_id=1)

        _make_instances(mock_transport).create(gpu_type="A100", template="vm", storage=40)
        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["hdd"] == 40
        assert payload["gpu_type"] == "A100"


# ── resume() payload ─────────────────────────────────────────────────────────


class TestResumePayload:
    def _setup_resume(self, mock_transport):
        existing = _mock_existing_instance()
        mock_get = patch("jarvislabs.instances._get_instance").start()
        patch("jarvislabs.instances._poll_until_running").start()
        mock_get.side_effect = [existing, MagicMock(machine_id=11)]
        mock_transport.request.return_value = {"machine_id": 11}
        return _make_instances(mock_transport)

    def teardown_method(self):
        patch.stopall()

    def test_user_params_override(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10, gpu_type="A100", num_gpus=2, storage=100, name="new-name")

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["gpu_type"] == "A100"
        assert payload["num_gpus"] == 2
        assert payload["hdd"] == 100
        assert payload["name"] == "new-name"

    def test_falls_back_to_instance_values(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10)

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["gpu_type"] == "RTX5000"
        assert payload["num_gpus"] == 1
        assert payload["hdd"] == 40
        assert payload["name"] == "old-name"
        assert payload["is_spot"] is False
        assert "is_reserved" not in payload

    @patch("jarvislabs.instances._check_gpu_in_region")
    def test_resume_spot_sends_is_spot(self, mock_check, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10, is_spot=True)

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["is_spot"] is True
        assert "is_reserved" not in payload
        mock_check.assert_called_once()

    @patch("jarvislabs.instances._check_gpu_in_region")
    def test_resume_spot_with_new_gpu_checks_spot_capacity(self, mock_check, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10, gpu_type="A100", is_spot=True)

        assert all(call.kwargs.get("require_spot") for call in mock_check.call_args_list)

    def test_script_args_defaults_to_empty(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10)
        assert mock_transport.request.call_args.kwargs["json"]["script_args"] == ""

    def test_resume_sends_http_ports_in_payload(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10, http_ports="7860,8080")

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["http_ports"] == "7860,8080"

    def test_resume_sends_empty_http_ports_by_default(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10)

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["http_ports"] == ""

    def test_vm_resume_uses_vm_endpoint(self, mock_transport):
        existing = _mock_existing_instance()
        existing.template = "vm"
        existing.region = "india-noida-01"
        mock_get = patch("jarvislabs.instances._get_instance").start()
        patch("jarvislabs.instances._poll_until_running").start()
        mock_get.side_effect = [existing, MagicMock(machine_id=11)]
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            {"machine_id": 11},
        ]

        _make_instances(mock_transport).resume(10)

        assert mock_transport.request.call_args_list[1].args == ("POST", "templates/vm/resume")

    def test_resume_non_paused_raises(self, mock_transport):
        mock_get = patch("jarvislabs.instances._get_instance").start()
        running = MagicMock(status="Running")
        mock_get.return_value = running
        with pytest.raises(ValidationError, match="Paused"):
            _make_instances(mock_transport).resume(10)

    def test_invalid_fs_id_raises(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        mock_transport.request.side_effect = [[{"fs_id": 7}]]

        with pytest.raises(NotFoundError, match="Filesystem 999 not found"):
            instances.resume(10, fs_id=999)

        mock_transport.request.assert_called_once_with("GET", "filesystem/list")

    def test_vm_resume_requires_ssh_key(self, mock_transport):
        existing = _mock_existing_instance()
        existing.template = "vm"
        existing.region = "india-noida-01"
        mock_get = patch("jarvislabs.instances._get_instance").start()
        mock_get.return_value = existing

        with pytest.raises(ValidationError, match="SSH key"):
            _make_instances(mock_transport).resume(10)

    def test_vm_resume_a100_keeps_explicit_resize_storage(self, mock_transport):
        existing = _mock_existing_instance()
        existing.template = "vm"
        existing.region = "india-noida-01"
        existing.gpu_type = "A100"
        existing.storage_gb = 40
        mock_get = patch("jarvislabs.instances._get_instance").start()
        patch("jarvislabs.instances._poll_until_running").start()
        mock_get.side_effect = [existing, MagicMock(machine_id=11)]
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            {"machine_id": 11},
        ]

        instances = _make_instances(mock_transport)
        instances.resume(10, storage=60)

        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["hdd"] == 60

    def test_resume_paused_instance_routes_to_original_backend(self, mock_transport):
        instances = self._setup_resume(mock_transport)
        instances.resume(10)

        assert mock_transport.request.call_args.kwargs["base_url"] == REGION_URLS["india-noida-01"]
        assert mock_transport.request.call_args.args == ("POST", "templates/pytorch/resume")

    def test_cpu_vm_resume_uses_cpu_endpoint(self, mock_transport):
        existing = _mock_existing_instance()
        existing.template = "vm"
        existing.gpu_type = "CPU"
        existing.region = "india-noida-01"
        existing.storage_gb = 100
        mock_transport.request.side_effect = [
            [_DUMMY_KEY.model_dump()],
            {"machine_id": 11},
        ]

        with (
            patch("jarvislabs.instances._get_instance", side_effect=[existing, MagicMock(machine_id=11)]),
            patch("jarvislabs.instances._poll_until_running"),
        ):
            _make_instances(mock_transport).resume(10)

        assert mock_transport.request.call_args.args == ("POST", "templates/vm/cpu/resume")
        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["machine_id"] == 10
        assert payload["num_cpus"] == 1
        assert "fs_id" not in payload

    def test_cpu_vm_resume_with_fs_id_sends_fs_id(self, mock_transport):
        existing = _mock_existing_instance()
        existing.template = "vm"
        existing.gpu_type = "CPU"
        existing.region = "india-noida-01"
        existing.storage_gb = 100
        mock_transport.request.side_effect = [
            [{"fs_id": 7, "fs_name": "shared", "storage": 50, "region": "india-noida-01"}],
            [_DUMMY_KEY.model_dump()],
            {"machine_id": 11},
        ]

        with (
            patch("jarvislabs.instances._get_instance", side_effect=[existing, MagicMock(machine_id=11)]),
            patch("jarvislabs.instances._poll_until_running"),
        ):
            _make_instances(mock_transport).resume(10, fs_id=7)

        assert mock_transport.request.call_args.args == ("POST", "templates/vm/cpu/resume")
        payload = mock_transport.request.call_args.kwargs["json"]
        assert payload["fs_id"] == 7

    def test_cpu_vm_resume_with_mismatched_fs_region_raises(self, mock_transport):
        existing = _mock_existing_instance()
        existing.template = "vm"
        existing.gpu_type = "CPU"
        existing.region = "india-noida-01"
        existing.storage_gb = 100
        mock_transport.request.return_value = [
            {"fs_id": 7, "fs_name": "shared", "storage": 50, "region": CHENNAI_REGION}
        ]

        with (
            patch("jarvislabs.instances._get_instance", return_value=existing),
            pytest.raises(ValidationError, match="same region"),
        ):
            _make_instances(mock_transport).resume(10, fs_id=7)


class TestLifecycleRouting:
    def test_pause_vm_uses_vm_endpoint(self, mock_transport):
        instance = MagicMock(template="vm", region="india-noida-01")
        with patch("jarvislabs.instances._get_instance", return_value=instance):
            mock_transport.request.return_value = {"success": True}
            _make_instances(mock_transport).pause(10)

        mock_transport.request.assert_called_once_with(
            "POST",
            "templates/vm/pause",
            params={"machine_id": 10},
            base_url=REGION_URLS["india-noida-01"],
        )

    def test_pause_cpu_vm_uses_cpu_endpoint(self, mock_transport):
        instance = MagicMock(template="vm", gpu_type="CPU", region="india-noida-01")
        with patch("jarvislabs.instances._get_instance", return_value=instance):
            mock_transport.request.return_value = {"success": True}
            _make_instances(mock_transport).pause(10)

        mock_transport.request.assert_called_once_with(
            "POST",
            "templates/vm/cpu/pause",
            params={"machine_id": 10},
            base_url=REGION_URLS["india-noida-01"],
        )

    def test_destroy_vm_uses_vm_endpoint(self, mock_transport):
        instance = MagicMock(template="vm", region="india-noida-01")
        with patch("jarvislabs.instances._get_instance", return_value=instance):
            mock_transport.request.return_value = {"success": True}
            _make_instances(mock_transport).destroy(10)

        mock_transport.request.assert_called_once_with(
            "POST",
            "templates/vm/destroy",
            params={"machine_id": 10},
            base_url=REGION_URLS["india-noida-01"],
        )

    def test_destroy_cpu_vm_uses_cpu_endpoint(self, mock_transport):
        instance = MagicMock(template="vm", gpu_type="CPU", region="india-noida-01")
        with patch("jarvislabs.instances._get_instance", return_value=instance):
            mock_transport.request.return_value = {"success": True}
            _make_instances(mock_transport).destroy(10)

        mock_transport.request.assert_called_once_with(
            "POST",
            "templates/vm/cpu/destroy",
            params={"machine_id": 10},
            base_url=REGION_URLS["india-noida-01"],
        )

    def test_destroy_treats_missing_instance_as_success_after_error_payload(self, mock_transport):
        instance = MagicMock(template="pytorch", region="india-noida-01")
        with patch("jarvislabs.instances._get_instance") as mock_get:
            mock_get.side_effect = [
                instance,
                NotFoundError("Instance 10 not found"),
            ]
            mock_transport.request.return_value = {"error": "Unknown error"}

            assert _make_instances(mock_transport).destroy(10) is True

    def test_destroy_treats_destroying_instance_as_success_after_error_payload(self, mock_transport):
        instance = MagicMock(template="pytorch", region="india-noida-01")
        destroying = MagicMock(status="Destroying")
        with patch("jarvislabs.instances._get_instance") as mock_get:
            mock_get.side_effect = [
                instance,
                destroying,
            ]
            mock_transport.request.return_value = {"error": "Unknown error"}

            assert _make_instances(mock_transport).destroy(10) is True

    def test_destroy_treats_missing_instance_as_success_after_api_error(self, mock_transport):
        instance = MagicMock(template="pytorch", region="india-noida-01")
        with patch("jarvislabs.instances._get_instance") as mock_get:
            mock_get.side_effect = [
                instance,
                NotFoundError("Instance 10 not found"),
            ]
            mock_transport.request.side_effect = APIError(500, "Unknown error")

            assert _make_instances(mock_transport).destroy(10) is True

    def test_destroy_raises_when_instance_still_exists_after_error_payload(self, mock_transport):
        instance = MagicMock(template="pytorch", region="india-noida-01")
        with (
            patch("jarvislabs.instances._get_instance", return_value=instance),
            patch("jarvislabs.instances.time.sleep"),
            pytest.raises(APIError, match="Failed to destroy instance: Unknown error"),
        ):
            mock_transport.request.return_value = {"error": "Unknown error"}
            _make_instances(mock_transport).destroy(10)


class TestRenameInstance:
    def test_rename_calls_machine_name_endpoint(self, mock_transport):
        mock_transport.request.return_value = {"success": True}
        _make_instances(mock_transport).rename(42, "renamed")

        mock_transport.request.assert_called_with(
            "PUT",
            "machines/machine_name",
            params={"machine_id": 42, "machine_name": "renamed"},
        )

    def test_rename_rejects_empty_name(self, mock_transport):
        with pytest.raises(ValidationError, match="cannot be empty"):
            _make_instances(mock_transport).rename(42, "  ")

    def test_rename_rejects_long_name(self, mock_transport):
        with pytest.raises(ValidationError, match="40 characters or fewer"):
            _make_instances(mock_transport).rename(42, "x" * 41)


# ── Model serialization (display codes & field filtering) ───────────────────


class TestModelSerialization:
    def test_server_meta_gpu_region_is_display_code(self):
        from jarvislabs.models import ServerMetaGPU

        gpu = ServerMetaGPU(gpu_type="A100", region="india-noida-01", num_free_devices=4)
        dumped = gpu.model_dump()
        assert dumped["region"] == "IN2"
        # attribute access still returns raw ID
        assert gpu.region == "india-noida-01"

    def test_server_meta_gpu_preserves_spot_fields_and_drops_unneeded_extras(self):
        from jarvislabs.models import ServerMetaGPU

        gpu = ServerMetaGPU(
            gpu_type="A100",
            region="india-noida-01",
            num_free_devices=4,
            p_num_free_devices=6,
            spot_price=0.5,
            num_gpus="8",
        )
        dumped = gpu.model_dump()
        assert "p_num_free_devices" not in dumped
        assert dumped["spot_price"] == 0.5
        assert "num_gpus" not in dumped

    def test_instance_region_is_display_code(self):
        from jarvislabs.models import Instance

        inst = Instance(machine_id=1, status="Running", template="pytorch", region="india-chennai-02")
        dumped = inst.model_dump()
        assert dumped["region"] == "IN3"
        assert inst.region == "india-chennai-02"

    def test_instance_region_none_stays_none(self):
        from jarvislabs.models import Instance

        inst = Instance(machine_id=1, status="Running", template="pytorch", region=None)
        assert inst.model_dump()["region"] is None

    def test_running_instance_preserves_connection_details(self):
        from jarvislabs.models import Instance

        inst = Instance(
            machine_id=1,
            status="Running",
            template="vm",
            public_ip="203.0.113.10",
            private_ip="10.0.0.2",
            vpc_id="vpc-abc123",
            ssh_command="ssh root@203.0.113.10",
        )

        assert inst.public_ip == "203.0.113.10"
        assert inst.private_ip == "10.0.0.2"
        assert inst.vpc_id == "vpc-abc123"
        assert inst.ssh_command == "ssh root@203.0.113.10"

    def test_paused_container_clears_released_connection_details(self):
        from jarvislabs.models import Instance

        inst = Instance(
            machine_id=1,
            status="Paused",
            template="pytorch",
            public_ip="203.0.113.10",
            private_ip="10.11.2.10",
            ssh_command="ssh root@203.0.113.10",
        )

        assert inst.public_ip is None
        assert inst.private_ip is None
        assert inst.ssh_command is None

    def test_paused_vpc_vm_preserves_private_network_details(self):
        from jarvislabs.models import Instance

        inst = Instance(
            machine_id=1,
            status="Paused",
            template="vm",
            public_ip="203.0.113.10",
            private_ip="10.0.0.2",
            vpc_id="vpc-abc123",
            ssh_command="ssh root@203.0.113.10",
        )

        assert inst.public_ip is None
        assert inst.private_ip == "10.0.0.2"
        assert inst.vpc_id == "vpc-abc123"
        assert inst.ssh_command is None
