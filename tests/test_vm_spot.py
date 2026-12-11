"""Unit tests for Spot GPU VM and Spot CPU VM support in the SDK and CLI."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from jarvislabs.cli import render
from jarvislabs.cli.app import app
from jarvislabs.exceptions import ValidationError
from jarvislabs.instances import Instances
from jarvislabs.models import Instance
from jarvislabs.ssh_keys import SSHKeys

runner = CliRunner()

_SSH_KEYS = [{"key_id": "k1", "key_name": "default", "ssh_key": "ssh-ed25519 AAAA"}]
_SERVER_META = {
    "server_meta": [
        {
            "gpu_type": "H100",
            "region": "india-noida-01",
            "workload_type": "vm",
            "num_free_devices": 2,
            "effective_num_free_devices": 4,
            "spot_num_free_devices": 2,
            "price_per_hour": 3.0,
            "spot_price": 1.5,
            "vram": "80GB",
            "cpus_per_gpu": 16,
            "ram_per_gpu": 128,
        }
    ],
    "cpu_meta": {
        "combinations": [
            {
                "vcpus": 4,
                "ram_gb": 16,
                "price": 0.1,
                "spot_price": 0.04,
                "available": False,
                "regions": {"india-noida-01": False},
                "spot_available": True,
                "spot_regions": {"india-noida-01": True},
            }
        ]
    },
}


def _make_instances(mock_transport: MagicMock) -> Instances:
    return Instances(mock_transport, SSHKeys(mock_transport))


def test_sdk_create_spot_gpu_vm_sends_is_spot_true():
    transport = MagicMock()
    transport.request.side_effect = [
        _SERVER_META,
        _SSH_KEYS,
        {"machine_id": 501},
    ]
    with (
        patch("jarvislabs.instances._poll_until_running"),
        patch("jarvislabs.instances._get_instance", return_value=MagicMock(machine_id=501, is_spot=True)),
    ):
        _make_instances(transport).create(
            gpu_type="H100",
            num_gpus=1,
            template="vm",
            region="IN2",
            is_spot=True,
        )

    post_call = transport.request.call_args_list[-1]
    assert post_call.args[:2] == ("POST", "templates/vm/create")
    assert post_call.kwargs["json"]["is_spot"] is True


def test_sdk_create_spot_cpu_vm_selects_spot_plan_and_sends_is_spot_true():
    transport = MagicMock()
    transport.request.side_effect = [
        _SSH_KEYS,
        _SERVER_META,
        {"machine_id": 502},
    ]
    with (
        patch("jarvislabs.instances._poll_until_running"),
        patch("jarvislabs.instances._get_instance", return_value=MagicMock(machine_id=502, is_spot=True)),
    ):
        _make_instances(transport).create(
            template="vm",
            cpu=True,
            vcpus=4,
            ram=16,
            storage=100,
            region="IN2",
            is_spot=True,
        )

    post_call = transport.request.call_args_list[-1]
    assert post_call.args[:2] == ("POST", "templates/vm/cpu/create")
    assert post_call.kwargs["json"]["is_spot"] is True
    assert post_call.kwargs["json"]["vcpus"] == 4


def test_sdk_resume_spot_vm_preserves_spot_and_rejects_conversion():
    paused_spot_vm = Instance(
        machine_id=600,
        template="vm",
        gpu_type="H100",
        num_gpus=1,
        storage_gb=100,
        status="Paused",
        region="india-noida-01",
        is_spot=True,
    )
    transport = MagicMock()
    transport.request.side_effect = [
        _SERVER_META,
        _SSH_KEYS,
        {"machine_id": 601},
    ]
    with (
        patch("jarvislabs.instances._get_instance", side_effect=[paused_spot_vm, MagicMock(machine_id=601)]),
        patch("jarvislabs.instances._poll_until_running"),
    ):
        # Omitting is_spot on a Spot VM automatically resumes as Spot!
        _make_instances(transport).resume(600)

    post_call = transport.request.call_args_list[-1]
    assert post_call.kwargs["json"]["is_spot"] is True

    # Explicitly passing is_spot=False on a Spot VM raises ValidationError
    with (
        patch("jarvislabs.instances._get_instance", return_value=paused_spot_vm),
        pytest.raises(ValidationError, match="is a Spot VM and can only resume as Spot"),
    ):
        _make_instances(MagicMock()).resume(600, is_spot=False)


def test_preempting_instance_keeps_ssh_connection_details_and_renders_cpu_spot(capsys):
    inst = Instance(
        machine_id=702,
        name="spot-live",
        template="vm",
        gpu_type="H100",
        num_gpus=1,
        storage_gb=100,
        status="Preempting",
        region="india-noida-01",
        is_spot=True,
        public_ip="1.2.3.4",
        ssh_command="ssh ubuntu@1.2.3.4",
        preemption_deadline="2026-12-11T12:01:00Z",
    )
    assert inst.ssh_command == "ssh ubuntu@1.2.3.4"
    assert inst.public_ip == "1.2.3.4"

    render.cpu_vm_table(_SERVER_META["cpu_meta"], "USD")
    out = capsys.readouterr().out
    assert "Spot" in out
    assert "$0.04" in out


def test_cli_create_spot_gpu_and_cpu_vm_invokes_sdk():
    fake_inst = Instance(
        machine_id=700,
        template="vm",
        gpu_type="H100",
        num_gpus=1,
        storage_gb=100,
        status="Running",
        region="india-noida-01",
        is_spot=True,
    )
    mock_client = MagicMock()
    mock_client.instances.create.return_value = fake_inst
    mock_client.instances.resolve_cpu_vm_plan.return_value = (4, 16, "india-noida-01")
    mock_client.account.currency.return_value = "USD"

    with patch("jarvislabs.cli.instance.get_client", return_value=mock_client):
        res_gpu = runner.invoke(app, ["create", "--vm", "--gpu", "H100", "--spot", "--yes"])
        assert res_gpu.exit_code == 0, res_gpu.output
        assert mock_client.instances.create.call_args.kwargs["is_spot"] is True

        res_cpu = runner.invoke(app, ["create", "--vm", "--cpu", "--spot", "--yes"])
        assert res_cpu.exit_code == 0, res_cpu.output
        assert mock_client.instances.resolve_cpu_vm_plan.call_args.kwargs["is_spot"] is True
        assert mock_client.instances.create.call_args.kwargs["is_spot"] is True


def test_render_instance_detail_shows_preemption_deadline(capsys):
    inst = Instance(
        machine_id=701,
        name="spot-worker",
        template="vm",
        gpu_type="H100",
        num_gpus=1,
        storage_gb=100,
        status="Preempting",
        region="india-noida-01",
        is_spot=True,
        preemption_deadline="2026-12-11T12:01:00Z",
    )
    render.instance_detail(inst, "USD")
    output = capsys.readouterr().out
    assert "Preempting" in output
    assert "2026-12-11T12:01:00Z" in output
    assert "spot" in output
