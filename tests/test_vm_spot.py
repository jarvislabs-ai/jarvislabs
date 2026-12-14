"""Unit tests for Spot GPU VM and Spot CPU VM support in the SDK and CLI."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from jarvislabs.cli import render
from jarvislabs.cli.app import app
from jarvislabs.exceptions import APIError, ValidationError
from jarvislabs.instances import Instances, _poll_until_running
from jarvislabs.models import Instance, ServerMetaGPU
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
        pytest.raises(ValidationError, match="can only resume as Spot"),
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


def test_pause_and_destroy_reject_preempting_instance():
    preempting = Instance(
        machine_id=710,
        template="vm",
        gpu_type="H100",
        num_gpus=1,
        storage_gb=100,
        status="Preempting",
        region="india-noida-01",
        is_spot=True,
    )
    with (
        patch("jarvislabs.instances._get_instance", return_value=preempting),
        pytest.raises(ValidationError, match="already preempting"),
    ):
        _make_instances(MagicMock()).pause(710)

    with (
        patch("jarvislabs.instances._get_instance", return_value=preempting),
        pytest.raises(ValidationError, match="currently preempting"),
    ):
        _make_instances(MagicMock()).destroy(710)


def test_poll_until_running_handles_preempting_and_paused():
    transport_preempting = MagicMock()
    transport_preempting.request.return_value = {"status": "Preempting"}
    _poll_until_running(transport_preempting, 711, "india-noida-01")

    transport_paused = MagicMock()
    transport_paused.request.return_value = {"status": "Paused"}
    with pytest.raises(APIError, match="transitioned to Paused"):
        _poll_until_running(transport_paused, 712, "india-noida-01")


def test_sdk_resume_spot_cpu_vm_checks_spot_availability_without_resize():
    paused_spot_cpu = Instance(
        machine_id=720,
        template="vm",
        gpu_type="CPU",
        cores=4,
        ram=16,
        storage_gb=100,
        status="Paused",
        region="india-noida-01",
        is_spot=True,
    )
    unavailable_meta = {
        "server_meta": [],
        "cpu_meta": {
            "combinations": [
                {
                    "vcpus": 4,
                    "ram_gb": 16,
                    "price": 0.1,
                    "spot_price": 0.04,
                    "available": True,
                    "regions": {"india-noida-01": True},
                    "spot_available": False,
                    "spot_regions": {"india-noida-01": False},
                }
            ]
        },
    }
    transport = MagicMock()
    transport.request.return_value = unavailable_meta
    with (
        patch("jarvislabs.instances._get_instance", return_value=paused_spot_cpu),
        pytest.raises(ValidationError, match="Spot CPU VM size 4 vCPU / 16GB RAM is not available"),
    ):
        _make_instances(transport).resume(720)


def test_cli_resume_passes_is_spot_none_by_default_and_true_when_explicit():
    fake_inst = Instance(
        machine_id=730,
        template="vm",
        gpu_type="H100",
        num_gpus=1,
        storage_gb=100,
        status="Running",
        region="india-noida-01",
        is_spot=True,
    )
    mock_client = MagicMock()
    mock_client.instances.resume.return_value = fake_inst
    mock_client.account.currency.return_value = "USD"

    with patch("jarvislabs.cli.instance.get_client", return_value=mock_client):
        res_default = runner.invoke(app, ["resume", "730", "--yes"])
        assert res_default.exit_code == 0, res_default.output
        assert mock_client.instances.resume.call_args.kwargs["is_spot"] is None

        res_explicit = runner.invoke(app, ["resume", "730", "--spot", "--yes"])
        assert res_explicit.exit_code == 0, res_explicit.output
        assert mock_client.instances.resume.call_args.kwargs["is_spot"] is True


def test_cli_create_spot_vm_json_output_stays_valid_json():
    fake_inst = Instance(
        machine_id=740,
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
    mock_client.account.currency.return_value = "USD"

    with patch("jarvislabs.cli.instance.get_client", return_value=mock_client):
        res = runner.invoke(app, ["create", "--vm", "--gpu", "H100", "--spot", "--yes", "--json"])
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.output)
        assert parsed["machine_id"] == 740
        assert parsed["is_spot"] is True


@pytest.mark.parametrize("direct", [True, False])
def test_cpu_vm_resume_preserves_spot_by_default(direct):
    vm = Instance(
        machine_id=42,
        template="vm",
        gpu_type="CPU",
        cores=4,
        ram=16,
        status="Paused",
        is_spot=True,
        region=_SERVER_META["server_meta"][0]["region"],
    )
    transport = MagicMock()
    transport.request.side_effect = [_SERVER_META, _SSH_KEYS, {"machine_id": 43}]
    instances = _make_instances(transport)
    options = {"machine_id": 42, "storage": None, "name": None, "vcpus": None, "ram": None}
    with (
        patch("jarvislabs.instances._get_instance", return_value=vm),
        patch("jarvislabs.instances._poll_until_running"),
    ):
        if direct:
            instances.resume_cpu_vm(vm, **options)
        else:
            instances.resume(42)

    post = transport.request.call_args
    assert post.args == ("POST", "templates/vm/cpu/resume")
    assert post.kwargs["json"]["is_spot"] is True
    with pytest.raises(ValidationError, match="can only resume as Spot"):
        instances.resume_cpu_vm(vm, **options, is_spot=False)


@pytest.mark.parametrize(
    ("template", "gpu", "advice"), [("pytorch", "L4", "/home"), ("vm", "CPU", "save your work"), ("vm", "L4", "NVMe")]
)
def test_preemption_storage_advice(template, gpu, advice, capsys, monkeypatch):
    monkeypatch.setattr(render.state, "json_output", False)
    inst = Instance(machine_id=42, template=template, gpu_type=gpu, status="Preempting", is_spot=True)
    render.instance_detail(inst)
    warning = capsys.readouterr().err
    assert advice.lower() in warning.lower()
    assert ("NVMe" in warning) == (template == "vm" and gpu != "CPU")
    assert ("Spot container" in warning) == (template != "vm")


@pytest.mark.parametrize("args", [["create", "--vm", "--gpu", "L4", "--spot"], ["resume", "42"]])
@pytest.mark.parametrize("as_json", [False, True])
def test_preempting_launch_does_not_report_success(args, as_json):
    inst = Instance(machine_id=43, template="vm", gpu_type="L4", status="Preempting", is_spot=True)
    client = MagicMock()
    client.instances.create.return_value = client.instances.resume.return_value = inst
    client.account.currency.return_value = "USD"
    with patch("jarvislabs.cli.instance.get_client", return_value=client):
        res = runner.invoke(app, [*args, "--yes"] + (["--json"] if as_json else []))
    assert res.exit_code == 1
    assert "is Running" not in res.output
    assert "Preempting" in res.output
    if as_json:
        data = json.loads(res.stdout)
        assert data["machine_id"] == 43
        assert data["status"] == "Preempting"
        assert "Preempting" in data["error"]


@pytest.mark.parametrize("price", [None, 0.0])
@pytest.mark.parametrize("region", [None, "IN2"])
def test_missing_vm_spot_price_suggests_on_demand(price, region):
    vm = dict(_SERVER_META["server_meta"][0], spot_price=price, spot_num_free_devices=0)
    gpu = ServerMetaGPU(**vm)
    assert gpu.model_dump()["spot_price"] is None
    assert render._spot_cell(gpu, "₹", empty="—") == "—"

    transport = MagicMock()
    transport.request.return_value = {"server_meta": [vm, dict(vm, workload_type="container", spot_price=1.0)]}
    with pytest.raises(ValidationError, match=r"Spot is not available.*on-demand"):
        _make_instances(transport).create(template="vm", gpu_type="H100", is_spot=True, region=region)
