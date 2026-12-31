"""Choosing an instance's SSH keys at creation: SDK payloads, prechecks, CLI flags and display."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from jarvislabs import instances
from jarvislabs.cli import ib_cluster, instance
from jarvislabs.cli.app import app
from jarvislabs.exceptions import NotFoundError, ValidationError
from jarvislabs.ib_clusters import IBClusters
from jarvislabs.models import Instance
from jarvislabs.ssh_keys import SSHKeys
from tests.test_cli_render import _capture_detail, _make_inst

# key_id is what the user passes; ssh_id is the number the backend takes.
KEYS = [{"ssh_key": "ssh-ed25519 AAA", "key_name": "laptop", "key_id": "k1", "ssh_id": 11}]


def _ssh_keys(keys):
    return SSHKeys(MagicMock(**{"request.return_value": keys}))


def _instances(mock_transport, monkeypatch, keys=KEYS):
    mock_transport.request.return_value = {"machine_id": 42}
    monkeypatch.setattr(instances, "choose_cpu_vm_plan", lambda *a, **k: (2, 8, "india-chennai-01"))
    monkeypatch.setattr(instances, "_validate_create_region", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_poll_until_running", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_get_instance", lambda *a, **k: None)
    return instances.Instances(mock_transport, _ssh_keys(keys))


@pytest.mark.parametrize(("key_ids", "sent"), [(None, None), (["k1"], [11])])
@pytest.mark.parametrize(
    "kind", [{"cpu": True, "template": "vm"}, {"gpu_type": "H200", "template": "vm"}, {"gpu_type": "H200"}]
)
def test_sdk_create_sends_chosen_keys_as_ssh_ids(mock_transport, monkeypatch, kind, key_ids, sent):
    _instances(mock_transport, monkeypatch).create(region="IN1", ssh_key_ids=key_ids, **kind)

    payload = mock_transport.request.call_args.kwargs["json"]
    assert payload.get("ssh_key_ids") == sent
    assert ("ssh_key_ids" in payload) == (sent is not None)


@pytest.mark.parametrize("kind", [{"cpu": True, "template": "vm"}, {"gpu_type": "H200"}])
def test_sdk_create_refuses_a_key_not_on_the_account(mock_transport, monkeypatch, kind):
    with pytest.raises(NotFoundError, match="SSH key k9 not found"):
        _instances(mock_transport, monkeypatch).create(region="IN1", ssh_key_ids=["k1", "k9"], **kind)

    mock_transport.request.assert_not_called()


def test_sdk_create_refuses_to_choose_keys_on_a_backend_without_ssh_ids(mock_transport, monkeypatch):
    old_backend_keys = [{k: v for k, v in KEYS[0].items() if k != "ssh_id"}]

    with pytest.raises(ValidationError, match="not supported by the server yet"):
        _instances(mock_transport, monkeypatch, keys=old_backend_keys).create(
            gpu_type="H200", region="IN1", ssh_key_ids=["k1"]
        )

    mock_transport.request.assert_not_called()


@pytest.mark.parametrize("cpu", [True, False])
@pytest.mark.parametrize(("keys", "key_ids"), [(KEYS, []), ([], None)])
def test_sdk_vm_needs_a_key(mock_transport, monkeypatch, cpu, keys, key_ids):
    with pytest.raises(ValidationError, match="require at least one SSH key"):
        _instances(mock_transport, monkeypatch, keys=keys).create(
            cpu=cpu, gpu_type=None if cpu else "H200", template="vm", region="IN1", ssh_key_ids=key_ids
        )


def test_sdk_container_can_have_no_keys(mock_transport, monkeypatch):
    sdk = _instances(mock_transport, monkeypatch, keys=[])

    sdk.create(gpu_type="H200", region="IN1", ssh_key_ids=[])

    assert mock_transport.request.call_args.kwargs["json"]["ssh_key_ids"] == []


@pytest.mark.parametrize(("key_ids", "sent"), [(None, None), (["k1"], [11])])
def test_sdk_ib_add_nodes_sends_chosen_keys_as_ssh_ids(mock_transport, monkeypatch, key_ids, sent):
    added = {"cluster_id": "c1", "machine_id": 42, "num_gpus": 8, "name": "n1", "count": 1}
    added["nodes"] = [{"machine_id": 42, "name": "n1"}]
    mock_transport.request.side_effect = lambda method, path, **kw: KEYS if path == "ssh/" else added
    monkeypatch.setattr(IBClusters, "_find_cluster", lambda *a: MagicMock(region="india-chennai-01"))
    monkeypatch.setattr(IBClusters, "resolve_node_gpu_type", lambda *a: "H200")

    IBClusters(mock_transport).add_nodes("c1", ssh_key_ids=key_ids)

    payload = mock_transport.request.call_args.kwargs["json"]
    assert payload.get("ssh_key_ids") == sent


@pytest.mark.parametrize(("flags", "sent"), [([], None), (["--ssh-key", "k1", "--ssh-key", "k2"], ["k1", "k2"])])
def test_cli_create_passes_chosen_keys(monkeypatch, flags, sent):
    client = MagicMock()
    monkeypatch.setattr(instance, "get_client", lambda: client)
    monkeypatch.setattr(instance, "_show_launch_result", lambda *args: None)

    result = CliRunner().invoke(app, ["create", "--gpu", "H200", *flags, "--yes"])

    assert result.exit_code == 0
    assert client.instances.create.call_args.kwargs["ssh_key_ids"] == sent


@pytest.mark.parametrize(("flags", "sent"), [([], None), (["--ssh-key", "k1"], ["k1"])])
def test_cli_ib_add_nodes_passes_chosen_keys(monkeypatch, flags, sent):
    client = MagicMock()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: client)
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: None)

    result = CliRunner().invoke(app, ["ib-cluster", "add-nodes", "c1", *flags, "--detach", "--yes", "--json"])

    assert result.exit_code == 0
    assert client.ib_clusters.add_nodes.call_args.kwargs["ssh_key_ids"] == sent


def test_instance_detail_shows_chosen_keys_and_marks_deleted_ones():
    inst = Instance(
        machine_id=1,
        template="vm",
        status="Running",
        ssh_keys=[{"ssh_id": 11, "key_name": "laptop"}, {"ssh_id": 12, "key_name": None}],
    )

    output = _capture_detail(inst)

    assert "laptop, (deleted key)" in output


def test_instance_detail_has_no_keys_row_for_an_older_instance():
    assert "SSH Keys" not in _capture_detail(_make_inst())
