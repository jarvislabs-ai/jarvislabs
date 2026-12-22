"""CLI and rendering tests for `jl ib-cluster` commands."""

from __future__ import annotations

from contextlib import nullcontext
from io import StringIO
from unittest.mock import MagicMock

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from jarvislabs.cli import ib_cluster, render, state
from jarvislabs.cli.app import app
from jarvislabs.exceptions import APIError
from jarvislabs.models import (
    FabricCapacity,
    IBCluster,
    IBClusterAddNodesResult,
    IBClusterDetail,
    IBClusterLaunchedNode,
    IBClusterNode,
    IBClusterNodesQuote,
    IBFabric,
    IBFabricInfo,
    IBFabricNode,
    IBHostfileEntry,
)

# ── Helpers ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_cli_state():
    state.json_output = False
    state.yes = False
    yield
    state.json_output = False
    state.yes = False


def _capture_confirm(monkeypatch):
    captured: dict[str, str] = {}

    def fake_confirm(msg: str, *, skip: bool = False) -> bool:
        captured["msg"] = msg
        return False

    monkeypatch.setattr(ib_cluster.render, "confirm", fake_confirm)
    return captured


def _die_capture(monkeypatch):
    def fake_die(msg: str, code: int = 1):
        raise RuntimeError(msg)

    monkeypatch.setattr(ib_cluster.render, "die", fake_die)


def _capture_render(fn, *args, **kwargs) -> str:
    buf = StringIO()
    old_stdout = render.stdout_console
    old_stderr = render.console
    render.stdout_console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    render.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    try:
        fn(*args, **kwargs)
    finally:
        render.stdout_console = old_stdout
        render.console = old_stderr
    return buf.getvalue()


def _sample_detail(
    *,
    with_nodes: bool = True,
    node_status: str = "Running",
    hostfile: list[IBHostfileEntry] | None = None,
) -> IBClusterDetail:
    nodes = (
        [
            IBClusterNode(
                machine_id=25048,
                name="train1-node-1",
                status=node_status,
                gpu_type="H200",
                num_gpus=8,
                private_ip="10.101.0.11",
                public_ip="203.0.113.10",
                ssh="ssh ubuntu@203.0.113.10",
            )
        ]
        if with_nodes
        else []
    )
    hf = [IBHostfileEntry(ip="10.101.0.11", slots=8)] if (with_nodes and hostfile is None) else hostfile
    return IBClusterDetail(
        cluster_id="cluster-aaaa1111",
        name="train1",
        region="india-noida-01",
        fabric="fabric-1",
        fs_id=7,
        vpc_id="vpc-1111",
        status="active",
        nodes=nodes,
        node_count=len(nodes),
        ib_fabric=IBFabric(
            cluster_id="cluster-aaaa1111",
            region="india-noida-01",
            ib_enabled=True,
            fabric=IBFabricInfo(
                name="fabric-1",
                rails_up=8 if (with_nodes and node_status == "Running") else 0,
                rails_total=8 if with_nodes else 0,
                state="active" if (with_nodes and node_status == "Running") else "paused",
                rate_gbps=400 if with_nodes else 0,
            ),
            nodes=[
                IBFabricNode(
                    machine_id=25048,
                    name="train1-node-1",
                    status=node_status,
                    bootstrap_ip="10.101.0.11",
                    rails_up=8 if node_status == "Running" else 0,
                )
            ]
            if with_nodes
            else [],
            nccl_env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_NET_GDR_LEVEL": "SYS"},
            hostfile=hf,
        ),
    )


# ── CLI wiring smoke tests ───────────────────────────────────────────────────


def test_ib_cluster_help_lists_all_subcommands():
    runner = CliRunner()
    result = runner.invoke(app, ["ib-cluster", "--help"])

    assert result.exit_code == 0
    for cmd in ("fabrics", "list", "get", "hostfile", "create", "quote", "add-nodes", "remove-node", "delete"):
        assert cmd in result.output


@pytest.mark.parametrize("subcmd", ["get", "hostfile", "quote", "add-nodes", "remove-node", "delete"])
def test_cluster_id_commands_do_not_expose_region_option(subcmd):
    runner = CliRunner()
    result = runner.invoke(app, ["ib-cluster", subcmd, "--help"])

    assert result.exit_code == 0
    assert "--region" not in result.output


# ── Create / Delete / Remove Node prompts & validation ───────────────────────


def test_create_validates_before_prompting(monkeypatch):
    _die_capture(monkeypatch)
    confirm_called = False

    def fake_confirm(*args, **kwargs):
        nonlocal confirm_called
        confirm_called = True
        return False

    monkeypatch.setattr(ib_cluster.render, "confirm", fake_confirm)

    with pytest.raises(RuntimeError, match="unsupported characters"):
        ib_cluster.ib_cluster_create(name="train.1", region="IN2", fabric="fabric-1")
    with pytest.raises(RuntimeError, match="Unknown region"):
        ib_cluster.ib_cluster_create(name="train1", region="XX9", fabric="fabric-1")
    with pytest.raises(RuntimeError, match="requires a fabric"):
        ib_cluster.ib_cluster_create(name="train1", region="IN2", fabric="   ")
    assert confirm_called is False


@pytest.mark.parametrize("region", ["IN2", "IN3"])
def test_create_prompt_includes_region_fabric_and_fs(monkeypatch, region):
    captured = _capture_confirm(monkeypatch)

    with pytest.raises(typer.Exit):
        ib_cluster.ib_cluster_create(name="train1", region=region.lower(), fabric="fabric-1", fs_id=7)

    assert captured["msg"] == f"Create IB cluster (name='train1', region={region}, fabric=fabric-1, fs_id=7)?"


def test_create_json_passes_arguments_to_sdk(monkeypatch):
    captured: dict = {}
    mock_client = MagicMock()
    mock_client.ib_clusters.create.return_value = IBCluster(
        cluster_id="cluster-aaaa1111", name="train1", region="india-noida-01", fabric="fabric-1", fs_id=7
    )
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "confirm", lambda *args, **kwargs: True)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: captured.update({"data": data}))

    ib_cluster.ib_cluster_create(name="train1", region="IN2", fabric="fabric-1", fs_id=7, yes=True, json_output=True)

    mock_client.ib_clusters.create.assert_called_once_with(name="train1", region="IN2", fabric="fabric-1", fs_id=7)
    assert captured["data"].cluster_id == "cluster-aaaa1111"


def test_remove_node_prompt_and_honest_removal_output(monkeypatch):
    captured = _capture_confirm(monkeypatch)

    with pytest.raises(typer.Exit):
        ib_cluster.ib_cluster_remove_node(cluster_id="cluster-aaaa1111", machine_id=25048)

    assert "25048" in captured["msg"]
    assert "cluster-aaaa1111" in captured["msg"]

    mock_client = MagicMock()
    json_out: dict = {}
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "confirm", lambda *args, **kwargs: True)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: json_out.update(data))

    ib_cluster.ib_cluster_remove_node(cluster_id="cluster-aaaa1111", machine_id=25048, yes=True, json_output=True)

    assert json_out == {
        "success": True,
        "cluster_id": "cluster-aaaa1111",
        "machine_id": 25048,
        "status": "destroying",
    }


def test_remove_node_human_message_tells_user_to_wait_before_delete(monkeypatch):
    mock_client = MagicMock()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "confirm", lambda *args, **kwargs: True)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())

    out = _capture_render(ib_cluster.ib_cluster_remove_node, "cluster-aaaa1111", 25048, True, False)

    assert "Removal started for node 25048" in out
    assert "shows 0 nodes before deleting" in out


def test_delete_prompt(monkeypatch):
    captured = _capture_confirm(monkeypatch)

    with pytest.raises(typer.Exit):
        ib_cluster.ib_cluster_delete(cluster_id="cluster-aaaa1111")

    assert "Delete IB cluster cluster-aaaa1111?" in captured["msg"]


# ── Quote & Add nodes ────────────────────────────────────────────────────────


def test_quote_displays_resolved_gpu_type(monkeypatch):
    mock_client = MagicMock()
    mock_client.ib_clusters.quote_nodes.return_value = IBClusterNodesQuote(
        count=2, billing="hourly", currency="USD", per_node=30.4, total=60.8, gpu_type="H200"
    )
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())

    out = _capture_render(ib_cluster.ib_cluster_quote, "cluster-aaaa1111", 2)

    assert "2x H200" in out


def test_add_nodes_prompt_includes_region_and_live_quote(monkeypatch):
    captured = _capture_confirm(monkeypatch)
    mock_client = MagicMock()
    mock_client.ib_clusters.get.return_value = _sample_detail(with_nodes=False)
    mock_client.ib_clusters.resolve_node_gpu_type.return_value = "H200"
    mock_client.ib_clusters.quote_nodes.return_value = IBClusterNodesQuote(
        count=2, billing="hourly", currency="USD", per_node=30.4, total=60.8, gpu_type="H200"
    )
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())

    with pytest.raises(typer.Exit):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=2, storage=600)

    assert "Add 2 H200 nodes to IB cluster 'train1'" in captured["msg"]
    assert "region=IN2" in captured["msg"]
    assert "storage=600GB/node" in captured["msg"]
    assert "$60.80/hr ($30.40/node)" in captured["msg"]
    mock_client.ib_clusters.add_nodes.assert_not_called()


def test_add_nodes_json_without_yes_fails_fast(monkeypatch):
    _die_capture(monkeypatch)
    mock_client = MagicMock()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)

    with pytest.raises(RuntimeError, match="--json requires --yes"):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=2, json_output=True)

    mock_client.ib_clusters.get.assert_not_called()
    mock_client.ib_clusters.quote_nodes.assert_not_called()


def test_add_nodes_yes_detach_skips_quote_and_wait(monkeypatch):
    captured: dict = {}
    mock_client = MagicMock()
    launched = IBClusterAddNodesResult(
        cluster_id="cluster-aaaa1111",
        machine_id=25048,
        name="train1-node-1",
        num_gpus=8,
        count=2,
        region="india-noida-01",
        nodes=[
            IBClusterLaunchedNode(machine_id=25048, name="train1-node-1"),
            IBClusterLaunchedNode(machine_id=25049, name="train1-node-2"),
        ],
    )
    mock_client.ib_clusters.add_nodes.return_value = launched
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: captured.update({"data": data}))

    ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=2, detach=True, yes=True, json_output=True)

    mock_client.ib_clusters.quote_nodes.assert_not_called()
    mock_client.ib_clusters.wait_for_nodes.assert_not_called()
    assert captured["data"] == launched


def test_add_nodes_waited_json_includes_launched_nodes(monkeypatch):
    captured: dict = {}
    mock_client = MagicMock()
    launched = IBClusterAddNodesResult(
        cluster_id="cluster-aaaa1111",
        machine_id=25048,
        name="train1-node-1",
        num_gpus=8,
        count=1,
        region="india-noida-01",
        nodes=[IBClusterLaunchedNode(machine_id=25048, name="train1-node-1")],
    )
    detail = _sample_detail()
    mock_client.ib_clusters.add_nodes.return_value = launched
    mock_client.ib_clusters.wait_for_nodes.return_value = detail
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: captured.update({"data": data}))

    ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=1, yes=True, json_output=True)

    mock_client.ib_clusters.wait_for_nodes.assert_called_once_with("cluster-aaaa1111", [25048])
    assert captured["data"]["cluster_id"] == "cluster-aaaa1111"
    assert [n.machine_id for n in captured["data"]["launched_nodes"]] == [25048]


def test_add_nodes_wait_failure_preserves_reserved_nodes_in_json(monkeypatch):
    captured: dict = {}
    mock_client = MagicMock()
    launched = IBClusterAddNodesResult(
        cluster_id="cluster-aaaa1111",
        machine_id=25048,
        name="train1-node-1",
        num_gpus=8,
        count=2,
        region="india-noida-01",
        nodes=[
            IBClusterLaunchedNode(machine_id=25048, name="train1-node-1"),
            IBClusterLaunchedNode(machine_id=25049, name="train1-node-2"),
        ],
    )
    mock_client.ib_clusters.add_nodes.return_value = launched
    mock_client.ib_clusters.wait_for_nodes.side_effect = APIError(502, "bad gateway")
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: captured.update({"data": data}))

    with pytest.raises(SystemExit) as exc:
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=2, yes=True, json_output=True)

    assert exc.value.code == 1
    assert captured["data"]["reserved"] is True
    assert captured["data"]["cluster_id"] == "cluster-aaaa1111"
    assert captured["data"]["region"] == "IN2"
    assert [n.machine_id for n in captured["data"]["launched_nodes"]] == [25048, 25049]
    assert "bad gateway" in captured["data"]["error"]


def test_add_nodes_ctrl_c_during_wait_returns_launched_json(monkeypatch):
    captured: dict = {}
    mock_client = MagicMock()
    launched = IBClusterAddNodesResult(
        cluster_id="cluster-aaaa1111",
        machine_id=25048,
        name="train1-node-1",
        num_gpus=8,
        count=1,
        region="india-noida-01",
        nodes=[IBClusterLaunchedNode(machine_id=25048, name="train1-node-1")],
    )
    mock_client.ib_clusters.add_nodes.return_value = launched
    mock_client.ib_clusters.wait_for_nodes.side_effect = KeyboardInterrupt()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: captured.update({"data": data}))

    with pytest.raises(typer.Exit):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=1, yes=True, json_output=True)

    assert captured["data"] == launched


def test_add_nodes_validates_flags(monkeypatch):
    _die_capture(monkeypatch)

    with pytest.raises(RuntimeError, match="between 1 and 16"):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=0, yes=True)
    with pytest.raises(RuntimeError, match="at least 500GB"):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=1, storage=100, yes=True)
    with pytest.raises(RuntimeError, match="when adding 1 node"):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=2, name="foo", yes=True)
    with pytest.raises(RuntimeError, match="unsupported characters"):
        ib_cluster.ib_cluster_add_nodes(cluster_id="cluster-aaaa1111", count=1, name="bad.name", yes=True)


# ── Hostfile command ─────────────────────────────────────────────────────────


def test_hostfile_prints_raw_lines(monkeypatch, capsys):
    mock_client = MagicMock()
    mock_client.ib_clusters.get.return_value = _sample_detail()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())

    ib_cluster.ib_cluster_hostfile("cluster-aaaa1111")

    captured = capsys.readouterr()
    assert captured.out == "10.101.0.11 slots=8\n"


def test_hostfile_warns_on_stderr_when_some_nodes_omitted(monkeypatch, capsys):
    detail = _sample_detail()
    detail.node_count = 2
    mock_client = MagicMock()
    mock_client.ib_clusters.get.return_value = detail
    warnings: list[str] = []
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "warning", lambda msg: warnings.append(msg))

    ib_cluster.ib_cluster_hostfile("cluster-aaaa1111")

    captured = capsys.readouterr()
    assert captured.out == "10.101.0.11 slots=8\n"
    assert len(warnings) == 1
    assert "1 of 2 node(s)" in warnings[0]


def test_hostfile_dies_when_no_running_ib_nodes(monkeypatch):
    _die_capture(monkeypatch)
    mock_client = MagicMock()
    mock_client.ib_clusters.get.return_value = _sample_detail(with_nodes=False)
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())

    with pytest.raises(RuntimeError, match="No running InfiniBand nodes"):
        ib_cluster.ib_cluster_hostfile("cluster-aaaa1111")


def test_hostfile_json_includes_nccl_env(monkeypatch):
    captured: dict = {}
    mock_client = MagicMock()
    mock_client.ib_clusters.get.return_value = _sample_detail()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: mock_client)
    monkeypatch.setattr(ib_cluster.render, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: captured.update({"data": data}))

    ib_cluster.ib_cluster_hostfile("cluster-aaaa1111", json_output=True)

    assert captured["data"]["cluster_id"] == "cluster-aaaa1111"
    assert captured["data"]["nccl_env"]["NCCL_SOCKET_IFNAME"] == "eth0"
    assert len(captured["data"]["hostfile"]) == 1


# ── Rendering ────────────────────────────────────────────────────────────────


def test_ib_fabrics_table_renders_regions_and_counts():
    fabrics = [
        FabricCapacity(fabric="fabric-1", available_nodes={"H200": 3}, region="india-noida-01"),
        FabricCapacity(fabric="fabric-2", available_nodes={"H100": 0}, region="india-noida-01"),
    ]

    out = _capture_render(render.ib_fabrics_table, fabrics)

    for expected in ("IN2", "fabric-1", "H200", "3", "fabric-2", "H100", "0"):
        assert expected in out


def test_ib_clusters_table_renders_full_id_and_name_at_80_columns():
    clusters = [
        IBCluster(
            cluster_id="cluster-67bdd60fa157ff6a",
            name="my [b]cluster",
            region="india-noida-01",
            fabric="fabric-1",
            vpc_id="vpc-1111",
            fs_id=7,
        )
    ]

    buf = StringIO()
    old_stdout = render.stdout_console
    render.stdout_console = Console(file=buf, force_terminal=False, color_system=None, width=80)
    try:
        render.ib_clusters_table(clusters)
    finally:
        render.stdout_console = old_stdout
    out = buf.getvalue()

    assert "cluster-67bdd60fa157ff6a" in out
    assert "my [b]cluster" in out
    assert "IN2" in out
    assert "fabric-1" in out
    assert "7" in out


def test_ib_cluster_detail_renders_nodes_rails_nccl_and_hostfile():
    out = _capture_render(render.ib_cluster_detail, _sample_detail())

    for expected in (
        "cluster-aaaa1111",
        "train1",
        "IN2",
        "fabric-1",
        "vpc-1111",
        "7 (/home/jl_fs)",
        "active",
        "8/8 rails up",
        "400 Gbps/rail",
        "25048",
        "train1-node-1",
        "8x H200",
        "10.101.0.11",
        "203.0.113.10",
        "Tip: SSH into any node",
        "export NCCL_SOCKET_IFNAME=eth0",
        "export NCCL_NET_GDR_LEVEL=SYS",
        "10.101.0.11 slots=8",
    ):
        assert expected in out


def test_ib_cluster_detail_empty_cluster_shows_no_nodes_instead_of_paused():
    out = _capture_render(render.ib_cluster_detail, _sample_detail(with_nodes=False))

    assert "— (no nodes)" in out
    assert "paused" not in out
    assert "jl ib-cluster add-nodes cluster-aaaa1111" in out
    assert "NCCL Environment" not in out


def test_ib_cluster_detail_paused_node_hides_public_ip_and_ssh_tip():
    out = _capture_render(render.ib_cluster_detail, _sample_detail(node_status="Paused", hostfile=[]))

    assert "10.101.0.11" in out
    assert "203.0.113.10" not in out
    assert "Tip: SSH into any node" not in out


def test_ib_cluster_detail_degraded_and_paused_hostfile_note():
    detail = _sample_detail(hostfile=[])
    assert detail.ib_fabric is not None
    assert detail.ib_fabric.fabric is not None
    detail.ib_fabric.fabric.state = "degraded"
    detail.ib_fabric.fabric.rails_up = 4

    out = _capture_render(render.ib_cluster_detail, detail)

    assert "degraded · 4/8 rails up" in out
    assert "Hostfile is available once at least one node is Running" in out


def test_ib_cluster_detail_disabled_ib_omits_nccl_and_hostfile():
    detail = _sample_detail()
    assert detail.ib_fabric is not None
    detail.ib_fabric.ib_enabled = False

    out = _capture_render(render.ib_cluster_detail, detail)

    assert "train1-node-1" in out
    assert "NCCL Environment" not in out
    assert "Hostfile" not in out


def test_ib_cluster_quote_rendering():
    quote = IBClusterNodesQuote(count=2, billing="hourly", currency="INR", per_node=2500.0, total=5000.0)

    out = _capture_render(render.ib_cluster_quote, "cluster-aaaa1111", quote, gpu_type="H200", storage=500)

    assert "2x H200" in out
    assert "500GB / node" in out
    assert "₹2500.00/hr" in out
    assert "₹5000.00/hr" in out
    assert render.format_cluster_quote(quote) == "₹5000.00/hr (₹2500.00/node)"
