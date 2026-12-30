"""SDK and CLI tests for security groups."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from jarvislabs import instances
from jarvislabs.cli import ib_cluster, instance, security_group
from jarvislabs.cli.app import app
from jarvislabs.constants import CHENNAI_REGION, INDIA_NOIDA_REGION, REGION_URLS
from jarvislabs.exceptions import NotFoundError, ValidationError
from jarvislabs.models import SecurityGroup
from jarvislabs.security_groups import ANYWHERE, SecurityGroups


def _rule(direction, protocol, port=None, cidr=None, description=None, id=None):
    return {
        "id": id,
        "direction": direction,
        "protocol": protocol,
        "port_min": port,
        "port_max": port,
        "remote_cidr": cidr,
        "description": description,
    }


SSH = _rule("ingress", "tcp", 22, ANYWHERE, "SSH from anywhere", id=1)
PING = _rule("ingress", "icmp", None, ANYWHERE, "Ping from anywhere", id=2)
OUTBOUND = _rule("egress", "any", description="Allow all outbound", id=3)


class FakeBackend:
    """In-memory fake transport for security group rule updates."""

    def __init__(self, *rules, sg_id=f"default-{INDIA_NOIDA_REGION}", region=INDIA_NOIDA_REGION, is_default=True):
        self.group = {"sg_id": sg_id, "name": "IN2 DEFAULT SG", "region": region, "status": "active"}
        self.group |= {"is_default": is_default, "attached_count": 2, "rules": list(rules or (SSH, PING, OUTBOUND))}
        self.puts = []

    def request(self, method, path, *, json=None, base_url=None):
        if method == "GET":
            return [self.group]
        self.puts.append((path, json["rules"], base_url))
        self.group = {**self.group, "sg_id": "sg_1", "rules": json["rules"]}
        return {**self.group, "attached_count": 0}


def _without_id(rule):
    return {k: v for k, v in rule.items() if k != "id"}


def test_add_rule_keeps_existing_rules_and_uses_the_groups_region():
    backend = FakeBackend(sg_id="sg_9", region=CHENNAI_REGION)

    group = SecurityGroups(backend).add_rule("sg_9", protocol="TCP", port="8000-8100", cidr="203.0.113.7")

    path, rules, base_url = backend.puts[0]
    assert path == "security-groups/sg_9/rules"
    assert base_url == REGION_URLS[CHENNAI_REGION]
    assert rules[:3] == [_without_id(r) for r in (SSH, PING, OUTBOUND)]
    assert rules[3] == {
        "direction": "ingress",
        "protocol": "tcp",
        "port_min": 8000,
        "port_max": 8100,
        "remote_cidr": "203.0.113.7/32",
        "description": None,
    }
    assert group.attached_count == 2


def test_default_group_id_still_works_after_the_first_edit_changes_it():
    backend = FakeBackend()
    groups = SecurityGroups(backend)
    default_id = f"default-{INDIA_NOIDA_REGION}"

    groups.add_rule(default_id, protocol="tcp", port="22", cidr="203.0.113.7")
    group = groups.remove_rule(default_id, protocol="tcp", port="22", cidr=ANYWHERE)

    assert group.sg_id == "sg_1"
    assert [(r.protocol, r.remote_cidr) for r in group.rules if r.direction == "ingress"] == [
        ("icmp", ANYWHERE),
        ("tcp", "203.0.113.7/32"),
    ]


def test_another_groups_default_id_does_not_match():
    with pytest.raises(NotFoundError):
        SecurityGroups(FakeBackend(is_default=False, sg_id="sg_9")).get(f"default-{INDIA_NOIDA_REGION}")


def test_add_duplicate_rule_is_refused():
    backend = FakeBackend({**SSH, "port_max": None, "remote_cidr": None})

    with pytest.raises(ValidationError, match="already"):
        SecurityGroups(backend).add_rule(backend.group["sg_id"], protocol="tcp", port="22", cidr=ANYWHERE)
    assert backend.puts == []


def test_remove_rule_needs_an_exact_match():
    backend = FakeBackend()

    with pytest.raises(NotFoundError, match="No matching rule"):
        SecurityGroups(backend).remove_rule(backend.group["sg_id"], protocol="tcp", port="80", cidr=ANYWHERE)
    assert backend.puts == []


def test_last_inbound_rule_of_a_custom_group_can_be_removed():
    backend = FakeBackend(SSH, OUTBOUND, is_default=False, sg_id="sg_9")

    SecurityGroups(backend).remove_rule("sg_9", protocol="tcp", port="22", cidr=ANYWHERE)

    assert backend.puts[0][1] == [_without_id(OUTBOUND)]


def test_last_outbound_rule_can_be_removed():
    backend = FakeBackend()

    SecurityGroups(backend).remove_rule(backend.group["sg_id"], protocol="any", cidr=ANYWHERE, direction="egress")

    assert backend.puts[0][1] == [_without_id(SSH), _without_id(PING)]


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"protocol": "icmp", "port": "8", "cidr": ANYWHERE}, "port needs protocol"),
        ({"protocol": "tcp", "port": "ssh", "cidr": ANYWHERE}, "Invalid port"),
        ({"protocol": "tcp", "port": "22-", "cidr": ANYWHERE}, "Invalid port"),
        ({"protocol": "tcp", "port": "22", "cidr": "my-ip"}, "Invalid address"),
        ({"protocol": "tcp", "port": "22", "cidr": "::1"}, "Invalid address"),
        ({"protocol": "tcp", "port": "22", "cidr": ANYWHERE, "direction": "outbound"}, "Invalid direction"),
    ],
)
def test_bad_rule_is_refused_before_any_request(mock_transport, rule, message):
    with pytest.raises(ValidationError, match=message):
        SecurityGroups(mock_transport).add_rule("sg_1", **rule)
    mock_transport.request.assert_not_called()


def test_add_duplicate_rule_ignores_direction_case():
    backend = FakeBackend(SSH)

    with pytest.raises(ValidationError, match="already"):
        SecurityGroups(backend).add_rule(
            backend.group["sg_id"], protocol="tcp", port="22", cidr=ANYWHERE, direction="INGRESS"
        )
    assert backend.puts == []


# ── CLI ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def backend(monkeypatch):
    backend = FakeBackend()
    client = MagicMock(security_groups=SecurityGroups(backend))
    monkeypatch.setattr(security_group, "get_client", lambda: client)
    return backend


def _run(*args):
    return CliRunner().invoke(app, ["security-group", *args])


def test_cli_get_shows_rules(backend):
    result = _run("get", f"default-{INDIA_NOIDA_REGION}")

    assert result.exit_code == 0
    for expected in ("IN2", "inbound", "outbound", "22", "SSH from anywhere"):
        assert expected in result.stdout


def test_cli_add_outbound_rule(backend):
    sg_id = backend.group["sg_id"]
    result = _run("add-rule", sg_id, "--outbound", "--protocol", "tcp", "--port", "443", "--cidr", ANYWHERE, "--yes")

    assert result.exit_code == 0
    assert backend.puts[0][1][-1]["direction"] == "egress"


def test_cli_declined_prompt_changes_nothing(backend, monkeypatch):
    prompts = []
    monkeypatch.setattr(security_group.render, "confirm", lambda msg, *, skip: prompts.append(msg) or False)

    _run("remove-rule", backend.group["sg_id"], "--protocol", "tcp", "--port", "22", "--cidr", ANYWHERE)

    assert prompts == [f"Remove inbound tcp port 22 from 0.0.0.0/0 rule from {backend.group['sg_id']}?"]
    assert backend.puts == []


@pytest.mark.parametrize(
    ("args", "expected_warning"),
    [
        (["--protocol", "tcp", "--port", "22", "--cidr", ANYWHERE], "last inbound rule"),
        (["--outbound", "--protocol", "any", "--cidr", ANYWHERE], "last outbound rule"),
    ],
)
def test_cli_remove_last_rule_warns_before_confirm(monkeypatch, args, expected_warning):
    backend = FakeBackend(SSH, OUTBOUND, is_default=False, sg_id="sg_9")
    warnings = []
    monkeypatch.setattr(security_group, "get_client", lambda: MagicMock(security_groups=SecurityGroups(backend)))
    monkeypatch.setattr(security_group.render, "warning", warnings.append)
    monkeypatch.setattr(security_group.render, "confirm", lambda msg, *, skip: False)

    _run("remove-rule", "sg_9", *args)

    assert expected_warning in warnings[0]
    assert backend.puts == []


def test_cli_add_first_inbound_rule_on_attached_group_warns_before_confirm(monkeypatch):
    backend = FakeBackend(OUTBOUND, is_default=False, sg_id="sg_9")
    warnings = []
    monkeypatch.setattr(security_group, "get_client", lambda: MagicMock(security_groups=SecurityGroups(backend)))
    monkeypatch.setattr(security_group.render, "warning", warnings.append)
    monkeypatch.setattr(security_group.render, "confirm", lambda msg, *, skip: False)

    _run("add-rule", "sg_9", "--protocol", "tcp", "--port", "443", "--cidr", ANYWHERE)

    assert "first inbound rule blocks all other inbound traffic" in warnings[0]
    assert backend.puts == []


# ── Create and delete ────────────────────────────────────────────────────────


def test_create_sends_name_and_region_to_that_region(mock_transport):
    mock_transport.request.return_value = {
        "sg_id": "sg_2",
        "name": "web",
        "region": CHENNAI_REGION,
        "rules": [OUTBOUND],
    }

    group = SecurityGroups(mock_transport).create(name="web", region="in1")

    mock_transport.request.assert_called_once_with(
        "POST",
        "security-groups/create",
        json={"name": "web", "region": CHENNAI_REGION},
        base_url=REGION_URLS[CHENNAI_REGION],
    )
    assert group.sg_id == "sg_2"


def test_create_refuses_unknown_region_before_any_request(mock_transport):
    with pytest.raises(ValidationError):
        SecurityGroups(mock_transport).create(name="web", region="IN9")
    mock_transport.request.assert_not_called()


def test_delete_uses_the_groups_region(mock_transport):
    group = {"sg_id": "sg_2", "name": "web", "region": CHENNAI_REGION}
    mock_transport.request.side_effect = [[group], {"success": True}]

    assert SecurityGroups(mock_transport).delete("sg_2")
    assert mock_transport.request.call_args.args == ("DELETE", "security-groups/sg_2")
    assert mock_transport.request.call_args.kwargs == {"base_url": REGION_URLS[CHENNAI_REGION]}


def test_cli_create_says_to_add_an_inbound_rule(monkeypatch):
    client = MagicMock()
    client.security_groups.create.return_value = SecurityGroup(sg_id="sg_2", name="web", region=CHENNAI_REGION)
    warnings = []
    monkeypatch.setattr(security_group, "get_client", lambda: client)
    monkeypatch.setattr(security_group.render, "warning", warnings.append)

    assert _run("create", "web", "--region", "IN1", "--yes").exit_code == 0
    assert "does not block any inbound traffic" in warnings[0]
    assert "add-rule sg_2" in warnings[1]


def test_cli_delete_warns_about_vms_and_can_be_declined(monkeypatch):
    client = MagicMock()
    client.security_groups.get.return_value = SecurityGroup(sg_id="sg_2", region=CHENNAI_REGION, attached_count=2)
    warnings = []
    monkeypatch.setattr(security_group, "get_client", lambda: client)
    monkeypatch.setattr(security_group.render, "warning", warnings.append)
    monkeypatch.setattr(security_group.render, "confirm", lambda msg, *, skip: False)

    _run("delete", "sg_2")

    assert "2 VM(s)" in warnings[0]
    client.security_groups.delete.assert_not_called()


# ── VMs in a group ───────────────────────────────────────────────────────────

OPEN = {"sg_id": "default", "name": "default", "region": CHENNAI_REGION, "rules": []}
WEB = {"sg_id": "sg_2", "name": "web", "region": CHENNAI_REGION, "rules": [SSH, OUTBOUND]}
ACCOUNT_KEYS = MagicMock(**{"list.return_value": [MagicMock(key_id="k1")]})
EGRESS_ONLY = {"sg_id": "sg_3", "name": "egress-only", "region": CHENNAI_REGION, "rules": [OUTBOUND]}


def test_attach_uses_the_groups_region(mock_transport):
    mock_transport.request.side_effect = [[WEB], {"success": True}]

    assert SecurityGroups(mock_transport).attach("sg_2", 42)
    assert mock_transport.request.call_args.args == ("POST", "security-groups/sg_2/attach")
    assert mock_transport.request.call_args.kwargs == {
        "json": {"machine_id": 42},
        "base_url": REGION_URLS[CHENNAI_REGION],
    }


def test_detach_names_the_group(mock_transport):
    mock_transport.request.side_effect = [{"enforced": True, "groups": [WEB]}, {"success": True}]

    assert SecurityGroups(mock_transport).detach("sg_2", 42)
    # Detach must target the specific group.
    assert mock_transport.request.call_args.kwargs["json"] == {"machine_id": 42, "sg_id": "sg_2"}


def _groups_of_vm(groups, template="vm"):
    """SecurityGroups for machine 42, on a backend that answers GETs only."""

    def request(method, path, **kwargs):
        assert method == "GET"
        if path == "users/fetch/42":
            return {"success": True, "instance": {"machine_id": 42, "template": template, "status": "Running"}}
        return {"enforced": True, "groups": groups}

    return SecurityGroups(MagicMock(request=request))


@pytest.mark.parametrize(("groups", "sg_id"), [([WEB], "sg_3"), ([OPEN], "default")])
def test_detach_refuses_a_group_the_vm_is_not_in(groups, sg_id):
    with pytest.raises(NotFoundError, match="not in security group"):
        _groups_of_vm(groups).detach(sg_id, 42)


def test_container_is_refused_instead_of_shown_as_open():
    with pytest.raises(ValidationError, match="VMs only"):
        _groups_of_vm([OPEN], template="pytorch").for_instance(42)


@pytest.mark.parametrize(("groups", "text"), [([WEB], "sg_2"), ([OPEN], "in no security group")])
def test_cli_instance(monkeypatch, groups, text):
    warnings = []
    monkeypatch.setattr(security_group, "get_client", lambda: MagicMock(security_groups=_groups_of_vm(groups)))
    monkeypatch.setattr(security_group.render, "warning", warnings.append)

    result = _run("instance", "42")

    assert result.exit_code == 0
    assert text in result.stdout + "".join(warnings)


@pytest.mark.parametrize(
    ("command", "groups", "text"),
    [
        ("detach", [WEB], "only security group"),
        ("detach", [WEB, EGRESS_ONLY], "remaining security groups have inbound rules"),
        ("attach", [OPEN], "blocks all other inbound traffic"),
        ("attach", [EGRESS_ONLY], "blocks all other inbound traffic"),
    ],
)
def test_cli_warns_before_the_vm_opens_or_closes(monkeypatch, command, groups, text):
    warnings = []
    monkeypatch.setattr(security_group, "get_client", lambda: MagicMock(security_groups=_groups_of_vm(groups)))
    monkeypatch.setattr(security_group.render, "warning", warnings.append)
    monkeypatch.setattr(security_group.render, "confirm", lambda msg, *, skip: False)

    _run(command, "sg_2", "42")

    assert text in warnings[0]


def test_cli_detach_wrong_group_does_not_warn_or_prompt(monkeypatch):
    warnings = []
    prompts = []
    monkeypatch.setattr(security_group, "get_client", lambda: MagicMock(security_groups=_groups_of_vm([WEB])))
    monkeypatch.setattr(security_group.render, "warning", warnings.append)
    monkeypatch.setattr(security_group.render, "confirm", lambda msg, *, skip: prompts.append(msg) or False)

    result = _run("detach", "sg_999", "42")

    assert result.exit_code != 0
    assert warnings == []
    assert prompts == []


# ── Choosing groups at launch ────────────────────────────────────────────────


@pytest.mark.parametrize(("flags", "sent"), [([], None), (["--security-group", "sg_2"], ["sg_2"])])
@pytest.mark.parametrize("kind", [["--gpu", "H200"], ["--cpu"]])
def test_cli_create_sends_groups_only_when_chosen(monkeypatch, kind, flags, sent):
    client = MagicMock()
    client.security_groups.get.return_value = SecurityGroup(sg_id="sg_2", region=CHENNAI_REGION)
    client.instances.resolve_cpu_vm_plan.return_value = (2, 8, CHENNAI_REGION)
    monkeypatch.setattr(instance, "get_client", lambda: client)
    monkeypatch.setattr(instance, "_show_launch_result", lambda *args: None)

    result = CliRunner().invoke(app, ["create", "--vm", *kind, *flags, "--yes"])

    assert result.exit_code == 0
    kwargs = client.instances.create.call_args.kwargs
    # [] would open the VM to all traffic
    assert kwargs["security_group_ids"] == sent
    if sent and "--gpu" in kind:
        assert kwargs["region"] == CHENNAI_REGION


@pytest.mark.parametrize("groups", [None, [], ["sg_2"]])
@pytest.mark.parametrize("cpu", [True, False])
def test_sdk_create_payload(mock_transport, monkeypatch, cpu, groups):
    mock_transport.request.side_effect = lambda method, path, **kw: (
        [WEB] if path == "security-groups/list" else {"machine_id": 42}
    )
    monkeypatch.setattr(instances, "choose_cpu_vm_plan", lambda *a, **k: (2, 8, CHENNAI_REGION))
    monkeypatch.setattr(instances, "_validate_create_region", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_poll_until_running", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_get_instance", lambda *a, **k: None)

    instances.Instances(mock_transport, ACCOUNT_KEYS).create(
        cpu=cpu, gpu_type=None if cpu else "H200", template="vm", region="IN1", security_group_ids=groups
    )

    payload = mock_transport.request.call_args.kwargs["json"]
    assert payload.get("security_group_ids") == groups
    assert ("security_group_ids" in payload) == (groups is not None)


@pytest.mark.parametrize("cpu", [True, False])
def test_sdk_create_infers_region_from_security_group(mock_transport, monkeypatch, cpu):
    mock_transport.request.side_effect = lambda method, path, **kw: (
        [WEB] if path == "security-groups/list" else {"machine_id": 42}
    )
    chosen_regions = []
    monkeypatch.setattr(
        instances,
        "choose_cpu_vm_plan",
        lambda *a, region=None, **k: chosen_regions.append(region) or (2, 8, region),
    )
    monkeypatch.setattr(instances, "_validate_create_region", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_poll_until_running", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_get_instance", lambda *a, **k: None)

    instances.Instances(mock_transport, ACCOUNT_KEYS).create(
        cpu=cpu, gpu_type=None if cpu else "H200", template="vm", security_group_ids=["sg_2"]
    )

    assert mock_transport.request.call_args.kwargs["base_url"] == REGION_URLS[CHENNAI_REGION]
    assert mock_transport.request.call_args.kwargs["json"]["region"] == CHENNAI_REGION
    if cpu:
        assert chosen_regions == [CHENNAI_REGION]


def test_sdk_create_rejects_mismatched_security_group_region(mock_transport):
    mock_transport.request.return_value = [WEB]

    with pytest.raises(ValidationError, match="same region"):
        instances.Instances(mock_transport, ACCOUNT_KEYS).create(
            gpu_type="H200", template="vm", region="IN2", security_group_ids=["sg_2"]
        )


def test_groups_are_refused_for_containers():
    result = CliRunner().invoke(app, ["create", "--gpu", "H200", "--security-group", "sg_2", "--yes"])
    assert result.exit_code == 1
    with pytest.raises(ValidationError, match="only supported for VM"):
        instances.Instances(MagicMock(), MagicMock()).create(gpu_type="H200", security_group_ids=["sg_2"])


@pytest.mark.parametrize(("flags", "sent"), [([], None), (["--security-group", "sg_2"], ["sg_2"])])
def test_cli_ib_add_nodes_sends_groups_only_when_chosen(monkeypatch, flags, sent):
    client = MagicMock()
    monkeypatch.setattr(ib_cluster, "get_client", lambda: client)
    monkeypatch.setattr(ib_cluster.render, "print_json", lambda data: None)

    result = CliRunner().invoke(app, ["ib-cluster", "add-nodes", "c1", *flags, "--detach", "--yes", "--json"])

    assert result.exit_code == 0
    assert client.ib_clusters.add_nodes.call_args.kwargs["security_group_ids"] == sent


def test_vm_of_someone_else_is_explained(mock_transport):
    mock_transport.request.side_effect = NotFoundError("Instance not found")

    with pytest.raises(NotFoundError, match="Only its owner"):
        SecurityGroups(mock_transport).for_instance(42)
