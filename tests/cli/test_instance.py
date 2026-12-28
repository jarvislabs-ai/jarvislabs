"""The --fs, --remove-fs and --no-fs flags of jl create and jl resume, from the command line to the request body."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import click
import pytest
from typer.testing import CliRunner

from jarvislabs.cli import instance as cli_instance, state, update
from jarvislabs.cli.app import app
from jarvislabs.constants import LEGACY_MOUNT_PATH, VM_MOUNT_ROOT
from jarvislabs.instances import Instances
from jarvislabs.models import SSHKey
from jarvislabs.ssh_keys import SSHKeys

REGION = "india-noida-01"
_KEY = SSHKey(ssh_key="ssh-ed25519 AAA", key_name="test", key_id="k1")
runner = CliRunner()


class FakeApi:
    """The API as one paused instance, 10, sees it (None: fetching it fails); filesystems 7 to 10 exist in REGION."""

    def __init__(self, paused: dict | None) -> None:
        self.paused = paused
        self.posts: list[tuple[str, dict]] = []

    def request(self, method, path, **kwargs):
        if path == "filesystem/list":
            return [{"fs_id": fs_id, "region": REGION} for fs_id in (7, 8, 9, 10)]
        if path == "ssh/":
            return [_KEY.model_dump()]
        if path.startswith("users/fetch/"):
            assert self.paused is not None, "the instance was fetched"
            if path.endswith("/10"):
                instance = self.paused
            else:
                instance = {**self.paused, "machine_id": 11, "status": "Running"}
                if self.posts:
                    body = self.posts[-1][1]
                    if "filesystems" in body:
                        instance["filesystems"] = body["filesystems"]
                        instance["fs_id"] = None
                    elif body.get("fs_id") is not None:
                        instance["fs_id"] = body["fs_id"]
                        instance["filesystems"] = []
            return {"success": True, "instance": instance}
        self.posts.append((path, kwargs["json"]))
        return {"machine_id": 11}


def _paused(gpu_type="L4", template="vm", filesystems=(), cluster_id=None):
    return {
        "machine_id": 10,
        "template": template,
        "gpu_type": gpu_type,
        "num_gpus": 1,
        "status": "Paused",
        "region": REGION,
        "hdd": 100,
        "name": "vm",
        "fs_id": filesystems[0][0] if template != "vm" and filesystems else None,
        "filesystems": [{"fs_id": i, "mount_path": p} for i, p in filesystems],
        "cluster_id": cluster_id,
    }


VM_7_8 = _paused(filesystems=[(7, LEGACY_MOUNT_PATH), (8, f"{VM_MOUNT_ROOT}ckpt")])
CONTAINER_7 = _paused(template="pytorch", filesystems=[(7, LEGACY_MOUNT_PATH)])


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    state.json_output = False
    state.yes = False
    monkeypatch.setattr(update, "start_background_check", lambda: None)
    monkeypatch.setattr(update, "print_notice", lambda: None)
    try:
        with (
            patch("jarvislabs.instances._poll_until_running"),
            patch("jarvislabs.instances._validate_create_region"),
            patch("jarvislabs.instances.choose_cpu_vm_plan", return_value=(4, 16, REGION)),
        ):
            yield
    finally:
        state.json_output = False
        state.yes = False


def _run(monkeypatch, args, paused):
    """Run jl with args against FakeApi, declining any prompt; return the last body, the output and the prompts."""
    asked: list[str] = []
    monkeypatch.setattr(cli_instance.render, "confirm", lambda msg, skip=False: skip or asked.append(msg) or False)
    api = FakeApi(paused)
    client = MagicMock()
    client.instances = Instances(api, SSHKeys(api))
    monkeypatch.setattr(cli_instance, "get_client", lambda: client)
    result = runner.invoke(app, args)
    body = api.posts[-1][1] if api.posts else None
    return body, result.output + str(result.exception or ""), asked


def _jl(monkeypatch, args, paused=VM_7_8):
    """Run jl with args and --yes; return the last request body and the output."""
    body, out, _ = _run(monkeypatch, [*args, "--yes", "--json"], paused)
    return body, out


def _prompt(monkeypatch, args, paused=VM_7_8):
    """Run jl with args, decline the confirm prompt, and return its text."""
    _, out, asked = _run(monkeypatch, args, paused)
    assert asked, out
    return asked[0]


def _refused(monkeypatch, args, paused=VM_7_8):
    """Run jl with args; check it stopped before the prompt and sent nothing, and return the output."""
    body, out, asked = _run(monkeypatch, args, paused)
    assert (body, asked) == (None, []), out
    # Rich wraps long errors at the terminal width; join the lines back.
    return " ".join(out.split())


def _filesystems(body):
    return [(f["fs_id"], f["mount_path"]) for f in body["filesystems"]]


def test_vm_create_sends_each_filesystem_at_its_mount_path(monkeypatch):
    body, _ = _jl(monkeypatch, ["create", "--vm", "--gpu", "L4", "--region", "IN2", "--fs", "7", "--fs", "8:ckpt"])

    assert body == {
        "gpu_type": "L4",
        "num_gpus": 1,
        "hdd": 100,
        "region": REGION,
        "name": "Name me",
        "is_spot": False,
        "duration": "hour",
        "disk_type": "ssd",
        "http_ports": "",
        "script_id": None,
        "script_args": "",
        "fs_id": None,
        "arguments": "",
        "filesystems": [
            {"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}fs_7"},
            {"fs_id": 8, "mount_path": f"{VM_MOUNT_ROOT}ckpt"},
        ],
    }


def test_vm_create_allows_ubuntu_folder(monkeypatch):
    body, _ = _jl(monkeypatch, ["create", "--vm", "--gpu", "L4", "--region", "IN2", "--fs", "7:ubuntu"])

    assert _filesystems(body) == [(7, f"{VM_MOUNT_ROOT}ubuntu")]


def test_cpu_vm_create_takes_fs(monkeypatch):
    body, _ = _jl(monkeypatch, ["create", "--vm", "--cpu", "--fs", "7", "--fs", "8"])

    assert _filesystems(body) == [(7, f"{VM_MOUNT_ROOT}fs_7"), (8, f"{VM_MOUNT_ROOT}fs_8")]


def test_container_create_with_fs_sends_fs_id(monkeypatch):
    body, _ = _jl(monkeypatch, ["create", "--gpu", "L4", "--region", "IN2", "--fs", "7"])

    assert (body["fs_id"], "filesystems" in body) == (7, False)


def test_container_create_refuses_a_folder(monkeypatch):
    out = _refused(monkeypatch, ["create", "--gpu", "L4", "--fs", "7:data"])

    assert f"A container's filesystem is always at {LEGACY_MOUNT_PATH}." in out


def test_container_create_accepts_jl_fs_as_its_folder(monkeypatch):
    body, _ = _jl(monkeypatch, ["create", "--gpu", "L4", "--region", "IN2", "--fs", "7:jl_fs"])

    assert (body["fs_id"], "filesystems" in body) == (7, False)


@pytest.mark.parametrize(
    "args, message",
    [
        (["create", "--cpu", "--fs", "7:data"], "--cpu requires --vm."),
        (["create", "--vpc-id", "v1", "--gpu", "L4", "--fs", "7:data"], "--vpc-id requires --vm."),
    ],
    ids=["cpu", "vpc"],
)
def test_create_reports_a_missing_vm_before_the_filesystems(monkeypatch, args, message):
    out = _refused(monkeypatch, args)

    assert message in out


def test_container_create_refuses_a_second_filesystem(monkeypatch):
    out = _refused(monkeypatch, ["create", "--gpu", "L4", "--fs", "7", "--fs", "8"])

    assert "A container takes one filesystem." in out


@pytest.mark.parametrize(
    "args, expected",
    [
        (["create", "--vm", "--gpu", "L4", "--region", "IN2", "--fs-id", "7"], {"fs_id": 7, "filesystems": None}),
        (
            ["create", "--vm", "--cpu", "--fs-id", "7"],
            {"filesystems": [{"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}fs_7"}]},
        ),
        (["create", "--gpu", "L4", "--region", "IN2", "--fs-id", "7"], {"fs_id": 7, "filesystems": None}),
    ],
    ids=["gpu_vm", "cpu_vm", "container"],
)
def test_fs_id_on_create_attaches_the_filesystem(monkeypatch, args, expected):
    body, _ = _jl(monkeypatch, args)

    assert {k: body.get(k) for k in expected} == expected


@pytest.mark.parametrize(
    "paused, expected",
    [
        (VM_7_8, {"fs_id": 9, "filesystems": None}),
        (
            _paused("CPU", filesystems=[(7, LEGACY_MOUNT_PATH)]),
            {"filesystems": [{"fs_id": 9, "mount_path": f"{VM_MOUNT_ROOT}fs_9"}]},
        ),
        (CONTAINER_7, {"fs_id": 9, "filesystems": None}),
    ],
    ids=["gpu_vm", "cpu_vm", "container"],
)
def test_fs_id_on_resume_replaces_the_filesystems(monkeypatch, paused, expected):
    body, _ = _jl(monkeypatch, ["resume", "10", "--fs-id", "9"], paused)

    assert {k: body.get(k) for k in expected} == expected


def test_fs_id_on_a_vm_resume_shows_the_replace_in_the_prompt(monkeypatch):
    line = _prompt(monkeypatch, ["resume", "10", "--fs-id", "8"], _paused(filesystems=[(7, LEGACY_MOUNT_PATH)]))

    assert f"fs: 8 {LEGACY_MOUNT_PATH} (added), 7 {LEGACY_MOUNT_PATH} (removed)?" in line


@pytest.mark.parametrize("flags", [["--fs", "9"], ["--remove-fs", "7"], ["--no-fs"]], ids=["fs", "remove_fs", "no_fs"])
def test_fs_id_with_another_filesystem_flag_is_refused_on_resume(monkeypatch, flags):
    out = _refused(monkeypatch, ["resume", "10", "--fs-id", "8", *flags], paused=None)

    assert "--fs-id cannot be used with --fs, --remove-fs or --no-fs." in out


@pytest.mark.parametrize("vm", [["--vm"], []], ids=["vm", "container"])
def test_fs_id_with_fs_is_refused_on_create(monkeypatch, vm):
    out = _refused(monkeypatch, ["create", "--gpu", "L4", *vm, "--fs-id", "7", "--fs", "8"])

    assert "--fs-id cannot be used with --fs." in out


@pytest.mark.parametrize("command", ["create", "resume"])
def test_fs_id_is_hidden_from_help(command):
    # Rich colours the help under CI, splitting "--fs" into styled pieces.
    out = click.unstyle(runner.invoke(app, [command, "--help"]).output)

    assert ("--fs-id" in out, "--fs " in out) == (False, True)


def test_vm_resume_without_fs_flags_keeps_them(monkeypatch):
    body, _ = _jl(monkeypatch, ["resume", "10"])

    assert body == {
        "machine_id": 10,
        "gpu_type": "L4",
        "num_gpus": 1,
        "is_spot": False,
        "hdd": 100,
        "name": "vm",
        "duration": "hour",
        "script_id": None,
        "http_ports": "",
        "script_args": "",
        "arguments": "",
    }


@pytest.mark.parametrize(
    "flags, expected",
    [
        # 7 and 8 stay where they are; 9 gets /home/jl_filesystems/fs_9.
        (["--fs", "9"], [(7, LEGACY_MOUNT_PATH), (8, f"{VM_MOUNT_ROOT}ckpt"), (9, f"{VM_MOUNT_ROOT}fs_9")]),
        (["--fs", "9:data"], [(7, LEGACY_MOUNT_PATH), (8, f"{VM_MOUNT_ROOT}ckpt"), (9, f"{VM_MOUNT_ROOT}data")]),
        # 7 stays at /home/jl_fs while 9 mounts at /home/jl_filesystems/jl_fs without clashing.
        (["--fs", "9:jl_fs"], [(7, LEGACY_MOUNT_PATH), (8, f"{VM_MOUNT_ROOT}ckpt"), (9, f"{VM_MOUNT_ROOT}jl_fs")]),
        # 7 moves off /home/jl_fs to /home/jl_filesystems/jl_fs.
        (["--fs", "7:jl_fs"], [(7, f"{VM_MOUNT_ROOT}jl_fs"), (8, f"{VM_MOUNT_ROOT}ckpt")]),
        (["--fs", "7:data"], [(7, f"{VM_MOUNT_ROOT}data"), (8, f"{VM_MOUNT_ROOT}ckpt")]),
        (["--fs", "7"], [(7, LEGACY_MOUNT_PATH), (8, f"{VM_MOUNT_ROOT}ckpt")]),
        (["--remove-fs", "8"], [(7, LEGACY_MOUNT_PATH)]),
        (["--remove-fs", "7", "--remove-fs", "8"], []),
        (["--no-fs"], []),
        (["--no-fs", "--fs", "9"], [(9, f"{VM_MOUNT_ROOT}fs_9")]),
        # 8 was on the VM, so it keeps ckpt.
        (["--no-fs", "--fs", "8"], [(8, f"{VM_MOUNT_ROOT}ckpt")]),
        # 7 was on the VM at /home/jl_fs, so --no-fs --fs 7 preserves /home/jl_fs.
        (["--no-fs", "--fs", "7"], [(7, LEGACY_MOUNT_PATH)]),
        (
            ["--fs", "7:data", "--fs", "9"],
            [(7, f"{VM_MOUNT_ROOT}data"), (8, f"{VM_MOUNT_ROOT}ckpt"), (9, f"{VM_MOUNT_ROOT}fs_9")],
        ),
    ],
    ids=[
        "add",
        "add_at_folder",
        "add_jl_fs_alongside_legacy",
        "move_legacy_to_jl_fs",
        "move",
        "repeat_keeps",
        "remove",
        "remove_each",
        "no_fs",
        "no_fs_then_fs",
        "no_fs_then_known_fs",
        "no_fs_then_legacy_fs",
        "move_and_add",
    ],
)
def test_vm_resume_merges_the_flags_into_its_filesystems(monkeypatch, flags, expected):
    body, _ = _jl(monkeypatch, ["resume", "10", *flags])

    assert _filesystems(body) == expected


def test_vm_resume_keeps_a_filesystem_listed_only_as_fs_id(monkeypatch):
    paused = {**_paused(), "fs_id": 7, "filesystems": []}

    body, _ = _jl(monkeypatch, ["resume", "10", "--fs", "9"], paused)

    assert _filesystems(body) == [(7, LEGACY_MOUNT_PATH), (9, f"{VM_MOUNT_ROOT}fs_9")]


def test_cpu_vm_resume_takes_fs(monkeypatch):
    body, _ = _jl(
        monkeypatch,
        ["resume", "10", "--fs", "9"],
        paused=_paused("CPU", filesystems=[(7, LEGACY_MOUNT_PATH)]),
    )

    assert _filesystems(body) == [(7, LEGACY_MOUNT_PATH), (9, f"{VM_MOUNT_ROOT}fs_9")]


@pytest.mark.parametrize(
    "flags, message",
    [
        (
            ["--fs", "9", "--fs", "10"],
            "A VM can have up to 3 filesystems, and this would give it 4: 7, 8, 9 and 10. "
            "It has 7 and 8. Attach fewer, or detach some with --remove-fs.",
        ),
        (["--fs", "9:my data"], "can only use letters, digits, '_' and '-'"),
        (["--remove-fs", "9"], "Filesystem 9 is not on instance 10. It has 7 and 8."),
        (["--fs", "9:ckpt"], f"Two filesystems can't use the same mount path, {VM_MOUNT_ROOT}ckpt."),
    ],
    ids=["over_3", "bad_folder", "remove_unknown", "folder_clash"],
)
def test_vm_resume_refuses_before_the_prompt(monkeypatch, flags, message):
    out = _refused(monkeypatch, ["resume", "10", *flags])

    assert message in out


def test_vm_resume_over_3_names_the_set_after_removals(monkeypatch):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH), (8, f"{VM_MOUNT_ROOT}ckpt"), (9, f"{VM_MOUNT_ROOT}data")])

    out = _refused(monkeypatch, ["resume", "10", "--remove-fs", "9", "--fs", "10", "--fs", "11"], paused)

    assert "this would give it 4: 7, 8, 10 and 11." in out


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--fs", "7:a", "--fs", "7:b"], "Filesystem 7 is listed twice"),
        (["--remove-fs", "8", "--fs", "8:data"], "Filesystem 8 can't be both removed and attached."),
        (["--no-fs", "--remove-fs", "8"], "--remove-fs cannot be used with --no-fs."),
        (
            ["--no-fs", "--fs", "7", "--fs", "8", "--fs", "9", "--fs", "10"],
            "A VM can have up to 3 filesystems, and this would give it 4: 7, 8, 9 and 10. Attach fewer.",
        ),
    ],
    ids=["repeat", "remove_and_attach", "no_fs_and_remove", "no_fs_over_3"],
)
def test_resume_refuses_without_fetching_the_instance(monkeypatch, flags, message):
    out = _refused(monkeypatch, ["resume", "10", *flags], paused=None)

    assert message in out


def test_resume_checks_vcpus_and_ram_without_fetching_the_instance(monkeypatch):
    out = _refused(monkeypatch, ["resume", "10", "--vcpus", "4", "--fs", "9"], paused=None)

    assert "CPU VM sizing requires both --vcpus and --ram." in out


def test_resume_with_fs_refuses_an_instance_that_is_not_paused(monkeypatch):
    out = _refused(monkeypatch, ["resume", "10", "--fs", "9"], paused={**VM_7_8, "status": "Running"})

    assert "Can only resume a Paused instance (current status: Running)" in out


def test_container_resume_with_fs_replaces_its_filesystem(monkeypatch):
    body, _ = _jl(monkeypatch, ["resume", "10", "--fs", "9"], paused=CONTAINER_7)

    assert (body["fs_id"], "filesystems" in body) == (9, False)


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--fs", "9:data"], f"A container's filesystem is always at {LEGACY_MOUNT_PATH}."),
        (["--fs", "9:ubuntu"], f"A container's filesystem is always at {LEGACY_MOUNT_PATH}."),
        (["--fs", "8", "--fs", "9"], "A container takes one filesystem."),
        (["--no-fs"], "--remove-fs and --no-fs are only for VMs."),
        (["--remove-fs", "7"], "--remove-fs and --no-fs are only for VMs."),
    ],
    ids=["folder", "ubuntu_folder", "second", "no_fs", "remove_fs"],
)
def test_container_resume_refuses(monkeypatch, flags, message):
    out = _refused(monkeypatch, ["resume", "10", *flags], paused=CONTAINER_7)

    assert message in out


@pytest.mark.parametrize("value", ["data", "7:", "x:data", "²:data"])
def test_fs_refuses_a_malformed_value(monkeypatch, value):
    out = _refused(monkeypatch, ["create", "--vm", "--gpu", "L4", "--fs", value])

    assert "--fs takes ID or ID:FOLDER" in out


@pytest.mark.parametrize(
    "args, paused, line",
    [
        (
            ["create", "--vm", "--gpu", "L4", "--fs", "7", "--fs", "8:ckpt"],
            VM_7_8,
            f"fs: 7 {VM_MOUNT_ROOT}fs_7, 8 {VM_MOUNT_ROOT}ckpt",
        ),
        (["create", "--gpu", "L4", "--fs", "7"], VM_7_8, f"fs: 7 {LEGACY_MOUNT_PATH}"),
        (
            ["resume", "10", "--fs", "9"],
            VM_7_8,
            f"fs: 7 {LEGACY_MOUNT_PATH} (kept), 8 {VM_MOUNT_ROOT}ckpt (kept), 9 {VM_MOUNT_ROOT}fs_9 (added)",
        ),
        (
            ["resume", "10", "--fs", "7:jl_fs"],
            VM_7_8,
            f"fs: 7 {LEGACY_MOUNT_PATH} → {VM_MOUNT_ROOT}jl_fs (moved), 8 {VM_MOUNT_ROOT}ckpt (kept)",
        ),
        (
            ["resume", "10", "--fs", "7:data", "--fs", "9", "--remove-fs", "8"],
            VM_7_8,
            f"fs: 7 {LEGACY_MOUNT_PATH} → {VM_MOUNT_ROOT}data (moved), 9 {VM_MOUNT_ROOT}fs_9 (added), 8 {VM_MOUNT_ROOT}ckpt (removed)",
        ),
        (["resume", "10", "--no-fs"], _paused(), "fs: none"),
        (
            ["resume", "10", "--fs", "9"],
            CONTAINER_7,
            f"fs: 9 {LEGACY_MOUNT_PATH} (added), 7 {LEGACY_MOUNT_PATH} (removed)",
        ),
    ],
    ids=[
        "vm_create",
        "container_create",
        "vm_add",
        "vm_move_legacy_to_jl_fs",
        "vm_move_add_remove",
        "vm_none",
        "container_replace",
    ],
)
def test_prompt_shows_the_resulting_filesystems(monkeypatch, args, paused, line):
    assert line in _prompt(monkeypatch, args, paused)


def test_json_output_of_a_resumed_vm_lists_its_filesystems(monkeypatch):
    _, out = _jl(monkeypatch, ["resume", "10"])

    assert json.loads(out)["filesystems"] == [
        {"fs_id": 7, "mount_path": LEGACY_MOUNT_PATH},
        {"fs_id": 8, "mount_path": f"{VM_MOUNT_ROOT}ckpt"},
    ]


@pytest.mark.parametrize(
    "flags",
    [["--fs", "9"], ["--remove-fs", "7"], ["--no-fs"], ["--fs-id", "9"]],
    ids=["fs", "remove_fs", "no_fs", "fs_id"],
)
def test_cluster_node_resume_refuses_filesystem_flags(monkeypatch, flags):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)], cluster_id="cluster-aaaa1111")

    out = _refused(monkeypatch, ["resume", "10", *flags], paused=paused)

    assert "Cluster nodes keep their cluster filesystem and cannot change filesystems on resume." in out


def test_cluster_node_resume_without_filesystem_flags_succeeds(monkeypatch):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)], cluster_id="cluster-aaaa1111")

    body, _ = _jl(monkeypatch, ["resume", "10"], paused=paused)

    assert body["machine_id"] == 10
    assert "filesystems" not in body
    assert "fs_id" not in body
