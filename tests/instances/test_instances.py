"""Request bodies the SDK sends for filesystems, on VMs (filesystems) and containers (fs_id)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from jarvislabs.exceptions import ValidationError
from jarvislabs.instances import Instances
from jarvislabs.models import FilesystemMount, Instance, SSHKey
from jarvislabs.ssh_keys import SSHKeys

REGION = "india-noida-01"
_KEY = SSHKey(ssh_key="ssh-ed25519 AAA", key_name="test", key_id="k1")


@pytest.fixture()
def transport():
    """A transport that knows filesystems 7 to 10 in REGION, one SSH key, and returns machine 11."""
    t = MagicMock()

    def request(method, path, **kwargs):
        if path == "filesystem/list":
            return [{"fs_id": fs_id, "region": REGION} for fs_id in (7, 8, 9, 10)]
        if path == "ssh/":
            return [_KEY.model_dump()]
        return {"machine_id": 11}

    t.request.side_effect = request
    return t


@pytest.fixture(autouse=True)
def _no_polling():
    with (
        patch("jarvislabs.instances._poll_until_running"),
        patch("jarvislabs.instances._validate_create_region"),
        patch("jarvislabs.instances.choose_cpu_vm_plan", return_value=(4, 16, REGION)),
    ):
        yield


def _paused(gpu_type="L4", template="vm", filesystems=(), fs_id=None):
    return Instance(
        machine_id=10,
        template=template,
        gpu_type=gpu_type,
        num_gpus=1,
        status="Paused",
        region=REGION,
        hdd=100,
        name="vm",
        fs_id=fs_id,
        filesystems=[FilesystemMount(fs_id=i, mount_dir=d) for i, d in filesystems],
    )


def _resume(transport, paused, **kwargs):
    with patch("jarvislabs.instances._get_instance", side_effect=[paused, MagicMock(machine_id=11)]):
        Instances(transport, SSHKeys(transport)).resume(10, **kwargs)
    return transport.request.call_args.kwargs["json"]


def _create(transport, **kwargs):
    with patch("jarvislabs.instances._get_instance", return_value=MagicMock(machine_id=11)):
        Instances(transport, SSHKeys(transport)).create(region="IN2", **kwargs)
    return transport.request.call_args.kwargs["json"]


def _mounts(*values):
    return [FilesystemMount(fs_id=int(i), mount_dir=d or None) for i, _, d in (v.partition(":") for v in values)]


@pytest.mark.parametrize("cpu", [False, True], ids=["gpu_vm", "cpu_vm"])
def test_vm_create_sends_each_filesystem_with_default_folders(transport, cpu):
    vm = {"cpu": True} if cpu else {"gpu_type": "L4"}

    body = _create(transport, template="vm", filesystems=_mounts("7", "8:ckpt", "9"), **vm)

    # 7 takes the default jl_fs; 9 finds it taken and gets jl_fs_9.
    assert body["filesystems"] == [
        {"fs_id": 7, "mount_dir": "jl_fs"},
        {"fs_id": 8, "mount_dir": "ckpt"},
        {"fs_id": 9, "mount_dir": "jl_fs_9"},
    ]


def test_cpu_vm_create_with_fs_id_attaches_it_at_jl_fs(transport):
    body = _create(transport, template="vm", cpu=True, fs_id=7)

    assert body == {
        "num_cpus": 1,
        "vcpus": 4,
        "ram_gb": 16,
        "hdd": 100,
        "region": REGION,
        "name": "Name me",
        "is_spot": False,
        "duration": "hour",
        "disk_type": "ssd",
        "filesystems": [{"fs_id": 7, "mount_dir": "jl_fs"}],
    }


def test_gpu_vm_resume_without_filesystems_sends_neither_field(transport):
    body = _resume(transport, _paused(filesystems=[(7, "jl_fs")], fs_id=7))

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


def test_cpu_vm_resume_without_filesystems_sends_neither_field(transport):
    body = _resume(transport, _paused("CPU", filesystems=[(7, "jl_fs")], fs_id=7))

    assert body == {"machine_id": 10, "num_cpus": 1, "hdd": 100, "name": "vm", "is_spot": False}


def test_vm_resume_with_filesystems_sends_that_set_and_keeps_known_folders(transport):
    body = _resume(transport, _paused(filesystems=[(7, "data"), (8, "ckpt")]), filesystems=_mounts("7", "9"))

    # 8 is left out, so it comes off; 7 keeps data; 9 gets the free default.
    assert body["filesystems"] == [{"fs_id": 7, "mount_dir": "data"}, {"fs_id": 9, "mount_dir": "jl_fs"}]


def test_vm_resume_keeps_a_filesystem_the_list_does_not_show(transport):
    # 5 is on the VM but not in the filesystem list.
    body = _resume(transport, _paused(filesystems=[(5, "data")]), filesystems=_mounts("5", "9"))

    assert body["filesystems"] == [{"fs_id": 5, "mount_dir": "data"}, {"fs_id": 9, "mount_dir": "jl_fs"}]


@pytest.mark.parametrize("gpu_type", ["L4", "CPU"], ids=["gpu_vm", "cpu_vm"])
def test_vm_resume_with_an_empty_list_removes_them_all(transport, gpu_type):
    body = _resume(transport, _paused(gpu_type, filesystems=[(7, "data")]), filesystems=[])

    assert body["filesystems"] == []


def test_gpu_vm_resume_with_fs_id_still_sends_fs_id(transport):
    body = _resume(transport, _paused(), fs_id=8)

    assert (body["fs_id"], "filesystems" in body) == (8, False)


def test_gpu_vm_resume_with_fs_id_of_an_attached_filesystem_skips_the_list(transport):
    # 5 is on the VM but not in the filesystem list.
    body = _resume(transport, _paused(filesystems=[(5, "jl_fs")]), fs_id=5)

    assert body["fs_id"] == 5


def test_cpu_vm_resume_with_fs_id_replaces_them_with_it_at_jl_fs(transport):
    body = _resume(transport, _paused("CPU", filesystems=[(7, "data")]), fs_id=8)

    assert body["filesystems"] == [{"fs_id": 8, "mount_dir": "jl_fs"}]


def test_container_resume_resends_its_fs_id(transport):
    body = _resume(transport, _paused(template="pytorch", fs_id=7))

    assert body["fs_id"] == 7


@pytest.mark.parametrize(
    "values, message",
    [
        (["7:my data"], "can only use letters, digits, '_' and '-'"),
        (["7:" + "a" * 34], "longer than 33 characters"),
        (["7:ubuntu"], "/home/ubuntu is used by the VM itself"),
        (["7", "8", "9", "10"], "A VM can have up to 3 filesystems"),
        (["7:a", "7:b"], "Filesystem 7 is listed twice"),
        (["7:Data", "8:data"], "can't use the same folder, /home/data"),
        # 7 takes jl_fs, and 9's fallback, jl_fs_9, was picked for 8.
        (["8:jl_fs_9", "7", "9"], r"Give filesystem 9 its own folder \(mount_dir; with jl, --fs 9:FOLDER\)\."),
    ],
)
def test_create_refuses_a_bad_folder(transport, values, message):
    with pytest.raises(ValidationError, match=message):
        _create(transport, gpu_type="L4", template="vm", filesystems=_mounts(*values))


def test_container_create_ignores_an_empty_filesystems_list(transport):
    body = _create(transport, gpu_type="L4", template="pytorch", filesystems=[])

    assert "filesystems" not in body


def test_container_create_refuses_a_filesystems_list(transport):
    with pytest.raises(ValidationError, match="Only VMs take a filesystems list"):
        _create(transport, gpu_type="L4", template="pytorch", filesystems=_mounts("7"))


def test_fs_id_and_filesystems_together_are_refused(transport):
    with pytest.raises(ValidationError, match="either fs_id or filesystems"):
        _create(transport, gpu_type="L4", template="vm", fs_id=7, filesystems=_mounts("8"))
