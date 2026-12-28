"""Request bodies the SDK sends for filesystems, on VMs (filesystems) and containers (fs_id)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from jarvislabs.constants import LEGACY_MOUNT_PATH, VM_MOUNT_ROOT
from jarvislabs.exceptions import APIError, ValidationError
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


def _paused(gpu_type="L4", template="vm", filesystems=(), fs_id=None, cluster_id=None):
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
        filesystems=[FilesystemMount(fs_id=i, mount_path=p) for i, p in filesystems],
        cluster_id=cluster_id,
    )


def _running_from_post(transport, template="vm", gpu_type="L4"):
    body = transport.request.call_args.kwargs["json"]
    if "filesystems" in body:
        fs_id, filesystems = None, [FilesystemMount(**m) for m in body["filesystems"]]
    elif body.get("fs_id") is not None:
        fs_id, filesystems = body["fs_id"], []
    else:
        fs_id, filesystems = None, []
    return Instance(
        machine_id=11,
        template=template,
        gpu_type=gpu_type,
        num_gpus=1,
        status="Running",
        region=REGION,
        hdd=100,
        name="vm",
        fs_id=fs_id,
        filesystems=filesystems,
    )


def _resume(transport, paused, *, returned_filesystems=None, **kwargs):
    def get_instance(_t, machine_id, **_kw):
        if machine_id == 10:
            return paused
        if returned_filesystems is not None:
            return _paused(paused.gpu_type, paused.template, filesystems=returned_filesystems).model_copy(
                update={"machine_id": 11, "status": "Running"}
            )
        return _running_from_post(transport, template=paused.template, gpu_type=paused.gpu_type)

    with patch("jarvislabs.instances._get_instance", side_effect=get_instance):
        Instances(transport, SSHKeys(transport)).resume(10, **kwargs)
    return transport.request.call_args.kwargs["json"]


def _create(transport, *, returned_filesystems=None, **kwargs):
    def get_instance(_t, _machine_id, **_kw):
        template = kwargs.get("template", "pytorch")
        gpu_type = "CPU" if kwargs.get("cpu") else kwargs.get("gpu_type", "L4")
        if returned_filesystems is not None:
            return _paused(gpu_type, template, filesystems=returned_filesystems).model_copy(
                update={"machine_id": 11, "status": "Running"}
            )
        return _running_from_post(transport, template=template, gpu_type=gpu_type)

    with patch("jarvislabs.instances._get_instance", side_effect=get_instance):
        Instances(transport, SSHKeys(transport)).create(region="IN2", **kwargs)
    return transport.request.call_args.kwargs["json"]


def _mounts(*values):
    mounts = []
    for value in values:
        fs_id, sep, folder = value.partition(":")
        if not sep:
            mount_path = None
        elif folder.startswith("/"):
            mount_path = folder
        else:
            mount_path = f"{VM_MOUNT_ROOT}{folder}"
        mounts.append(FilesystemMount(fs_id=int(fs_id), mount_path=mount_path))
    return mounts


@pytest.mark.parametrize("cpu", [False, True], ids=["gpu_vm", "cpu_vm"])
def test_vm_create_sends_each_filesystem_with_default_paths(transport, cpu):
    vm = {"cpu": True} if cpu else {"gpu_type": "L4"}

    body = _create(transport, template="vm", filesystems=_mounts("7", "8:ckpt", "9"), **vm)

    assert body["filesystems"] == [
        {"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}fs_7"},
        {"fs_id": 8, "mount_path": f"{VM_MOUNT_ROOT}ckpt"},
        {"fs_id": 9, "mount_path": f"{VM_MOUNT_ROOT}fs_9"},
    ]


def test_vm_create_allows_ubuntu_folder_under_vm_mount_root(transport):
    body = _create(transport, gpu_type="L4", template="vm", filesystems=_mounts("7:ubuntu"))

    assert body["filesystems"] == [{"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}ubuntu"}]


def test_gpu_vm_create_with_fs_id_still_sends_fs_id(transport):
    body = _create(transport, gpu_type="L4", template="vm", fs_id=7)

    assert (body["fs_id"], "filesystems" in body) == (7, False)


def test_cpu_vm_create_with_fs_id_attaches_it_at_default_vm_path(transport):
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
        "filesystems": [{"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}fs_7"}],
    }


def test_gpu_vm_resume_without_filesystems_sends_neither_field(transport):
    body = _resume(transport, _paused(filesystems=[(7, LEGACY_MOUNT_PATH)], fs_id=7))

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
    body = _resume(transport, _paused("CPU", filesystems=[(7, LEGACY_MOUNT_PATH)], fs_id=7))

    assert body == {"machine_id": 10, "num_cpus": 1, "hdd": 100, "name": "vm", "is_spot": False}


def test_vm_resume_with_filesystems_sends_that_set_and_keeps_known_paths(transport):
    paused = _paused(filesystems=[(7, f"{VM_MOUNT_ROOT}data"), (8, f"{VM_MOUNT_ROOT}ckpt")])

    body = _resume(transport, paused, filesystems=_mounts("7", "9"))

    # 8 is left out, so it comes off; 7 keeps data; 9 gets fs_9.
    assert body["filesystems"] == [
        {"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}data"},
        {"fs_id": 9, "mount_path": f"{VM_MOUNT_ROOT}fs_9"},
    ]


def test_vm_resume_preserves_legacy_mount_path_for_same_fs_id(transport):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)])

    body = _resume(transport, paused, filesystems=_mounts(f"7:{LEGACY_MOUNT_PATH}", "8:jl_fs"))

    assert body["filesystems"] == [
        {"fs_id": 7, "mount_path": LEGACY_MOUNT_PATH},
        {"fs_id": 8, "mount_path": f"{VM_MOUNT_ROOT}jl_fs"},
    ]


def test_vm_resume_moves_legacy_mount_path_under_vm_mount_root(transport):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)])

    body = _resume(transport, paused, filesystems=_mounts("7:jl_fs"))

    assert body["filesystems"] == [{"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}jl_fs"}]


def test_vm_resume_rejects_legacy_mount_path_for_different_fs_id(transport):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)])

    with pytest.raises(ValidationError, match=f"{LEGACY_MOUNT_PATH} cannot be used for filesystem 8"):
        _resume(transport, paused, filesystems=_mounts(f"8:{LEGACY_MOUNT_PATH}"))


def test_vm_resume_rejects_moving_non_legacy_fs_to_legacy_mount_path(transport):
    paused = _paused(filesystems=[(7, f"{VM_MOUNT_ROOT}data")])

    with pytest.raises(ValidationError, match=f"{LEGACY_MOUNT_PATH} cannot be used for filesystem 7"):
        _resume(transport, paused, filesystems=_mounts(f"7:{LEGACY_MOUNT_PATH}"))


def test_vm_resume_keeps_a_filesystem_the_list_does_not_show(transport):
    # 5 is on the VM but not in the filesystem list.
    body = _resume(transport, _paused(filesystems=[(5, f"{VM_MOUNT_ROOT}data")]), filesystems=_mounts("5", "9"))

    assert body["filesystems"] == [
        {"fs_id": 5, "mount_path": f"{VM_MOUNT_ROOT}data"},
        {"fs_id": 9, "mount_path": f"{VM_MOUNT_ROOT}fs_9"},
    ]


@pytest.mark.parametrize("gpu_type", ["L4", "CPU"], ids=["gpu_vm", "cpu_vm"])
def test_vm_resume_with_an_empty_list_removes_them_all(transport, gpu_type):
    body = _resume(transport, _paused(gpu_type, filesystems=[(7, f"{VM_MOUNT_ROOT}data")]), filesystems=[])

    assert body["filesystems"] == []


def test_gpu_vm_resume_with_fs_id_still_sends_fs_id(transport):
    body = _resume(transport, _paused(), fs_id=8)

    assert (body["fs_id"], "filesystems" in body) == (8, False)


def test_gpu_vm_resume_with_fs_id_of_an_attached_filesystem_skips_the_list(transport):
    # 5 is on the VM but not in the filesystem list.
    body = _resume(transport, _paused(filesystems=[(5, LEGACY_MOUNT_PATH)]), fs_id=5)

    assert body["fs_id"] == 5


def test_cpu_vm_resume_with_fs_id_replaces_them_with_default_vm_path(transport):
    body = _resume(transport, _paused("CPU", filesystems=[(7, f"{VM_MOUNT_ROOT}data")]), fs_id=8)

    assert body["filesystems"] == [{"fs_id": 8, "mount_path": f"{VM_MOUNT_ROOT}fs_8"}]


def test_container_resume_resends_its_fs_id(transport):
    body = _resume(transport, _paused(template="pytorch", fs_id=7))

    assert body["fs_id"] == 7


@pytest.mark.parametrize(
    "values, message",
    [
        (["7:my data"], "can only use letters, digits, '_' and '-'"),
        (["7:" + "a" * 34], "longer than 33 characters"),
        ([f"7:{LEGACY_MOUNT_PATH}"], f"{LEGACY_MOUNT_PATH} cannot be used for filesystem 7"),
        (["7:/home/data"], f"mount_path must start with {VM_MOUNT_ROOT}"),
        (["7:/home/jl_filesystems/"], "can only use letters, digits, '_' and '-'"),
        (["7:a/b"], "can only use letters, digits, '_' and '-'"),
        (["7", "8", "9", "10"], "A VM can have up to 3 filesystems"),
        (["7:a", "7:b"], "Filesystem 7 is listed twice"),
        (["7:Data", "8:data"], f"can't use the same mount path, {VM_MOUNT_ROOT}data"),
        # 8 explicitly takes fs_9, colliding with 9's default path.
        (["8:fs_9", "9"], r"Give filesystem 9 its own folder \(mount_path; with jl, --fs 9:FOLDER\)\."),
    ],
)
def test_create_refuses_a_bad_mount_path(transport, values, message):
    with pytest.raises(ValidationError, match=message):
        _create(transport, gpu_type="L4", template="vm", filesystems=_mounts(*values))


def test_create_refuses_an_empty_mount_path(transport):
    with pytest.raises(ValidationError, match=f"mount_path must start with {VM_MOUNT_ROOT}"):
        _create(transport, gpu_type="L4", template="vm", filesystems=[FilesystemMount(fs_id=7, mount_path="")])


def test_container_create_ignores_an_empty_filesystems_list(transport):
    body = _create(transport, gpu_type="L4", template="pytorch", filesystems=[])

    assert "filesystems" not in body


def test_container_create_refuses_a_filesystems_list(transport):
    with pytest.raises(ValidationError, match="Only VMs take a filesystems list"):
        _create(transport, gpu_type="L4", template="pytorch", filesystems=_mounts("7"))


def test_fs_id_and_filesystems_together_are_refused(transport):
    with pytest.raises(ValidationError, match="either fs_id or filesystems"):
        _create(transport, gpu_type="L4", template="vm", fs_id=7, filesystems=_mounts("8"))


@pytest.mark.parametrize("cpu", [False, True], ids=["gpu_vm", "cpu_vm"])
def test_vm_create_refuses_fs_id_and_empty_filesystems_together(transport, cpu):
    vm = {"cpu": True} if cpu else {"gpu_type": "L4"}

    with pytest.raises(ValidationError, match="either fs_id or filesystems"):
        _create(transport, template="vm", fs_id=7, filesystems=[], **vm)


def test_container_create_refuses_fs_id_and_empty_filesystems_together(transport):
    with pytest.raises(ValidationError, match="Only VMs take a filesystems list"):
        _create(transport, gpu_type="L4", template="pytorch", fs_id=7, filesystems=[])


@pytest.mark.parametrize("cpu", [False, True], ids=["gpu_vm", "cpu_vm"])
def test_vm_create_raises_when_attached_filesystems_differ_from_request(transport, cpu):
    vm = {"cpu": True} if cpu else {"gpu_type": "L4"}

    with pytest.raises(
        APIError,
        match=rf"VM 11.*requested: 7 {VM_MOUNT_ROOT}fs_7, 8 {VM_MOUNT_ROOT}ckpt; attached: none",
    ):
        _create(
            transport,
            template="vm",
            filesystems=_mounts("7", "8:ckpt"),
            returned_filesystems=[],
            **vm,
        )


@pytest.mark.parametrize("gpu_type", ["L4", "CPU"], ids=["gpu_vm", "cpu_vm"])
def test_vm_resume_raises_when_attached_filesystems_differ_from_request(transport, gpu_type):
    with pytest.raises(APIError, match=rf"VM 11.*requested: none; attached: 7 {LEGACY_MOUNT_PATH}"):
        _resume(
            transport,
            _paused(gpu_type, filesystems=[(7, LEGACY_MOUNT_PATH)]),
            filesystems=[],
            returned_filesystems=[(7, LEGACY_MOUNT_PATH)],
        )


def test_vm_create_accepts_reordered_attached_filesystems(transport):
    body = _create(
        transport,
        gpu_type="L4",
        template="vm",
        filesystems=_mounts("7", "8:ckpt"),
        returned_filesystems=[(8, f"{VM_MOUNT_ROOT}ckpt"), (7, f"{VM_MOUNT_ROOT}fs_7")],
    )

    assert body["filesystems"] == [
        {"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}fs_7"},
        {"fs_id": 8, "mount_path": f"{VM_MOUNT_ROOT}ckpt"},
    ]


@pytest.mark.parametrize("gpu_type", ["L4", "CPU"], ids=["gpu_vm", "cpu_vm"])
def test_vm_resume_skips_filesystem_list_for_other_members_filesystem(transport, gpu_type):
    # 50 is not in the caller's filesystem/list (e.g. a team admin resuming a member's VM).
    body = _resume(
        transport,
        _paused(gpu_type, filesystems=[(7, f"{VM_MOUNT_ROOT}data")]),
        filesystems=_mounts("7", "50:models"),
    )

    assert body["filesystems"] == [
        {"fs_id": 7, "mount_path": f"{VM_MOUNT_ROOT}data"},
        {"fs_id": 50, "mount_path": f"{VM_MOUNT_ROOT}models"},
    ]
    requested_paths = [call.args[1] for call in transport.request.call_args_list]
    assert "filesystem/list" not in requested_paths


def test_gpu_vm_resume_with_fs_id_skips_filesystem_list(transport):
    # 50 is not in the caller's filesystem/list.
    body = _resume(transport, _paused(), fs_id=50)

    assert body["fs_id"] == 50
    requested_paths = [call.args[1] for call in transport.request.call_args_list]
    assert "filesystem/list" not in requested_paths


def test_instance_treats_null_filesystems_as_empty():
    inst = Instance(machine_id=10, template="vm", status="Paused", filesystems=None)

    assert inst.filesystems == []


def test_instance_falls_back_to_fs_id_when_filesystems_is_null():
    inst = Instance(machine_id=10, template="vm", status="Paused", fs_id=7, filesystems=None)

    assert inst.filesystems == [FilesystemMount(fs_id=7, mount_path=LEGACY_MOUNT_PATH)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"filesystems": _mounts("9")},
        {"filesystems": []},
        {"fs_id": 9},
    ],
    ids=["filesystems", "empty_filesystems", "fs_id"],
)
def test_cluster_node_resume_refuses_filesystem_changes(transport, kwargs):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)], fs_id=7, cluster_id="cluster-aaaa1111")

    with pytest.raises(ValidationError, match="Cluster nodes keep their cluster filesystem"):
        _resume(transport, paused, **kwargs)

    transport.request.assert_not_called()


def test_cluster_node_resume_without_filesystem_args_succeeds(transport):
    paused = _paused(filesystems=[(7, LEGACY_MOUNT_PATH)], fs_id=7, cluster_id="cluster-aaaa1111")

    body = _resume(transport, paused)

    assert body["machine_id"] == 10
    assert "filesystems" not in body
    assert "fs_id" not in body
