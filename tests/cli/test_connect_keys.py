from __future__ import annotations

import contextlib
import re
import socket
import sys
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest
import questionary
from typer.testing import CliRunner

from jarvislabs import client as client_module, config
from jarvislabs.cli import commands, connect, render  # noqa: F401
from jarvislabs.cli.app import app
from jarvislabs.config import Connection, ToolRecord
from jarvislabs.exceptions import APIError, JarvislabsError, NotFoundError, error_from_response
from tests.cli.helpers import (
    CREATED_KEY,
    PRICED_CATALOG,
    USAGE,
    WALLET_KEY,
    InTurn,
    Routes,
    api_key,
    key_changes,
    read_json,
    said,
)

runner = CliRunner()


def test_connect_creates_a_subscription_key_when_subscribed(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert ("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "subscription"}) in subscribed.calls
    assert config.load_connection() == Connection(
        key_id="key_1",
        name="jl-devbox-f7a7",
        kind="subscription",
        token="jlsk-new-secret",
        tools={"opencode": ANY},
    )
    assert config.load_connection().tools["opencode"].created == (opencode_config,)


def test_connecting_a_second_tool_reuses_the_machine_key(subscribed, opencode_config):
    pi_models = opencode_config.parent.parent / ".pi" / "agent" / "models.json"
    config.save_connection(
        Connection(
            key_id="key_0",
            name="jl-devbox-f7a7",
            kind="subscription",
            token="jlsk-machine-secret",
            tools={"pi": ToolRecord({pi_models: {("defaultModel",): "glm-4.6"}})},
        )
    )

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert [call for call in subscribed.calls if call[:2] == ("POST", "users/api_keys")] == []
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-machine-secret"
    assert set(config.load_connection().tools) == {"pi", "opencode"}


def test_the_key_name_is_the_hostname_without_its_domain_and_a_machine_id_hash(
    subscribed, opencode_config, monkeypatch
):
    monkeypatch.setattr(socket, "gethostname", lambda: "Adas-MacBook-Air.local")

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    # sha256("machine-1") starts with f7a7.
    name = "jl-Adas-MacBook-Air-f7a7"
    assert ("POST", "users/api_keys", {"name": name, "kind": "subscription"}) in subscribed.calls


def test_without_an_os_machine_id_a_random_one_is_saved_and_reused(subscribed, opencode_config, monkeypatch):
    monkeypatch.setattr(connect, "_os_machine_id", lambda: None)
    runner.invoke(app, ["connect", "opencode", "--yes"])
    config.save_connection(None)

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    names = [
        body["name"] for call, body in ((c[:2], c[2]) for c in subscribed.calls) if call == ("POST", "users/api_keys")
    ]
    assert len(names) == 2
    assert names[0] == names[1]
    assert re.fullmatch(r"jl-devbox-[0-9a-f]{4}", names[0])


@pytest.mark.parametrize(
    ("args", "kept", "shown"),
    [
        (["connect", "--print", "zed", "--dry-run"], None, "--print writes no file, so it takes no --dry-run"),
        # A key kept after the last tool was disconnected, which --rotate-key alone revokes.
        (["connect", "--rotate-key", "--dry-run"], {}, "Would revoke this machine's key jl-devbox-f7a7."),
        (
            ["connect", "--rotate-key", "--dry-run"],
            {"opencode": ToolRecord()},
            "Would replace this machine's key jl-devbox-f7a7 and update 1 tool.",
        ),
    ],
    ids=["print", "rotate-key-alone", "rotate-key-with-a-tool"],
)
def test_a_dry_run_creates_or_revokes_no_key(subscribed, args, kept, shown):
    if kept is not None:
        config.save_connection(Connection("key_0", "jl-devbox-f7a7", "subscription", "jlsk-old", kept))
    before = config.load_connection()

    result = runner.invoke(app, args)

    assert shown in " ".join(result.output.split())
    assert [call for call in subscribed.calls if call[0] in ("POST", "DELETE")] == []
    assert config.load_connection() == before


def test_declining_the_preview_creates_no_key(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode"], input="n\n")

    assert result.exit_code == 0, result.output
    assert [call for call in subscribed.calls if call[0] == "POST"] == []
    assert not config.config_path().exists()


def test_connect_shows_the_test_reply_or_the_server_error(subscribed, opencode_config, monkeypatch):
    tokens = []
    monkeypatch.setattr(client_module, "Transport", lambda token: tokens.append(token) or subscribed)

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert re.search(r"API test passed in \d+\.\d s", result.output)
    # The old second ✓ is gone: the test is a secondary line, not a competing success.
    assert "Test request:" not in result.output
    assert not re.search(r"✓ API test passed", result.output)
    # One tiny request to the default model, sent with this machine's key, not the API key.
    [(_, _, body)] = [call for call in subscribed.calls if call[1] == "chat/completions"]
    assert body["model"] == "deepseek-v4.1-flash-1017"
    assert body["max_tokens"] <= 32
    assert tokens[-1] == "jlsk-new-secret"

    subscribed.routes[("POST", "chat/completions")] = error_from_response(
        429, {"error": {"message": "Plan limit reached. Resets at 16:05 UTC."}}
    )

    opencode_config.unlink()

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    # The configs are kept: they're right, and the error says why the tool can't answer yet.
    assert result.exit_code == 1
    assert (
        "✗ Test request to deepseek-v4.1-flash-1017 failed\n"
        "  Plan limit reached. Resets at 16:05 UTC.\n"
        "  Your tools are set up; they work once requests go through.\n"
    ) in result.output
    assert read_json(opencode_config)["model"] == "jarvislabs/deepseek-v4.1-flash-1017"


def test_a_key_of_the_wrong_kind_is_revoked_and_connect_stops(subscribed, opencode_config):
    # A key response without a kind is treated as a wallet key.
    subscribed.routes[("POST", "users/api_keys")] = {k: v for k, v in CREATED_KEY.items() if k != "kind"}
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 1
    assert "instead of a subscription key" in result.output
    assert ("DELETE", "users/api_keys/key_1", None) in subscribed.calls
    assert config.load_connection() is None
    assert not opencode_config.exists()


def test_at_the_key_cap_connect_offers_to_revoke_an_old_jl_key(subscribed, opencode_config, picker):
    subscribed.routes = Routes(subscribed.routes)
    subscribed.routes[("POST", "users/api_keys")] = InTurn(
        [APIError(429, "You have reached the active API key limit. Expire one before creating another."), CREATED_KEY]
    )
    subscribed.routes[("GET", "users/api_keys")] = [
        api_key("key_laptop", "jl-laptop", "subscription"),
        api_key("key_prod", "prod"),
        api_key("key_ci", "ci"),
        api_key("key_desktop", "jl-old-desktop", "subscription"),
        api_key("key_dev", "dev"),
        api_key("key_notebook", "notebook"),
    ]
    subscribed.routes[("DELETE", "users/api_keys/key_desktop")] = {"success": True}
    picker.answers = ["key_desktop"]

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    # Only jl's own keys are offered, with a way out that revokes nothing.
    assert picker.offered == [["key_laptop", "key_desktop", ""]]
    assert [call for call in subscribed.calls if call[0] == "DELETE"] == [
        ("DELETE", "users/api_keys/key_desktop", None)
    ]
    assert config.load_connection().token == "jlsk-new-secret"


@pytest.fixture()
def at_the_key_cap(subscribed, monkeypatch):
    """The account is at its key cap: two other machines' jl keys and two of the user's own.

    Set ``at_the_key_cap.pick`` to the ID picked in the key list ("" keeps every key). The list's
    rows land in ``at_the_key_cap.rows``.
    """
    subscribed.routes[("POST", "users/api_keys")] = APIError(
        429, "You have reached the active API key limit. Expire one before creating another."
    )
    subscribed.routes[("GET", "users/api_keys")] = [
        api_key("key_win", "jl-DESKTOP-1A2B3C-c2a1"),
        api_key("key_laptop", "jl-laptop", "subscription"),
        api_key("key_prod", "prod"),
        api_key("key_ci", "ci"),
    ]
    monkeypatch.setattr(connect.render, "can_prompt", lambda: True)
    fake = SimpleNamespace(pick="", rows=[])

    def select(message, choices, **kwargs):
        fake.rows = [" ".join(choice.title.split()) for choice in choices]
        return SimpleNamespace(ask=lambda: fake.pick, application=SimpleNamespace())

    monkeypatch.setattr(questionary, "select", select)
    return fake


def test_the_key_cap_names_each_keys_machine(subscribed, opencode_config, at_the_key_cap):
    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    # The heading row, then one row per jl key, then the way out.
    assert at_the_key_cap.rows == [
        "NAME MACHINE PAYS FROM CREATED",
        "jl-DESKTOP-1A2B3C-c2a1 DESKTOP-1A2B3C wallet 2026-10-01",
        "jl-laptop laptop plan 2026-10-01",
        "Keep every key",
    ]
    assert (
        "Revoking another machine's key disconnects the coding tools on that machine until it runs jl connect again."
    ) in " ".join(result.output.split())


def test_keeping_every_key_echoes_one_line(subscribed, opencode_config, at_the_key_cap):
    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 1
    assert "? Revoke one of jl's keys to make room for this machine's key: Keep every key\n" in result.output
    assert "PAYS FROM" not in result.output


def test_at_the_key_cap_this_machines_lost_key_is_revoked_without_asking(subscribed, opencode_config, monkeypatch):
    # No key is saved, so a key with this machine's name is one whose secret was lost.
    subscribed.routes = Routes(subscribed.routes)
    subscribed.routes[("POST", "users/api_keys")] = InTurn(
        [APIError(429, "You have reached the active API key limit. Expire one before creating another."), CREATED_KEY]
    )
    subscribed.routes[("GET", "users/api_keys")] = [
        api_key("key_win", "jl-DESKTOP-1A2B3C-c2a1"),
        api_key("key_here", "jl-devbox-f7a7", "subscription"),
    ]
    subscribed.routes[("DELETE", "users/api_keys/key_here")] = {"success": True}
    monkeypatch.setattr(connect.render, "can_prompt", lambda: True)
    monkeypatch.setattr(questionary, "select", lambda message, **kwargs: pytest.fail(f"asked {message!r}"))
    # Any questionary question beyond the pay one is declined.
    monkeypatch.setattr(questionary, "confirm", lambda message, **kwargs: SimpleNamespace(ask=lambda: False))

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    assert [call for call in subscribed.calls if call[0] == "DELETE"] == [("DELETE", "users/api_keys/key_here", None)]
    assert "Revoked the key jl-devbox-f7a7, whose secret this machine no longer has." in " ".join(result.output.split())
    assert config.load_connection().token == "jlsk-new-secret"


def test_a_lost_local_key_is_replaced_on_the_server(subscribed, opencode_config):
    subscribed.routes = Routes(subscribed.routes)
    subscribed.routes[("POST", "users/api_keys")] = InTurn(
        [APIError(409, "A key with this name already exists. Please choose a different name."), CREATED_KEY]
    )
    subscribed.routes[("GET", "users/api_keys")] = [
        api_key("key_laptop", "jl-laptop", "subscription"),
        api_key("key_0", "jl-devbox-f7a7", "subscription"),
    ]
    subscribed.routes[("DELETE", "users/api_keys/key_0")] = {"success": True}

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert [call for call in subscribed.calls if call[0] == "DELETE"] == [("DELETE", "users/api_keys/key_0", None)]
    assert config.load_connection().token == "jlsk-new-secret"
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"


def test_a_subscribed_wallet_user_is_offered_the_switch(wallet_machine, opencode_config):
    result = runner.invoke(app, ["connect", "opencode"], input="y\ny\n")

    assert result.exit_code == 0, result.output
    assert "Switch this machine's tools from your wallet to your plan?" in " ".join(result.output.split())
    assert ("DELETE", "users/api_keys/key_0", None) in wallet_machine.calls
    assert ("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "subscription"}) in wallet_machine.calls
    assert config.load_connection() == Connection(
        key_id="key_1",
        name="jl-devbox-f7a7",
        kind="subscription",
        token="jlsk-new-secret",
        tools={"opencode": ANY},
    )
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"


# Without a terminal, a "y" waiting on stdin for the switch must not be read.
@pytest.mark.parametrize(
    ("terminal", "stdin", "hint"), [(True, "y\nn\n", False), (False, "y\ny\n", True)], ids=["declined", "no-terminal"]
)
def test_the_wallet_key_stays_unless_the_user_agrees_to_switch(
    wallet_machine, opencode_config, monkeypatch, terminal, stdin, hint
):
    monkeypatch.setattr(connect.render, "can_prompt", lambda: terminal)

    result = runner.invoke(app, ["connect", "opencode"], input=stdin)

    assert result.exit_code == 0, result.output
    assert key_changes(wallet_machine) == []
    # With nobody to ask, the user is told how to switch.
    assert (
        "Run jl connect in a terminal to switch it to your plan, or run jl connect again with --yes."
        in " ".join(result.output.split())
    ) is hint
    assert config.load_connection().kind == "payg"
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-wallet-secret"


# Without a terminal too: a script that passes --yes wants the plan.
def test_yes_switches_a_wallet_machine_to_the_plan(wallet_machine, opencode_config, monkeypatch):
    monkeypatch.setattr(connect.render, "can_prompt", lambda: False)

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert key_changes(wallet_machine) == [
        ("DELETE", "users/api_keys/key_0", None),
        ("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "subscription"}),
    ]
    assert config.load_connection().kind == "subscription"
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"


def test_rotate_key_replaces_the_key_in_every_tool(subscribed, opencode_config):
    config.save_connection(
        Connection(
            key_id="key_0",
            name="jl-devbox-f7a7",
            kind="subscription",
            token="jlsk-leaked",
            tools={"opencode": ToolRecord()},
        )
    )
    subscribed.routes[("DELETE", "users/api_keys/key_0")] = {"success": True}

    result = runner.invoke(app, ["connect", "--rotate-key"])

    assert result.exit_code == 0, result.output
    assert ("DELETE", "users/api_keys/key_0", None) in subscribed.calls
    assert config.load_connection() == Connection(
        key_id="key_1",
        name="jl-devbox-f7a7",
        kind="subscription",
        token="jlsk-new-secret",
        tools={"opencode": ANY},
    )
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"
    assert "Replaced this machine's key; updated 1 tool." in result.output


def test_continue_on_wallet_replaces_a_saved_subscription_key(unsubscribed, opencode_config, picker):
    # The plan has ended: the Models API refuses this subscription key, so the wallet choice needs a wallet key.
    config.save_connection(
        Connection(key_id="key_0", name="jl-devbox-f7a7", kind="subscription", token="jlsk-plan-secret", tools={})
    )
    unsubscribed.routes[("DELETE", "users/api_keys/key_0")] = {"success": True}
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY
    picker.answers = ["Continue on wallet"]

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    assert ("DELETE", "users/api_keys/key_0", None) in unsubscribed.calls
    assert config.load_connection().kind == "payg"
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-wallet-secret"


IOREG_OUTPUT = """+-o Mac-EXAMPLE  <class IOPlatformExpertDevice, id 0x100000201, registered, matched, active, busy 0>
    {
      "IOPlatformSerialNumber" = "C02XXXXXX"
      "IOPlatformUUID" = "00000000-0000-4000-8000-000000000001"
    }
"""


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_the_machine_id_is_read_from_each_os(platform, tmp_path, monkeypatch):
    machine_id_file = tmp_path / "machine-id"
    machine_id_file.write_text("11111111222233334444555555555555\n")
    monkeypatch.setattr(connect, "MACHINE_ID_FILE", machine_id_file)
    monkeypatch.setattr(
        connect.subprocess, "run", lambda argv, **kwargs: SimpleNamespace(stdout=IOREG_OUTPUT, returncode=0)
    )
    registry = {(r"SOFTWARE\Microsoft\Cryptography", "MachineGuid"): "11111111-2222-3333-4444-555555555555"}
    winreg = SimpleNamespace(
        HKEY_LOCAL_MACHINE="HKLM",
        OpenKey=lambda root, path: contextlib.nullcontext(path),
        QueryValueEx=lambda key, name: (registry[(key, name)], 1),
    )
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    monkeypatch.setattr(sys, "platform", platform)

    machine_id = connect._os_machine_id()

    assert (
        machine_id
        == {
            "linux": "11111111222233334444555555555555",
            "darwin": "00000000-0000-4000-8000-000000000001",
            "win32": "11111111-2222-3333-4444-555555555555",
        }[platform]
    )


def test_an_unreadable_machine_id_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(connect, "MACHINE_ID_FILE", tmp_path / "missing")
    monkeypatch.setattr(sys, "platform", "linux")

    assert connect._os_machine_id() is None


def test_a_saved_key_revoked_on_the_server_is_replaced(subscribed, opencode_config):
    config.save_connection(
        Connection(
            key_id="key_0",
            name="jl-devbox-f7a7",
            kind="subscription",
            token="jlsk-revoked",
            tools={"opencode": ToolRecord()},
        )
    )
    subscribed.routes[("GET", "users/api_keys")] = [api_key("key_laptop", "jl-laptop-d934", "subscription")]

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert ("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "subscription"}) in subscribed.calls
    assert config.load_connection().token == "jlsk-new-secret"
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"


def test_switching_to_the_plan_removes_the_prices(unsubscribed, opencode_config):
    unsubscribed.routes[("GET", "models")] = PRICED_CATALOG
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY
    runner.invoke(app, ["connect", "opencode", "--wallet", "--yes"])
    assert "cost" in read_json(opencode_config)["providers"]["jarvislabs"]["models"]["deepseek-v4.1-flash-1017"]
    # The account takes a plan: the switch replaces the wallet key, and the wallet's prices go.
    unsubscribed.routes[("GET", "subscription/usage")] = USAGE
    unsubscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    unsubscribed.routes[("POST", "users/api_keys")] = CREATED_KEY

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert "cost" not in opencode_config.read_text()


def test_a_failed_write_revokes_the_key_it_just_made(subscribed, opencode_config, monkeypatch):
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    failure = PermissionError(13, "Permission denied", str(opencode_config))
    monkeypatch.setattr(connect, "apply_plan", MagicMock(side_effect=failure))

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 1, result.output
    assert "Could not write" in " ".join(result.output.split())
    # The key this run made is revoked, so the account doesn't hold one no tool can use.
    assert any(call[:2] == ("DELETE", "users/api_keys/key_1") for call in subscribed.calls)
    assert config.load_connection() is None


def test_a_failed_rotation_says_the_tools_hold_a_dead_key(subscribed, opencode_config):
    # A tool is connected, so the rotation replaces the key it holds.
    runner.invoke(app, ["connect", "opencode", "--yes"])
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    subscribed.routes[("POST", "users/api_keys")] = APIError(500, "server exploded")

    result = runner.invoke(app, ["connect", "--rotate-key"])

    # main() prints this one line; the point is the message, not a traceback.
    assert isinstance(result.exception, JarvislabsError)
    said = str(result.exception)
    assert "server exploded" in said
    assert "already revoked jl-devbox-f7a7" in said
    assert "dead key" in said


def test_at_the_key_cap_with_no_one_to_ask_connect_lists_the_keys_and_stops(subscribed, opencode_config, monkeypatch):
    monkeypatch.setattr(connect.render, "can_prompt", lambda: False)
    subscribed.routes[("POST", "users/api_keys")] = APIError(
        429, "You have reached the active API key limit. Expire one before creating another."
    )
    subscribed.routes[("GET", "users/api_keys")] = [
        api_key("key_laptop", "jl-laptop-d934", "subscription"),
        api_key("key_prod", "prod"),
    ]

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 1
    output = " ".join(result.output.split())
    assert "jl-laptop-d934 (plan, created 2026-10-01)" in output
    assert "prod (wallet, created 2026-10-01)" in output
    assert "https://jarvislabs.ai/settings/api-keys" in output
    assert key_changes(subscribed) == [("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "subscription"})]


# Neither is a plain yes: one spends wallet money, the other breaks another machine's tools.
@pytest.mark.parametrize(
    ("routes", "message", "changes"),
    [
        (
            {("GET", "subscription/usage"): NotFoundError("This account has no active subscription.")},
            "To pay from your wallet instead, run jl connect --wallet.",
            [],
        ),
        (
            {
                ("POST", "users/api_keys"): APIError(
                    429, "You have reached the active API key limit. Expire one before creating another."
                ),
                ("GET", "users/api_keys"): [api_key("key_laptop", "jl-laptop-d934", "subscription")],
            },
            "jl-laptop-d934 (plan, created 2026-10-01)",
            [("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "subscription"})],
        ),
    ],
    ids=["no-subscription", "key-cap"],
)
def test_yes_still_stops_at_no_subscription_and_the_key_cap(
    subscribed, opencode_config, picker, routes, message, changes
):
    subscribed.routes.update(routes)

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 1
    assert message in " ".join(result.output.split())
    # Stopped without asking, though there's a terminal to ask in.
    assert picker.offered == []
    assert key_changes(subscribed) == changes
    assert not opencode_config.exists()


def test_print_revokes_a_key_of_the_wrong_kind(subscribed):
    subscribed.routes[("POST", "users/api_keys")] = {k: v for k, v in CREATED_KEY.items() if k != "kind"}
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}

    result = runner.invoke(app, ["connect", "--print", "zed"])

    assert result.exit_code == 1
    assert "jlsk-new-secret" not in result.stdout
    assert ("DELETE", "users/api_keys/key_1", None) in subscribed.calls
    assert config.load_connection() is None


def test_print_with_a_new_key_rewrites_the_connected_tools(wallet_machine, opencode_config):
    result = runner.invoke(app, ["connect", "--print", "zed"], input="y\n")

    assert result.exit_code == 0, result.output
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"


def test_print_with_a_new_key_keeps_refreshed_hashes_for_disconnect(subscribed, opencode_config):
    runner.invoke(app, ["connect", "opencode", "--yes"])
    rotated = {**CREATED_KEY, "id": "key_2", "token": "jlsk-rotated"}
    subscribed.routes[("POST", "users/api_keys")] = rotated
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    subscribed.routes[("DELETE", "users/api_keys/key_2")] = {"success": True}

    printed = runner.invoke(app, ["connect", "--print", "zed", "--rotate-key"])

    assert printed.exit_code == 0, printed.output
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-rotated"

    # If the refreshed Written.hashes had been overwritten by the stale pre-refresh connection,
    # disconnect would treat the rotated key as a user edit and refuse to remove the file.
    disconnected = runner.invoke(app, ["disconnect", "opencode", "--yes"])

    assert disconnected.exit_code == 0, disconnected.output
    assert not opencode_config.exists()


def test_rotate_key_without_connected_tools_creates_no_key(subscribed):
    result = runner.invoke(app, ["connect", "--rotate-key"])

    assert result.exit_code == 0, result.output
    assert "No tools are connected, so there is no key to rotate." in said(result)
    assert key_changes(subscribed) == []
    assert subscribed.calls == []
    assert config.load_connection() is None


def test_machine_key_warns_about_dead_key_when_create_exits_after_revoke(subscribed, opencode_config):
    runner.invoke(app, ["connect", "opencode", "--yes"])
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    subscribed.routes[("POST", "users/api_keys")] = {**CREATED_KEY, "id": "key_2", "kind": "payg"}
    subscribed.routes[("DELETE", "users/api_keys/key_2")] = {"success": True}

    result = runner.invoke(app, ["connect", "--rotate-key"])

    assert result.exit_code == 1
    assert "Your connected tools hold a dead key (jl-devbox-f7a7 was already revoked)" in said(result)
