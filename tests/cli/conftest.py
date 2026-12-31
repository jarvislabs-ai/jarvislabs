from __future__ import annotations

import os
import socket
import webbrowser
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import questionary
import typer.rich_utils as rich_utils

from jarvislabs import client as client_module, config
from jarvislabs.cli import connect, render, setup, update
from jarvislabs.config import Connection, ToolRecord
from jarvislabs.exceptions import NotFoundError
from jarvislabs.tools import planner
from jarvislabs.transport import Transport
from tests.cli.helpers import CREATED_KEY, DEEPSEEK, GEMMA, GLM, REPLY, USAGE

ACCOUNT = {
    ("GET", "users/user_info"): {"user_id": "u1", "name": "Ada"},
    ("GET", "users/balance"): {"balance": 12.5, "grants": 0},
    ("GET", "misc/resource_metrics"): {
        "running_instances": 0,
        "paused_instances": 0,
        "running_vms": 0,
        "paused_vms": 0,
        "deployments": 0,
        "filesystems": 0,
    },
    ("GET", "misc/"): {"success": False},
}


@pytest.fixture(autouse=True)
def desktop(monkeypatch):
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")


@pytest.fixture(autouse=True)
def plain_terminal(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setattr(rich_utils, "FORCE_TERMINAL", None)
    monkeypatch.setattr(render.console, "_color_system", None)
    monkeypatch.setattr(render.stdout_console, "_color_system", None)


@pytest.fixture(autouse=True)
def no_vscode(monkeypatch):
    monkeypatch.setattr(connect, "is_vscode_running", lambda: False, raising=False)


@pytest.fixture()
def server(tmp_path, monkeypatch):
    for var in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path))
    installed_bin = tmp_path / "installed-tools"
    installed_bin.mkdir()
    for name in (
        "opencode",
        "kilo",
        "pi",
        "kimi",
        "cline",
        "qwen",
        "copilot",
        "junie",
        "goose",
        "aider",
        "crush",
        "claude",
        "codex",
    ):
        for program in (name, name + ".cmd"):  # .cmd so that Windows finds it too
            (installed_bin / program).write_text("")
            (installed_bin / program).chmod(0o755)
    monkeypatch.setenv("PATH", str(installed_bin) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("JL_API_KEY", "jarvis-key")
    monkeypatch.setenv("JL_NO_UPDATE_CHECK", "1")
    transport = MagicMock(spec=Transport)
    transport.routes = dict(ACCOUNT)
    transport.calls = []
    # Programs jl reads from (crush --version) print nothing, as when they can't run.
    monkeypatch.setattr(planner, "_run_output", lambda argv: "")

    def request(method, path, *, json=None, params=None, files=None, base_url=None):
        transport.calls.append((method, path, json))
        response = transport.routes[(method, path)]
        if isinstance(response, Exception):
            raise response
        return response

    transport.request.side_effect = request
    monkeypatch.setattr(client_module, "Transport", lambda token: transport)
    return transport


@pytest.fixture()
def subscribed(server, monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "devbox")
    monkeypatch.setattr(connect, "_os_machine_id", lambda: "machine-1")
    server.routes[("GET", "users/api_keys")] = [
        {"id": "key_0", "name": "jl-devbox-f7a7", "kind": "subscription"},
        {"id": "key_1", "name": "jl-devbox-f7a7", "kind": "subscription"},
    ]
    server.routes[("GET", "subscription/usage")] = USAGE
    server.routes[("POST", "users/api_keys")] = CREATED_KEY
    server.routes[("GET", "models")] = {"object": "list", "data": [DEEPSEEK, GLM, GEMMA]}
    server.routes[("POST", "chat/completions")] = REPLY
    return server


@pytest.fixture()
def opencode_config(tmp_path):
    path = tmp_path / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    return path


@pytest.fixture()
def up_to_date(monkeypatch):
    monkeypatch.setattr(update, "_is_editable", lambda: False)
    monkeypatch.setattr(update, "_fetch_latest", lambda: update.current_version())
    monkeypatch.setattr(setup, "refresh_skills", lambda: [])


@pytest.fixture()
def unsubscribed(subscribed, monkeypatch):
    subscribed.routes[("GET", "subscription/usage")] = NotFoundError("This account has no active subscription.")
    subscribed.opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *args, **kwargs: subscribed.opened.append(url) or True)
    return subscribed


@pytest.fixture()
def picker(monkeypatch):
    monkeypatch.setattr(connect.render, "can_prompt", lambda: True)
    monkeypatch.setattr(questionary, "confirm", lambda message, **kwargs: SimpleNamespace(ask=lambda: False))
    fake = SimpleNamespace(answers=[], offered=[])

    def select(message, choices, **kwargs):
        fake.offered.append([getattr(c, "value", c) for c in choices if not isinstance(c, questionary.Separator)])
        answer = fake.answers.pop(0)
        return SimpleNamespace(ask=lambda: answer, application=SimpleNamespace())

    monkeypatch.setattr(questionary, "select", select)
    return fake


@pytest.fixture()
def wallet_machine(subscribed, monkeypatch):
    monkeypatch.setattr(connect.render, "can_prompt", lambda: True)
    monkeypatch.setattr(questionary, "confirm", lambda message, **kwargs: SimpleNamespace(ask=lambda: False))
    config.save_connection(
        Connection(
            key_id="key_0",
            name="jl-devbox-f7a7",
            kind="payg",
            token="jlsk-wallet-secret",
            tools={"opencode": ToolRecord()},
        )
    )
    subscribed.routes[("DELETE", "users/api_keys/key_0")] = {"success": True}
    return subscribed
