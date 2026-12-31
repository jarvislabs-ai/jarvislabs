from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
import questionary
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console
from typer.testing import CliRunner

from jarvislabs import config, tools
from jarvislabs.cli import connect, render, setup, update  # noqa: F401
from jarvislabs.cli.app import app
from jarvislabs.config import Connection, ToolRecord
from jarvislabs.exceptions import JarvislabsError
from jarvislabs.tools import planner
from tests.cli.helpers import (
    CREATED_KEY,
    DEEPSEEK,
    GEMMA,
    GLM,
    PRICED_CATALOG,
    WALLET_KEY,
    ctrl_c_at,
    goose_dir,
    key_changes,
    read_json,
    said,
)

runner = CliRunner()


def test_connect_writes_the_provider_models_and_default_into_opencode(subscribed, opencode_config):
    opencode_config.write_text('{\n  "theme": "tokyonight",\n  "model": "anthropic/claude-sonnet-4"\n}\n')

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    provider = written["providers"]["jarvislabs"]
    assert written["theme"] == "tokyonight"
    assert written["model"] == "jarvislabs/deepseek-v4.1-flash-1017"
    assert provider["name"] == "Jarvislabs"
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["settings"] == {"baseURL": "https://models.jarvislabs.net/v1", "apiKey": "jlsk-new-secret"}
    # OpenCode takes video, and a model the catalog doesn't mark as tool-calling gets no tools.
    assert {model_id: (m["name"], m["capabilities"]) for model_id, m in provider["models"].items()} == {
        "deepseek-v4.1-flash-1017": (
            "DeepSeek V4.1 Flash",
            {"tools": True, "input": ["text", "image", "video"], "output": ["text"], "reasoning": {"supported": False}},
        ),
        "glm-5.3": (
            "GLM-5.3",
            {"tools": True, "input": ["text"], "output": ["text"], "reasoning": {"supported": False}},
        ),
        "gemma-3-1b-it": (
            "Gemma 3 1B IT",
            {"tools": False, "input": ["text"], "output": ["text"], "reasoning": {"supported": False}},
        ),
    }
    # The V1 entry stays beside it: OpenCode installs that predate the providers one, and Kilo, read it.
    assert written["provider"]["jarvislabs"]["npm"] == "@ai-sdk/openai-compatible"
    assert written["provider"]["jarvislabs"]["options"] == {
        "baseURL": "https://models.jarvislabs.net/v1",
        "apiKey": "jlsk-new-secret",
    }


def test_each_model_gets_its_context_and_max_output(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    models = read_json(opencode_config)["provider"]["jarvislabs"]["models"]
    # GLM has no max_output_tokens and Gemma's is null: both fall back to a tenth of the context.
    assert {model_id: m["limit"] for model_id, m in models.items()} == {
        "deepseek-v4.1-flash-1017": {"context": 1048576, "output": 65536},
        "glm-5.3": {"context": 230000, "output": 23000},
        "gemma-3-1b-it": {"context": 32768, "output": 3276},
    }


@pytest.mark.parametrize(
    ("args", "default"),
    [([], "jarvislabs/deepseek-v4.1-flash-1017"), (["--model", "glm-5.3"], "jarvislabs/glm-5.3")],
    ids=["recommended", "flag"],
)
def test_the_default_model_is_the_recommended_one_or_the_flag(subscribed, opencode_config, args, default):
    result = runner.invoke(app, ["connect", "opencode", "--yes", *args])

    assert result.exit_code == 0, result.output
    assert read_json(opencode_config)["model"] == default


@pytest.mark.skipif(os.name == "nt", reason="Windows has no owner-only file mode")
def test_written_configs_are_owner_only(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert opencode_config.stat().st_mode & 0o777 == 0o600
    assert config.config_path().stat().st_mode & 0o777 == 0o600


def test_reconnecting_refreshes_models_and_the_default(subscribed, opencode_config):
    runner.invoke(app, ["connect", "opencode", "--yes", "--model", "glm-5.3"])
    subscribed.routes[("GET", "models")] = {"object": "list", "data": [DEEPSEEK, GEMMA]}

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    assert set(written["provider"]["jarvislabs"]["models"]) == {"deepseek-v4.1-flash-1017", "gemma-3-1b-it"}
    assert written["model"] == "jarvislabs/deepseek-v4.1-flash-1017"


def test_an_unknown_model_flag_writes_nothing(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode", "--yes", "--model", "gpt-9"])

    assert result.exit_code == 1
    assert "Unknown model gpt-9" in result.output
    assert not opencode_config.exists()


def test_dry_run_prints_the_preview_and_writes_nothing(subscribed, opencode_config):
    original = '{\n  "model": "anthropic/claude-sonnet-4"\n}\n'
    opencode_config.write_text(original)

    # A "y" waits on stdin: a dry run must stop before it would be read.
    result = runner.invoke(app, ["connect", "opencode", "--dry-run"], input="y\n")

    assert result.exit_code == 0, result.output
    # One row per tool: mark, name, file; what it replaces of the user's on the line under it.
    assert result.stdout.splitlines() == [
        "jl will add the Jarvislabs provider  3 models, default deepseek-v4.1-flash-1017",
        "~ change what is already there",
        "",
        "~ OpenCode  ~/opencode/opencode.json",
        "            replaces anthropic/claude-sonnet-4",
    ]
    assert opencode_config.read_text() == original
    assert not opencode_config.with_name("opencode.json.jl-backup").exists()
    assert not config.config_path().exists()
    assert [call for call in subscribed.calls if call[0] == "POST"] == []


def test_the_first_connect_saves_a_backup_once(subscribed, opencode_config):
    original = '{\n  // my theme\n  "theme": "tokyonight"\n}\n'
    opencode_config.write_text(original)
    backup = opencode_config.with_name("opencode.json.jl-backup")

    first = runner.invoke(app, ["connect", "opencode", "--yes"])
    second = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert backup.read_text() == original
    # Under the tool's row, the home folder as ~.
    assert "✓ OpenCode  added\n            your old config is at ~/opencode/opencode.json.jl-backup\n" in first.output
    assert "jl-backup" not in second.output
    assert config.load_connection().tools["opencode"].backups == (backup,)


def test_declining_the_preview_writes_nothing(subscribed, opencode_config):
    original = '{\n  "model": "anthropic/claude-sonnet-4"\n}\n'
    opencode_config.write_text(original)

    result = runner.invoke(app, ["connect", "opencode"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "Write these changes?" in result.output
    assert opencode_config.read_text() == original
    assert not opencode_config.with_name("opencode.json.jl-backup").exists()


def test_enter_at_the_preview_writes_the_changes(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode"], input="\n")

    assert result.exit_code == 0, result.output
    assert "? Write these changes? (Y/n)" in result.output
    assert read_json(opencode_config)["model"] == "jarvislabs/deepseek-v4.1-flash-1017"


@pytest.mark.parametrize(
    ("args", "question"),
    [(["connect", "opencode"], "Write these changes?"), (["disconnect", "opencode"], "Disconnect OpenCode?")],
    ids=["connect", "disconnect"],
)
def test_no_terminal_stops_with_a_message(subscribed, opencode_config, args, question):
    if args[0] == "disconnect":
        runner.invoke(app, ["connect", "opencode", "--yes"])
    before = opencode_config.read_text() if opencode_config.exists() else None

    # A script: nothing on stdin answers the question.
    result = runner.invoke(app, args)

    assert result.exit_code == 1
    assert f'"{question}" needs an answer: run this in a terminal, or pass --yes.' in " ".join(result.output.split())
    assert (opencode_config.read_text() if opencode_config.exists() else None) == before


def test_a_config_jl_created_never_gets_a_backup(subscribed, opencode_config):
    first = runner.invoke(app, ["connect", "opencode", "--yes"])
    second = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert not opencode_config.with_name("opencode.json.jl-backup").exists()
    assert "jl-backup" not in second.output
    assert config.load_connection().tools["opencode"].created == (opencode_config,)


def test_reconnecting_previews_an_update_of_the_provider(subscribed, opencode_config):
    runner.invoke(app, ["connect", "opencode", "--yes", "--model", "glm-5.3"])

    result = runner.invoke(app, ["connect", "opencode", "--dry-run"])

    assert result.exit_code == 0, result.output
    # jl's own provider entry isn't listed; the default model it set before is.
    assert "~ OpenCode  ~/opencode/opencode.json\n            replaces jarvislabs/glm-5.3\n" in result.stdout


@pytest.fixture()
def terminal(server, tmp_path, monkeypatch):
    """An interactive terminal whose PATH holds only OpenCode.

    Set ``terminal.picked`` (the tool IDs ticked in the picker). The picker's arguments, and the
    server calls made before it, land in ``terminal.picker``; the questions asked in
    ``terminal.asked``. Every yes/no question is answered yes.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("opencode", "opencode.cmd"):  # .cmd so that Windows finds it too
        (bin_dir / name).write_text("")
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    fake = SimpleNamespace(picked=[], picker=None, asked=[])

    def checkbox(message, choices, **kwargs):
        fake.picker = SimpleNamespace(choices=choices, calls_before=list(server.calls), **kwargs)
        return MagicMock(ask=lambda: fake.picked)

    def confirm(message, **kwargs):
        fake.asked.append(message)
        return MagicMock(ask=lambda: True)

    def select(message, choices, **kwargs):
        fake.asked.append(message)
        return MagicMock(ask=lambda: None)

    monkeypatch.setattr(connect.questionary, "checkbox", checkbox)
    monkeypatch.setattr(connect.questionary, "confirm", confirm)
    monkeypatch.setattr(connect.questionary, "select", select)
    return fake


def test_connect_list_names_every_tool(server):
    result = runner.invoke(app, ["connect", "--list"])

    assert result.exit_code == 0, result.output
    for tool in tools.TOOLS:
        assert tool.id in result.output
        assert tool.name in result.output
    # No tool is print-only today, so the legend doesn't explain a label no row shows.
    assert "print only" not in result.output
    # The whole list is data, so a pipe gets the legend too.
    assert "connect      jl writes the config" in result.stdout
    assert server.calls == []


def test_connect_list_says_print_only_only_where_print_works(server):
    result = runner.invoke(app, ["connect", "--list"])

    rows = {line.split()[0]: line for line in result.stdout.splitlines() if line.startswith("  ") and ":" not in line}
    assert rows["zed"].endswith("connect")
    assert rows["opencode"].endswith("connect")


@pytest.mark.parametrize("flags", ([], ["--yes"]), ids=["terminal", "yes"])
def test_connect_never_starts_a_tool(subscribed, opencode_config, terminal, monkeypatch, flags):
    started = []

    def trip(argv, *args, **kwargs):
        started.append(argv)
        raise OSError("jl must start no program here")

    monkeypatch.setattr(subprocess, "call", trip)
    monkeypatch.setattr(subprocess, "Popen", trip)

    result = runner.invoke(app, ["connect", "opencode", *flags], input="y\n")

    assert result.exit_code == 0, result.output
    assert started == []


def ends_with_next_step(result, commands):
    """Assert the run ends with the next actions, after the blank line that separates them from the block above."""
    lines = result.output.splitlines()
    assert lines[-2] == f"Next: {commands}"
    assert lines[-1] == "      start a tool in your project folder"
    assert lines[-3] == ""
    assert "\n\n\nNext:" not in result.output  # one blank line, not two


def test_connect_ends_with_how_to_start_each_tool(subscribed, opencode_config, terminal, tmp_path):
    put_cline_on_path(tmp_path)

    result = runner.invoke(app, ["connect", "opencode", "cline", "--yes"])

    assert result.exit_code == 0, result.output
    ends_with_next_step(result, "opencode  or  cline -i")
    # One result, not two endings: the test is a secondary line, not a second ✓.
    assert "API test passed in " in result.output
    assert "Test request:" not in result.output
    assert not re.search(r"✓ API test passed", result.output)
    assert "Add another tool: jl connect" in said(result)


def test_under_the_installer_another_tool_needs_a_new_terminal(subscribed, opencode_config, monkeypatch):
    # curl | sh runs in a child shell: jl isn't on this window's PATH until a new terminal.
    monkeypatch.setenv("JL_FROM_INSTALLER", "1")

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert "Add another tool later: open a new terminal, then run jl connect" in said(result)
    ends_with_next_step(result, "opencode")


def test_the_picker_ticks_installed_tools_and_lists_coming_soon_last(subscribed, opencode_config, terminal):
    terminal.picked = ["opencode"]

    result = runner.invoke(app, ["connect", "--all", "--yes"])

    assert result.exit_code == 0, result.output
    assert terminal.picker.use_search_filter
    # Asked only once the subscription is known to be active.
    assert ("GET", "subscription/usage", None) in terminal.picker.calls_before
    rows = [(choice.value, choice.checked, choice.disabled) for choice in terminal.picker.choices]
    assert rows[0] == ("opencode", True, None)
    groups = [
        "installed" if checked else "coming soon" if disabled.startswith("coming soon") else "not installed"
        for _, checked, disabled in rows
    ]
    assert groups == sorted(groups, key=["installed", "not installed", "coming soon"].index)
    coming_soon = {value: disabled for value, _, disabled in rows if disabled}
    assert set(coming_soon) >= {"claude-code", "codex", "vscode-copilot", "zed"}
    # The ticked tool is the one connected.
    assert read_json(opencode_config)["model"] == "jarvislabs/deepseek-v4.1-flash-1017"


def test_an_empty_picker_says_how_to_come_back(subscribed, opencode_config, terminal):
    terminal.picked = []

    result = runner.invoke(app, ["connect", "--all"])

    assert result.exit_code == 0, result.output
    assert result.output.endswith("Next: jl connect\n      set up a coding tool when you want\n")
    assert [call for call in subscribed.calls if call[0] == "POST"] == []
    assert not opencode_config.exists()


# Each tool's own install page: jl connect never installs a tool.
OPENCODE_INSTALL = "https://opencode.ai/docs/#install"


PI_INSTALL = "https://pi.dev/docs/latest/quickstart"


KILO_INSTALL = "https://kilo.ai/cli"


CLINE_INSTALL = "https://docs.cline.bot/getting-started/installing-cline#cli"


QWEN_INSTALL = "https://qwenlm.github.io/qwen-code-docs/en/users/quickstart/"


# The real one, before the server fixture replaces it.
REAL_OUTPUT = planner._run_output


def test_no_tool_installed_points_to_install_pages(subscribed, terminal, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))

    result = runner.invoke(app, ["connect"])

    assert result.exit_code == 0, result.output
    assert (
        "! No supported coding tool found Install one, then run jl connect: "
        f"OpenCode {OPENCODE_INSTALL} pi {PI_INSTALL} Kilo {KILO_INSTALL} "
        "Every tool jl knows: jl connect --list "
        "Just installed one? Open a new terminal, then run jl connect."
    ) in said(result)
    assert terminal.picker is None
    # Told before the subscription check: there's nothing to pay for yet.
    assert subscribed.calls == []
    assert not config.config_path().exists()


def test_no_tool_message_says_to_open_a_new_terminal(subscribed, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))

    result = runner.invoke(app, ["connect"])

    assert result.exit_code == 0, result.output
    assert "Just installed one? Open a new terminal, then run jl connect." in said(result)


def test_pi_links_its_quickstart():
    pi = next(tool for tool in tools.TOOLS if tool.id == "pi")

    assert pi.install_url == "https://pi.dev/docs/latest/quickstart"


def test_no_tool_install_rows_show_names_bold_and_urls_accent(subscribed, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, color_system="standard", theme=render.theme)
    monkeypatch.setattr(render, "console", console)

    result = runner.invoke(app, ["connect"])

    assert result.exit_code == 0, result.output
    out = buffer.getvalue()
    assert re.search(r"\x1b\[1mOpenCode  \x1b\[0m", out)
    # Accent and underlined; the terminal also gets OSC 8, so it is clickable.
    assert re.search(r"\x1b\[4;36mhttps://opencode\.ai/docs/#install\x1b\[0m", out)
    assert "\x1b]8;" in out


@pytest.mark.parametrize("args", [[], ["--yes"]], ids=["no-terminal", "no-terminal-yes"])
def test_with_no_terminal_and_no_tool_connect_still_points_to_install_pages(subscribed, tmp_path, monkeypatch, args):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))
    monkeypatch.setattr(render, "can_prompt", lambda: False)

    result = runner.invoke(app, ["connect", *args])

    assert result.exit_code == 0, result.output
    assert f"OpenCode {OPENCODE_INSTALL}" in said(result)
    assert "Name the tools to connect" not in said(result)


@pytest.mark.parametrize("rotate", [False, True], ids=["print", "rotate-key"])
def test_print_and_rotate_key_work_with_no_tool_installed(subscribed, opencode_config, tmp_path, monkeypatch, rotate):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))
    if rotate:
        connection = Connection(
            key_id="key_0",
            name="jl-devbox-f7a7",
            kind="subscription",
            token="jlsk-old",
            tools={"opencode": ToolRecord()},
        )
        config.save_connection(connection)
        subscribed.routes[("DELETE", "users/api_keys/key_0")] = {"success": True}

    result = runner.invoke(app, ["connect", "--rotate-key"] if rotate else ["connect", "--print", "opencode"])

    assert result.exit_code == 0, result.output
    assert "No coding tool found" not in said(result)
    if rotate:
        assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-new-secret"
    else:
        assert "jlsk-new-secret" in result.stdout


def program(folder, name):
    """Put an executable ``name`` in ``folder``, with a .cmd twin so that Windows finds it too."""
    folder.mkdir(parents=True, exist_ok=True)
    for file in (folder / name, folder / f"{name}.cmd"):
        file.write_text("")
        file.chmod(0o755)


# Where each tool's own installer puts it, on PATH only in terminals opened after the install.
@pytest.mark.parametrize(
    ("folder", "env", "name", "tool"),
    [
        # OpenCode's install script: INSTALL_DIR=$HOME/.opencode/bin.
        (".opencode/bin", {}, "opencode", "OpenCode"),
        # Kilo's: INSTALL_DIR=$HOME/.kilo/bin.
        (".kilo/bin", {}, "kilo", "Kilo"),
        # pi's, when no folder of its list is on PATH: ~/.pi/agent/bin.
        (".pi/agent/bin", {}, "pi", "pi"),
        # npm's global packages under nvm's Node.js: $NVM_DIR, else $XDG_CONFIG_HOME/nvm, else ~/.nvm.
        ("my-nvm/versions/node/v24.11.0/bin", {"NVM_DIR": "my-nvm"}, "cline", "Cline"),
        ("nvm/versions/node/v24.11.0/bin", {}, "cline", "Cline"),
        (".nvm/versions/node/v24.11.0/bin", {"XDG_CONFIG_HOME": None}, "cline", "Cline"),
    ],
    ids=["opencode", "kilo", "pi", "nvm-dir", "nvm-xdg-config-home", "nvm-home"],
)
def test_a_tool_in_its_installers_folder_counts_as_installed(
    subscribed, tmp_path, monkeypatch, folder, env, name, tool
):
    # A terminal opened before the install: the folder isn't on its PATH yet.
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))
    monkeypatch.delenv("NVM_DIR", raising=False)
    for var, value in env.items():
        if value is None:
            monkeypatch.delenv(var)
        else:
            monkeypatch.setenv(var, str(tmp_path / value))
    program(tmp_path / folder, name)

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    rows = [re.split(r"\s{2,}", line.strip("│ ")) for line in result.output.splitlines()]
    # An installed tool that isn't connected names the command that connects it.
    assert [row for row in rows if row[0] == tool] == [[tool, "installed", f"jl connect {name}"]]


@pytest.mark.skipif(sys.platform == "win32", reason="nvm runs on macOS and Linux")
def test_reading_a_tools_output_in_nvms_folder_uses_the_node_next_to_it(tmp_path, monkeypatch):
    nvm_bin = tmp_path / ".nvm" / "versions" / "node" / "v26.13.0" / "bin"
    nvm_bin.mkdir(parents=True)
    (nvm_bin / "node").write_text("#!/bin/sh\necho v26.13.0\n")
    (nvm_bin / "crush").write_text("#!/usr/bin/env node\n")
    for name in ("node", "crush"):
        (nvm_bin / name).chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NVM_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    assert planner._run_output(["crush", "--version"]) == "v26.13.0\n"


@pytest.mark.skipif(sys.platform == "win32", reason="nvm runs on macOS and Linux")
def test_a_relative_nvm_dir_finds_an_absolute_path(tmp_path, monkeypatch):
    nvm_bin = tmp_path / ".nvm" / "versions" / "node" / "v26.13.0" / "bin"
    nvm_bin.mkdir(parents=True)
    (nvm_bin / "node").write_text(f"#!/bin/sh\necho ran > {tmp_path / 'node-ran'}\n")
    (nvm_bin / "cline").write_text("#!/usr/bin/env node\n")
    for name in ("node", "cline"):
        (nvm_bin / name).chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NVM_DIR", ".nvm")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    assert planner._find_program("cline") == str(nvm_bin / "cline")


def test_a_vscode_extension_ends_with_how_to_open_vs_code(subscribed, terminal, tmp_path):
    # Kilo's extension is in VS Code, but VS Code's code command isn't on PATH (common on macOS).
    (tmp_path / ".vscode" / "extensions" / "kilocode.kilo-code-1.0.0").mkdir(parents=True)

    result = runner.invoke(app, ["connect", "kilo-vscode", "--yes"])

    assert result.exit_code == 0, result.output
    assert read_json(tmp_path / "kilo" / "kilo.jsonc")
    assert terminal.asked == []
    assert "Next: open VS Code" in said(result)
    assert "start a tool in your project folder" in said(result)


def test_uninstalled_tools_are_disabled_in_the_picker(subscribed, opencode_config, terminal):
    terminal.picked = ["opencode"]

    result = runner.invoke(app, ["connect", "--all", "--yes"])

    assert result.exit_code == 0, result.output
    rows = {choice.value: choice.disabled for choice in terminal.picker.choices}
    assert rows["opencode"] is None
    # questionary shows the reason in brackets, and a disabled row can't be ticked: the command that names
    # where to get the tool.
    assert rows["cline"] == "jl connect cline"
    assert rows["kilo-vscode"] == "jl connect kilo-vscode"
    supported = [tool.id for tool in tools.TOOLS if tool.support == "connect" and tool.id != "opencode"]
    assert [i for i in supported if rows[i] != f"jl connect {i}"] == []


def test_a_named_uninstalled_tool_is_skipped_with_its_page(subscribed, opencode_config, terminal, tmp_path):
    result = runner.invoke(app, ["connect", "cline"])

    # Nothing connected.
    assert result.exit_code == 1, result.output
    assert f"! Cline skipped: not installed Install it from {CLINE_INSTALL}, then run jl connect cline." in said(result)
    assert not (tmp_path / ".cline").exists()
    assert [call for call in subscribed.calls if call[0] == "POST"] == []


@pytest.mark.parametrize(
    ("args", "picked", "on_path"),
    [
        # OpenCode is listed first among suggested tools.
        (["connect"], [], False),
        (["connect", "pi", "--yes"], [], True),
        # A tick that the picker's disabled row refuses, in case it gets through.
        (["connect"], ["pi"], True),
        (["connect", "opencode", "pi", "kilo", "cline"], [], True),
    ],
    ids=["no-tool", "named-missing", "picker", "connected"],
)
def test_connect_never_runs_an_installer(
    subscribed, opencode_config, terminal, tmp_path, monkeypatch, args, picked, on_path
):
    if not on_path:
        monkeypatch.setenv("PATH", str(tmp_path / "nothing-installed"))
    terminal.picked = picked
    # The real one, so that any program jl reads reaches subprocess.
    monkeypatch.setattr(planner, "_run_output", REAL_OUTPUT)
    started, downloaded = [], []

    def popen(argv, *a, **kwargs):
        started.append(argv)
        raise OSError("jl must start no program here")

    def send(self, request, *a, **kwargs):
        downloaded.append(str(request.url))
        raise httpx.ConnectError("jl must download nothing here")

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(httpx.Client, "send", send)

    result = runner.invoke(app, args, input="y\n")

    assert result.exit_code in (0, 1), result.output
    assert started == []
    assert downloaded == []


def test_every_cli_tool_has_an_install_page():
    cli = [tool for tool in tools.TOOLS if tool.kind == "cli" and tool.support == "connect"]

    assert [tool.id for tool in cli if not (tool.install_url or "").startswith("https://")] == []


@pytest.mark.parametrize(
    ("tool", "step", "config_file"),
    [
        ("kilo-vscode", "code --install-extension kilocode.kilo-code --pre-release", "kilo/kilo.jsonc"),
        ("cline-vscode", "code --install-extension saoudrizwan.claude-dev", ".cline/data/settings/providers.json"),
    ],
)
def test_a_missing_extension_gets_its_install_step_and_no_install(
    subscribed, terminal, tmp_path, tool, step, config_file
):
    result = runner.invoke(app, ["connect", tool, "--yes"])

    # Nothing connected.
    assert result.exit_code == 1, result.output
    assert step in said(result)
    assert f"then run jl connect {tool}" in said(result)
    assert not (tmp_path / config_file).exists()
    # Nothing to connect, so no key is created either.
    assert ("POST", "users/api_keys") not in {call[:2] for call in subscribed.calls}

    # Once the extension is in VS Code's extensions folder, jl connects it.
    extension = step.split()[2]
    (tmp_path / ".vscode" / "extensions" / f"{extension}-1.0.0").mkdir(parents=True)

    result = runner.invoke(app, ["connect", tool, "--yes"])

    assert result.exit_code == 0, result.output
    assert read_json(tmp_path / config_file)


def test_a_missing_tool_doesnt_stop_the_other_tools(subscribed, opencode_config, terminal):
    # Yes to the preview.
    result = runner.invoke(app, ["connect", "opencode", "qwen"], input="y\n")

    assert result.exit_code == 0, result.output
    assert read_json(opencode_config)["model"] == "jarvislabs/deepseek-v4.1-flash-1017"
    assert set(config.load_connection().tools) == {"opencode"}
    assert "API test passed in" in said(result)


def test_a_skipped_tool_links_its_install_page(subscribed, opencode_config, terminal):
    result = runner.invoke(app, ["connect", "opencode", "qwen", "--yes"])

    assert result.exit_code == 0, result.output
    # The reason ends the headline; what to do is the hint under it.
    assert "! Qwen Code skipped: not installed\n  Install it from " in result.output
    assert f"Install it from {QWEN_INSTALL}, then run jl connect qwen." in said(result)


def test_skipped_tools_are_listed_with_their_reason(subscribed, opencode_config, terminal):
    # Yes to the preview.
    result = runner.invoke(app, ["connect", "opencode", "cline", "kilo-vscode", "qwen"], input="y\n")

    assert result.exit_code == 0, result.output
    # One block before the preview, in the order named.
    summary = (
        f"! Cline skipped: not installed Install it from {CLINE_INSTALL}, then run jl connect cline. "
        "! Kilo (VS Code) skipped: the extension isn't installed Install it with code --install-extension "
        "kilocode.kilo-code --pre-release, then run jl connect kilo-vscode. "
        f"! Qwen Code skipped: not installed Install it from {QWEN_INSTALL}, then run jl connect qwen. "
        "jl will add the Jarvislabs provider"
    )
    assert summary in said(result)


def test_a_dry_run_lists_the_skipped_tools(subscribed, opencode_config, terminal):
    result = runner.invoke(app, ["connect", "opencode", "qwen", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert f"! Qwen Code skipped: not installed Install it from {QWEN_INSTALL}, then run jl connect qwen." in said(
        result
    )


def test_without_a_terminal_a_skipped_tool_and_nothing_connected_exits_1(
    subscribed, opencode_config, terminal, monkeypatch
):
    monkeypatch.setattr(render, "can_prompt", lambda: False)

    # Nothing on stdin, so the preview question reads no answer.
    result = runner.invoke(app, ["connect", "opencode", "cline"])

    assert result.exit_code == 1, result.output
    assert f"! Cline skipped: not installed Install it from {CLINE_INSTALL}, then run jl connect cline." in said(result)
    assert not opencode_config.exists()


def fake_windows_registry(monkeypatch, paths):
    """Fake Windows' os.name and winreg, whose Path value is paths[(root, key name)]."""
    winreg = SimpleNamespace(
        HKEY_CURRENT_USER="HKCU",
        HKEY_LOCAL_MACHINE="HKLM",
        OpenKey=lambda root, path: contextlib.nullcontext((root, path)),
        QueryValueEx=lambda key, name: (paths[key], 1),
    )
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    monkeypatch.setattr(planner.os, "name", "nt")
    # Only planner sees Windows: shutil.which on this OS would break under a global sys.platform.
    monkeypatch.setattr(planner, "sys", SimpleNamespace(platform="win32"))


MACHINE_ENVIRONMENT = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"


def test_windows_finds_a_tool_on_the_registry_path(tmp_path, monkeypatch):
    # A terminal opened before Node.js's installer ran keeps its old PATH; the registry has the new one.
    nodejs = tmp_path / "nodejs"
    program(nodejs, "kilo")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "old-terminal"))
    fake_windows_registry(
        monkeypatch,
        {
            ("HKCU", "Environment"): r"%APPDATA%/npm",
            ("HKLM", MACHINE_ENVIRONMENT): str(nodejs),
        },
    )

    assert planner._find_program("kilo") == str(nodejs / "kilo")


def test_windows_reads_a_tools_output_with_the_registry_path(tmp_path, monkeypatch):
    nodejs = tmp_path / "nodejs"
    npm = tmp_path / "npm"
    nodejs.mkdir()
    program(npm, "kilo")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "old-terminal"))
    fake_windows_registry(
        monkeypatch,
        {
            ("HKCU", "Environment"): r"%APPDATA%/npm",
            ("HKLM", MACHINE_ENVIRONMENT): str(nodejs),
        },
    )
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=b"0.99.0\n")

    monkeypatch.setattr(planner.subprocess, "run", run)

    assert planner._run_output(["kilo", "--version"]) == "0.99.0\n"

    ((argv, kwargs),) = calls
    assert argv == [str(npm / "kilo"), "--version"]
    # node is in the machine folder, the .cmd in the user one: the tool read needs both.
    assert str(nodejs) in kwargs["env"]["PATH"]
    assert str(npm) in kwargs["env"]["PATH"]


def test_a_programs_output_is_read_as_utf8_whatever_the_code_page(monkeypatch):
    # Go programs print UTF-8; Windows' ANSI code page (here cp1252) can't decode the "Á" of a profile folder.
    printed = "crush version 0.99.0 (C:\\Users\\Álvaro)\n".encode()

    def run(argv, **kwargs):
        stdout = printed.decode("cp1252") if kwargs.get("text") else printed
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(subprocess, "run", run)

    assert planner._run_output(["crush", "--version"]) == "crush version 0.99.0 (C:\\Users\\Álvaro)\n"


def test_ctrl_c_in_the_picker_aborts_with_130(subscribed, monkeypatch):
    # questionary answers None to Ctrl-C.
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    monkeypatch.setattr(questionary, "checkbox", lambda *args, **kwargs: SimpleNamespace(ask=lambda: None))

    result = runner.invoke(app, ["connect"])

    assert result.exit_code == 130, result.output
    assert [call for call in subscribed.calls if call[0] == "POST"] == []


def test_a_single_installed_tool_skips_the_picker(subscribed, terminal):
    result = runner.invoke(app, ["connect", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert terminal.picker is None
    assert "OpenCode is the only installed tool" in result.output


def test_the_picker_connects_the_ticks_without_asking_again(subscribed, monkeypatch):
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda message, choices, **kwargs: SimpleNamespace(ask=lambda: ["opencode", "pi"]),
    )
    # The picker's Enter is the answer; there is no second "Connect these 2?".
    monkeypatch.setattr(questionary, "confirm", lambda *args, **kwargs: pytest.fail("asked again"))

    result = runner.invoke(app, ["connect", "--dry-run"])

    assert result.exit_code == 0, result.output
    previewed = [line.split()[1] for line in result.stdout.splitlines() if line.startswith("+ ") and "~/" in line]
    assert previewed == ["OpenCode", "pi"]


def test_yes_writes_without_another_question(subscribed, monkeypatch):
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    monkeypatch.setattr(questionary, "checkbox", lambda message, choices, **kwargs: SimpleNamespace(ask=lambda: ["pi"]))
    monkeypatch.setattr(questionary, "confirm", lambda message, **kwargs: pytest.fail(f"asked {message!r}"))

    result = runner.invoke(app, ["connect", "--dry-run", "--yes"])

    assert result.exit_code == 0, result.output
    assert "+ pi  ~/.pi/agent/models.json, settings.json" in result.output


@pytest.fixture
def screen(monkeypatch):
    """The real picker, drawn into the returned buffer; Enter accepts the ticked rows."""
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    screen = io.StringIO()
    real_checkbox = questionary.checkbox

    def checkbox(*args, **kwargs):
        size = Size(rows=60, columns=200)
        with create_pipe_input() as keys:
            keys.send_text("\r")
            output = Vt100_Output(screen, lambda: size, term="dumb")
            answer = real_checkbox(*args, input=keys, output=output, **kwargs).ask()
        return SimpleNamespace(ask=lambda: answer)

    monkeypatch.setattr(questionary, "checkbox", checkbox)
    return screen


def _drawn(screen: io.StringIO) -> str:
    """Return what was drawn on the screen, without its escape codes."""
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", screen.getvalue())


def test_a_coming_soon_row_shows_its_docs_link_in_one_pair_of_brackets(subscribed, screen):
    result = runner.invoke(app, ["connect", "--all", "--dry-run"])

    assert result.exit_code == 0, result.output
    drawn = _drawn(screen)
    assert "Coming soon: jl connect <id> links its docs" in drawn
    assert "- VS Code Copilot (jl connect vscode-copilot)" in drawn
    assert "- Claude Code (jl connect claude-code)" in drawn
    assert "((" not in drawn


def test_the_picker_says_space_ticks_and_enter_continues(subscribed, screen):
    result = runner.invoke(app, ["connect", "--dry-run"])

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in _drawn(screen).splitlines()]
    assert "Space toggles · Enter continues · type to filter" in lines


def test_the_picker_uses_ascii_separators_when_marks_are_ascii(subscribed, screen, monkeypatch):
    monkeypatch.setattr(render, "MARKS", render.ASCII_MARKS)

    result = runner.invoke(app, ["connect", "--dry-run"])

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in _drawn(screen).splitlines()]
    assert "Space toggles | Enter continues | type to filter" in lines


def test_connect_opens_with_a_heading_for_the_phase(subscribed, opencode_config, monkeypatch):
    monkeypatch.setenv("JL_FROM_INSTALLER", "1")
    result = runner.invoke(app, ["connect", "opencode", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert result.stderr.startswith("\nCONNECT TOOLS")
    assert "Sets up the Jarvislabs provider in your coding tools." in result.stderr


def test_standalone_connect_opens_with_the_same_heading(subscribed, opencode_config):
    result = runner.invoke(app, ["connect", "opencode", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert result.stderr.startswith("\nCONNECT TOOLS")
    assert "Sets up the Jarvislabs provider in your coding tools." in result.stderr


@pytest.mark.parametrize("question", ["picker", "preview"])
def test_ctrl_c_aborts_with_130(subscribed, opencode_config, terminal, monkeypatch, question):
    # questionary's questions answer None to Ctrl-C.
    terminal.picked = None
    if question == "preview":
        ctrl_c_at(monkeypatch, "Write these changes?")

    # The picker opens only when no tool is named.
    result = runner.invoke(app, ["connect", "--all"] if question == "picker" else ["connect", "opencode"], input="y\n")

    assert result.exit_code == 130, result.output
    assert not opencode_config.exists()


def test_a_single_tool_ends_with_its_start_command(subscribed, opencode_config, terminal):
    # Yes to the preview.
    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    ends_with_next_step(result, "opencode")
    assert "API test passed in " in result.output
    assert "Test request:" not in result.output
    assert not re.search(r"✓ API test passed", result.output)


@pytest.mark.parametrize("in_terminal", [True, False], ids=["terminal", "no-terminal"])
def test_several_tools_not_started_get_one_line(
    subscribed, opencode_config, terminal, tmp_path, monkeypatch, in_terminal
):
    put_cline_on_path(tmp_path)
    monkeypatch.setattr(render, "can_prompt", lambda: in_terminal)

    # In a terminal, yes to the preview; without one, --yes answers it.
    result = runner.invoke(app, ["connect", "opencode", "cline", *([] if in_terminal else ["--yes"])], input="y\n")

    assert result.exit_code == 0, result.output
    ends_with_next_step(result, "opencode  or  cline -i")


def test_a_two_tool_connect_fits_one_screen(subscribed, opencode_config, terminal, tmp_path):
    put_cline_on_path(tmp_path)

    result = runner.invoke(app, ["connect", "opencode", "cline", "--yes"])

    assert result.exit_code == 0, result.output
    # DESIGN.md rule 42: the default success view is one screen. This counts every line a 2-tool connect prints
    # (16 lines here), so one extra line of ceremony fails the budget rather than drifting silently.
    assert len(result.output.splitlines()) <= 20, result.output


def test_connect_yes_help_names_what_it_does(server):
    result = runner.invoke(app, ["connect", "--help"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    shown = " ".join(result.output.replace("│", " ").split())
    assert (
        "Answer yes to every question: write the changes, and move this machine from the wallet to your plan."
    ) in shown
    assert "jl connect opencode --model glm-5.4" in shown


def put_cline_on_path(tmp_path):
    for name in ("cline", "cline.cmd"):  # .cmd so that Windows finds it too
        (tmp_path / "bin" / name).write_text("")
        (tmp_path / "bin" / name).chmod(0o755)


def connect_before(terminal, *names):
    """Connect ``names`` in an earlier run."""
    result = runner.invoke(app, ["connect", *names, "--yes"])
    assert result.exit_code == 0, result.output
    terminal.asked.clear()


def test_a_repeat_connect_with_nothing_to_change_says_already_connected(subscribed, opencode_config, terminal):
    connect_before(terminal, "opencode")

    result = runner.invoke(app, ["connect"])

    assert result.exit_code == 0, result.output
    assert "OpenCode is already connected" in said(result)
    assert "jl status" in said(result)
    assert "jl disconnect <tool>" in said(result)
    assert "jl disconnect opencode" not in said(result)
    assert terminal.picker is None


def test_a_wallet_key_on_a_subscribed_account_is_not_up_to_date(subscribed, opencode_config, terminal):
    connect_before(terminal, "opencode")
    config.save_connection(dataclasses.replace(config.load_connection(), kind="payg"))

    result = runner.invoke(app, ["connect"])

    assert "up to date" not in said(result)


def test_a_revoked_key_is_not_up_to_date(subscribed, opencode_config, terminal):
    connect_before(terminal, "opencode")
    subscribed.routes[("GET", "users/api_keys")] = []

    result = runner.invoke(app, ["connect"])

    assert "up to date" not in said(result)


def test_a_new_installed_tool_still_opens_the_picker(subscribed, opencode_config, terminal, tmp_path):
    connect_before(terminal, "opencode")
    program(tmp_path / "bin", "kilo")
    terminal.picked = ["kilo"]

    result = runner.invoke(app, ["connect", "--yes"])

    assert result.exit_code == 0, result.output
    assert terminal.picker is not None
    assert (tmp_path / "kilo" / "kilo.jsonc").exists()


def test_a_changed_config_still_runs_the_flow(subscribed, opencode_config, terminal):
    connect_before(terminal, "opencode")
    opencode_config.write_text('{\n  "theme": "tokyonight"\n}\n')
    terminal.picked = ["opencode"]

    result = runner.invoke(app, ["connect", "--yes"])

    assert result.exit_code == 0, result.output
    assert terminal.picker is None
    assert read_json(opencode_config)["model"] == "jarvislabs/deepseek-v4.1-flash-1017"


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("opencod", "Unknown tool opencod. See every tool ID: jl connect --list"),
        ("claude-code", "Claude Code is coming soon: see https://docs.jarvislabs.ai/coding-plan"),
    ],
    ids=["typo", "coming-soon"],
)
def test_a_tool_jl_cant_connect_stops_before_any_server_call(server, name, message):
    result = runner.invoke(app, ["connect", name, "--yes"])

    assert result.exit_code == 1
    assert message in " ".join(result.output.split())
    assert server.calls == []


def test_amp_is_an_unknown_tool(server):
    result = runner.invoke(app, ["connect", "amp", "--yes"])

    assert result.exit_code == 1
    assert "Unknown tool amp." in said(result)
    assert server.calls == []


@pytest.mark.parametrize("args", [["update"], ["update", "--skills-only"]], ids=["up-to-date", "after-upgrade"])
def test_update_refreshes_connected_tools(subscribed, opencode_config, up_to_date, args):
    runner.invoke(app, ["connect", "opencode", "--yes", "--model", "glm-5.3"])
    qwen = {**GLM, "id": "qwen3.6-coder", "name": "Qwen3.6 Coder"}
    subscribed.routes[("GET", "models")] = {"object": "list", "data": [DEEPSEEK, GLM, qwen]}

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    assert set(written["provider"]["jarvislabs"]["models"]) == {"deepseek-v4.1-flash-1017", "glm-5.3", "qwen3.6-coder"}
    # The default the user chose at connect stays.
    assert written["model"] == "jarvislabs/glm-5.3"
    assert "Refreshed OpenCode" in result.output
    # jl created the file, so a refresh backs nothing up.
    assert not opencode_config.with_name("opencode.json.jl-backup").exists()


@pytest.mark.parametrize(
    ("users_default", "catalog", "expected", "warning"),
    [
        ("anthropic/claude-sonnet-4", [DEEPSEEK, GEMMA], "anthropic/claude-sonnet-4", None),
        (
            "jarvislabs/glm-5.3",
            [DEEPSEEK, GEMMA],
            "jarvislabs/deepseek-v4.1-flash-1017",
            "glm-5.3 is no longer offered, so OpenCode's default model is now deepseek-v4.1-flash-1017",
        ),
    ],
    ids=["another-provider", "jarvislabs-model-dropped"],
)
def test_update_keeps_the_users_default_model(
    subscribed, opencode_config, up_to_date, users_default, catalog, expected, warning
):
    runner.invoke(app, ["connect", "opencode", "--yes"])
    written = read_json(opencode_config)
    opencode_config.write_text(json.dumps({**written, "model": users_default}))
    subscribed.routes[("GET", "models")] = {"object": "list", "data": catalog}

    result = runner.invoke(app, ["update"])

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    assert set(written["provider"]["jarvislabs"]["models"]) == {"deepseek-v4.1-flash-1017", "gemma-3-1b-it"}
    assert written["model"] == expected
    if warning:
        assert warning in " ".join(result.output.split())


def test_print_shows_the_config_with_the_key_filled_in(subscribed, tmp_path, monkeypatch):
    result = runner.invoke(app, ["connect", "--print", "zed"])

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert "settings.json" in out.splitlines()[0]
    settings = json.loads(out[out.index("{") : out.rindex("}") + 1])
    provider = settings["language_models"]["openai_compatible"]["Jarvislabs"]
    assert provider["api_url"] == "https://models.jarvislabs.net/v1"
    # Zed requires all four capability fields once the object is there, or it drops the provider;
    # parallel tool calls follow tool calling, which the Models API answers with several at once.
    assert [(m["name"], m["max_tokens"], m["capabilities"]) for m in provider["available_models"]] == [
        (
            "deepseek-v4.1-flash-1017",
            1048576,
            {"tools": True, "images": True, "parallel_tool_calls": True, "prompt_cache_key": False},
        ),
        ("glm-5.3", 230000, {"tools": True, "images": False, "parallel_tool_calls": True, "prompt_cache_key": False}),
        (
            "gemma-3-1b-it",
            32768,
            {"tools": False, "images": False, "parallel_tool_calls": False, "prompt_cache_key": False},
        ),
    ]
    assert settings["agent"]["default_model"] == {"provider": "Jarvislabs", "model": "deepseek-v4.1-flash-1017"}
    assert "jlsk-new-secret" in out
    # Printing writes no tool file, and records the tool so jl status shows it.
    assert not list(tmp_path.rglob("settings.json"))
    assert config.load_connection().tools == {"zed": ToolRecord()}


def test_connect_writes_goose_aider_and_crush_in_their_formats(subscribed, tmp_path):
    goose = goose_dir(tmp_path)
    goose.mkdir(parents=True)
    (goose / "config.yaml").write_text(
        "# Model\nactive_provider: anthropic\nproviders:\n  anthropic:\n    enabled: true\n"
        "    model: claude-sonnet-4-5\n    configured: true\nGOOSE_MODE: smart_approve\n"
    )
    (goose / "secrets.yaml").write_text("ANTHROPIC_API_KEY: sk-ant-1\n")
    (tmp_path / ".aider.conf.yml").write_text("# Aider\nmodel: gpt-4o\ndark-mode: true\n")
    crushrc = tmp_path / "crush" / "crushrc"
    crushrc.parent.mkdir()
    crushrc.write_text("option progress false\n")

    result = runner.invoke(app, ["connect", "goose", "aider", "crush", "--yes"])

    assert result.exit_code == 0, result.output
    assert read_json(goose / "custom_providers" / "jarvislabs.json") == {
        "name": "jarvislabs",
        "engine": "openai",
        "display_name": "Jarvislabs",
        "base_url": "https://models.jarvislabs.net/v1/chat/completions",
        "models": [
            {
                "name": "deepseek-v4.1-flash-1017",
                "context_limit": 1048576,
                "supports_vision": True,
                "request_params": {"max_tokens": 65536},
            },
            {
                "name": "glm-5.3",
                "context_limit": 230000,
                "supports_vision": False,
                "request_params": {"max_tokens": 23000},
            },
            {
                "name": "gemma-3-1b-it",
                "context_limit": 32768,
                "supports_vision": False,
                "request_params": {"max_tokens": 3276},
            },
        ],
        "dynamic_models": False,
        "supports_streaming": True,
        # The key rides in the provider's own headers, so Goose needn't find it in its keyring.
        "requires_auth": False,
        "headers": {"Authorization": "Bearer jlsk-new-secret"},
    }
    assert (goose / "config.yaml").read_text() == (
        "# Model\nactive_provider: jarvislabs\nproviders:\n  anthropic:\n    enabled: true\n"
        "    model: claude-sonnet-4-5\n    configured: true\n  jarvislabs:\n    enabled: true\n"
        "    model: deepseek-v4.1-flash-1017\n    configured: true\nGOOSE_MODE: smart_approve\n"
    )
    assert (goose / "secrets.yaml").read_text() == "ANTHROPIC_API_KEY: sk-ant-1\n"
    assert (tmp_path / ".aider.conf.yml").read_text() == (
        "# Aider\nmodel: openai/deepseek-v4.1-flash-1017\ndark-mode: true\n"
        "openai-api-base: https://models.jarvislabs.net/v1\nopenai-api-key: jlsk-new-secret\n"
    )
    assert read_json(tmp_path / ".aider.model.metadata.json") == {
        "openai/deepseek-v4.1-flash-1017": {
            "max_input_tokens": 1048576,
            "max_output_tokens": 65536,
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_vision": True,
        },
        "openai/glm-5.3": {
            "max_input_tokens": 230000,
            "max_output_tokens": 23000,
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_vision": False,
        },
        "openai/gemma-3-1b-it": {
            "max_input_tokens": 32768,
            "max_output_tokens": 3276,
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_vision": False,
        },
    }
    assert crushrc.read_text() == (
        "option progress false\n"
        "# >>> jl >>>\n"
        "provider add jarvislabs --type completions --name Jarvislabs"
        " --base-url https://models.jarvislabs.net/v1 --api-key jlsk-new-secret\n"
        "model add jarvislabs/deepseek-v4.1-flash-1017 --name 'DeepSeek V4.1 Flash'"
        " --context-window 1048576 --default-max-tokens 65536 --supports-images true\n"
        "model add jarvislabs/glm-5.3 --name GLM-5.3 --context-window 230000 --default-max-tokens 23000"
        " --supports-images false\n"
        "model add jarvislabs/gemma-3-1b-it --name 'Gemma 3 1B IT' --context-window 32768"
        " --default-max-tokens 3276 --supports-images false\n"
        "model large jarvislabs/deepseek-v4.1-flash-1017\n"
        "model small jarvislabs/deepseek-v4.1-flash-1017\n"
        "# <<< jl <<<\n"
    )


def test_an_unreadable_yaml_config_skips_the_tool_and_writes_nothing(subscribed, tmp_path):
    aider_config = tmp_path / ".aider.conf.yml"
    aider_config.write_text("model: [gpt-4o\n")

    result = runner.invoke(app, ["connect", "aider"])

    # Nothing connected.
    assert result.exit_code == 1, result.output
    assert "! Aider skipped Can't read" in " ".join(result.output.split())
    assert aider_config.read_text() == "model: [gpt-4o\n"
    assert not (tmp_path / ".aider.model.metadata.json").exists()


def test_goose_sends_each_models_default_effort(subscribed, tmp_path):
    subscribed.routes[("GET", "models")] = {
        "object": "list",
        "data": [
            {
                **DEEPSEEK,
                "thinking": {"supported": True, "supported_efforts": ["low", "high", "max"], "default_effort": "high"},
            },
            {**GEMMA, "thinking": {"supported": True, "supported_efforts": []}},
        ],
    }
    goose = goose_dir(tmp_path)
    goose.mkdir(parents=True)

    result = runner.invoke(app, ["connect", "goose", "--yes"])

    assert result.exit_code == 0, result.output
    # Goose sends request_params verbatim with every request for the model, whichever of them
    # the user picks; max_tokens is always there, and the effort joins it where the model has one.
    models = {m["name"]: m for m in read_json(goose / "custom_providers" / "jarvislabs.json")["models"]}
    assert models["deepseek-v4.1-flash-1017"]["request_params"] == {
        "max_tokens": 65536,
        "reasoning_effort": "high",
    }
    assert models["gemma-3-1b-it"]["request_params"] == {"max_tokens": 3276}


def test_aider_pins_each_models_default_effort_beside_the_users_own(subscribed, tmp_path):
    subscribed.routes[("GET", "models")] = {
        "object": "list",
        "data": [
            {
                **DEEPSEEK,
                "thinking": {"supported": True, "supported_efforts": ["low", "high", "max"], "default_effort": "high"},
            },
            {**GLM, "thinking": {"supported": True, "supported_efforts": ["medium"]}},
            {**GEMMA, "thinking": {"supported": True, "supported_efforts": []}},
        ],
    }
    settings = tmp_path / ".aider.model.settings.yml"
    settings.write_text(
        "# Mine\n- name: openai/gpt-4o\n  extra_params:\n    extra_body:\n      reasoning_effort: high\n"
    )

    result = runner.invoke(app, ["connect", "aider", "--yes"])

    assert result.exit_code == 0, result.output
    written = settings.read_text()
    # The user's own entry stays; jl's sit in a marked block, one per model, each with its
    # output limit and the effort where the model has one.
    assert "- name: openai/gpt-4o" in written
    assert (
        "- name: openai/deepseek-v4.1-flash-1017\n  extra_params:\n    max_tokens: 65536\n"
        "    extra_body:\n      reasoning_effort: high" in written
    )
    assert (
        "- name: openai/glm-5.3\n  extra_params:\n    max_tokens: 23000\n"
        "    extra_body:\n      reasoning_effort: medium" in written
    )
    assert "- name: openai/gemma-3-1b-it\n  extra_params:\n    max_tokens: 3276" in written


def test_crush_carries_the_default_models_effort_on_its_slots(subscribed, tmp_path):
    subscribed.routes[("GET", "models")] = {
        "object": "list",
        "data": [
            {
                **DEEPSEEK,
                "thinking": {"supported": True, "supported_efforts": ["low", "high", "max"], "default_effort": "high"},
            },
            {**GEMMA, "thinking": {"supported": True, "supported_efforts": []}},
        ],
    }
    crushrc = tmp_path / "crush" / "crushrc"
    crushrc.parent.mkdir()

    result = runner.invoke(app, ["connect", "crush", "--yes"])

    assert result.exit_code == 0, result.output
    written = crushrc.read_text()
    # Only the slot lines carry the effort: model add takes no provider options, and a
    # provider-level one would send a single effort for every model.
    assert (
        'model large jarvislabs/deepseek-v4.1-flash-1017 --provider-options \'{"reasoning_effort": "high"}\'\n'
        in written
    )
    assert (
        'model small jarvislabs/deepseek-v4.1-flash-1017 --provider-options \'{"reasoning_effort": "high"}\'\n'
        in written
    )
    assert "--provider-options" not in written.split("model large")[0]

    # A default model without efforts gets the bare slots.
    result = runner.invoke(app, ["connect", "crush", "--yes", "--model", "gemma-3-1b-it"])
    assert result.exit_code == 0, result.output
    assert "model large jarvislabs/gemma-3-1b-it\n" in crushrc.read_text()


def test_update_refreshes_goose_aider_and_crush_and_keeps_their_default(subscribed, tmp_path, up_to_date):
    runner.invoke(app, ["connect", "goose", "aider", "crush", "--yes", "--model", "glm-5.3"])
    qwen = {**GLM, "id": "qwen3.6-coder", "name": "Qwen3.6 Coder"}
    subscribed.routes[("GET", "models")] = {"object": "list", "data": [DEEPSEEK, GLM, qwen]}

    result = runner.invoke(app, ["update"])

    assert result.exit_code == 0, result.output
    goose = goose_dir(tmp_path)
    goose_models = read_json(goose / "custom_providers" / "jarvislabs.json")["models"]
    assert [m["name"] for m in goose_models] == ["deepseek-v4.1-flash-1017", "glm-5.3", "qwen3.6-coder"]
    assert "    model: glm-5.3\n" in (goose / "config.yaml").read_text()
    assert set(read_json(tmp_path / ".aider.model.metadata.json")) >= {"openai/qwen3.6-coder"}
    assert "model: openai/glm-5.3\n" in (tmp_path / ".aider.conf.yml").read_text()
    crushrc = (tmp_path / "crush" / "crushrc").read_text()
    assert "model add jarvislabs/qwen3.6-coder " in crushrc
    assert "model large jarvislabs/glm-5.3\nmodel small jarvislabs/glm-5.3\n" in crushrc


def test_update_leaves_goose_alone_when_another_provider_is_active(subscribed, tmp_path, up_to_date):
    runner.invoke(app, ["connect", "goose", "--yes", "--model", "glm-5.3"])
    config_yaml = goose_dir(tmp_path) / "config.yaml"
    config_yaml.write_text(config_yaml.read_text().replace("active_provider: jarvislabs", "active_provider: anthropic"))
    subscribed.routes[("GET", "models")] = {"object": "list", "data": [DEEPSEEK, GEMMA]}

    result = runner.invoke(app, ["update"])

    assert result.exit_code == 0, result.output
    assert "active_provider: anthropic\n" in config_yaml.read_text()
    assert "no longer offered" not in result.output


def test_print_shows_crushs_block_with_the_key(subscribed, tmp_path):
    result = runner.invoke(app, ["connect", "--print", "crush"])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert "crushrc" in lines[0]
    assert lines[1:3] == [
        "# >>> jl >>>",
        "provider add jarvislabs --type completions --name Jarvislabs"
        " --base-url https://models.jarvislabs.net/v1 --api-key jlsk-new-secret",
    ]
    assert not (tmp_path / "crush" / "crushrc").exists()


def crush_says(monkeypatch, version):
    """Make ``crush --version`` print ``version``, as Crush does when its output isn't a terminal."""
    monkeypatch.setattr(planner, "_run_output", lambda argv: version if argv == ["crush", "--version"] else "")


def test_an_old_crush_is_skipped_with_its_version(subscribed, tmp_path, monkeypatch):
    # winget's Crush: it ignores the provider type jl writes, which is new in Crush 0.99.0.
    crush_says(monkeypatch, "crush version 0.98.1\n")

    result = runner.invoke(app, ["connect", "crush", "aider", "--yes"])

    assert result.exit_code == 0, result.output
    assert (
        "! Crush skipped Crush 0.98.1 is too old for jl's setup: update it to 0.99.0 or later, then run jl connect crush."
    ) in " ".join(result.output.split())
    assert not (tmp_path / "crush" / "crushrc").exists()
    assert set(config.load_connection().tools) == {"aider"}


def test_crush_0_99_0_is_connected(subscribed, tmp_path, monkeypatch):
    # Built from Crush's AUR recipe, whose version starts with a v.
    crush_says(monkeypatch, "crush version v0.99.0\n")

    result = runner.invoke(app, ["connect", "crush", "--yes"])

    assert result.exit_code == 0, result.output
    assert "provider add jarvislabs --type completions" in (tmp_path / "crush" / "crushrc").read_text()


def test_crush_is_checked_once_per_connect(subscribed, tmp_path, monkeypatch):
    # Crush updated to... an older one while jl runs: the answer jl checked before the preview stands.
    answers = iter(["crush version 0.99.0\n", "crush version 0.98.1\n"])
    monkeypatch.setattr(planner, "_run_output", lambda argv: next(answers) if argv == ["crush", "--version"] else "")

    result = runner.invoke(app, ["connect", "crush", "--yes"])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "crush" / "crushrc").exists()


CRUSH = next(tool for tool in tools.TOOLS if tool.id == "crush")


@pytest.mark.parametrize(
    "printed",
    [
        # Compared number by number, not as text: "0.100.0" < "0.99.0".
        "crush version 0.100.0\n",
        # A development build, or a Crush that doesn't start: jl can't tell, so it doesn't refuse.
        "crush version devel\n",
        "",
        # A pre-release of 0.99.0 counts as 0.99.0.
        "crush version v0.99.0-rc.1\n",
    ],
    ids=["0.100.0", "devel", "no-output", "pre-release"],
)
def test_check_version_lets_crush_through(monkeypatch, printed):
    crush_says(monkeypatch, printed)

    tools.check_version(CRUSH)


def test_check_version_refuses_a_pre_release_of_an_older_crush(monkeypatch):
    crush_says(monkeypatch, "crush version 0.98.3-nightly\n")

    with pytest.raises(JarvislabsError) as refused:
        tools.check_version(CRUSH)

    assert str(refused.value).startswith("Crush 0.98.3 is too old for jl's setup")


def test_the_preview_names_a_replaced_key_without_showing_it(subscribed, tmp_path):
    (tmp_path / ".aider.conf.yml").write_text("model: gpt-4o\nopenai-api-key: sk-openai-1\n")

    result = runner.invoke(app, ["connect", "aider", "--dry-run"])

    assert result.exit_code == 0, result.output
    preview = " ".join(result.output.split())
    assert "replaces openai-api-key, gpt-4o" in preview
    assert "sk-openai-1" not in preview


def test_connect_without_a_subscription_offers_subscribe_or_wallet(unsubscribed, opencode_config, picker):
    picker.answers = ["Subscribe now"]

    result = runner.invoke(app, ["connect", "opencode"])

    assert result.exit_code == 0, result.output
    # The fact, then what to do.
    # The state once, before the question; the wallet warning comes only after a wallet choice.
    assert "No subscription on this account. Just subscribed? It can take a minute to show.\n" in result.output
    assert "! No subscription found" not in result.output
    assert picker.offered == [["Continue on wallet", "Subscribe now", "Not now"]]
    assert unsubscribed.opened == ["https://jarvislabs.ai/products/coding-plan"]
    assert "Next: jl connect" in result.output
    assert "after paying, connect your tools" in result.output
    assert "jl will add the Jarvislabs provider" not in result.output
    assert [call for call in unsubscribed.calls if call[0] == "POST"] == []
    assert not opencode_config.exists()


def test_not_now_at_the_pay_question_leaves_without_changes(unsubscribed, opencode_config, picker):
    picker.answers = ["Not now"]

    result = runner.invoke(app, ["connect", "opencode"])

    assert result.exit_code == 0, result.output
    assert result.output.endswith("Next: jl connect\n      set up a coding tool when you want\n")
    assert [call for call in unsubscribed.calls if call[0] in ("POST", "DELETE")] == []
    # No wallet choice saved either, so the next jl connect asks again.
    assert not config.config_path().exists()
    assert not opencode_config.exists()


def test_continue_on_wallet_creates_a_wallet_key(unsubscribed, opencode_config, picker):
    picker.answers = ["Continue on wallet"]
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    assert ("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "payg"}) in unsubscribed.calls
    assert config.load_connection().kind == "payg"
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-wallet-secret"
    # Said at the choice, not only on the next run.
    assert "On wallet (no subscription) Requests are charged to your wallet." in " ".join(result.output.split())


def test_the_wallet_choice_outlasts_the_last_disconnect(unsubscribed, opencode_config, picker):
    picker.answers = ["Continue on wallet"]
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY
    unsubscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    runner.invoke(app, ["connect", "opencode"], input="y\n")
    runner.invoke(app, ["disconnect", "opencode", "--yes"])

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    # Asked only on the first connect.
    assert picker.offered == [["Continue on wallet", "Subscribe now", "Not now"]]
    assert "On wallet (no subscription)" in result.output
    assert config.load_connection().kind == "payg"


def test_a_dry_run_saves_no_wallet_choice(unsubscribed, opencode_config, picker):
    picker.answers = ["Continue on wallet"]

    result = runner.invoke(app, ["connect", "opencode", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "+ OpenCode  ~/opencode/opencode.json" in result.output
    assert not config.config_path().exists()


def test_the_wallet_choice_survives_an_early_stop(unsubscribed, opencode_config, picker):
    picker.answers = ["Continue on wallet"]
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY
    # Stopped at the preview, before the wallet key is created.
    runner.invoke(app, ["connect", "opencode"], input="n\n")

    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 0, result.output
    # Asked only on the first connect.
    assert picker.offered == [["Continue on wallet", "Subscribe now", "Not now"]]
    assert config.load_connection().kind == "payg"


def test_a_wallet_user_without_a_plan_is_not_asked_again(unsubscribed, opencode_config, picker):
    config.save_connection(
        Connection(key_id="key_0", name="jl-devbox-f7a7", kind="payg", token="jlsk-wallet-secret", tools={})
    )

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    assert picker.offered == []
    assert "On wallet (no subscription) Requests are charged to your wallet. Run jl subscribe for a plan." in " ".join(
        result.output.split()
    )
    assert key_changes(unsubscribed) == []
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-wallet-secret"


def test_without_a_subscription_and_no_one_to_ask_connect_stops(unsubscribed, opencode_config, monkeypatch):
    monkeypatch.setattr(connect.render, "can_prompt", lambda: False)

    # Without a terminal, connect still reads a "y" from stdin for the preview.
    result = runner.invoke(app, ["connect", "opencode"], input="y\n")

    assert result.exit_code == 1
    assert "To pay from your wallet instead, run jl connect --wallet." in " ".join(result.output.split())
    assert key_changes(unsubscribed) == []
    assert not opencode_config.exists()


def test_the_wallet_flag_creates_a_wallet_key_without_asking(unsubscribed, opencode_config):
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY

    result = runner.invoke(app, ["connect", "opencode", "--wallet", "--yes"])

    assert result.exit_code == 0, result.output
    assert ("POST", "users/api_keys", {"name": "jl-devbox-f7a7", "kind": "payg"}) in unsubscribed.calls
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-wallet-secret"


def test_a_wallet_connect_writes_the_usd_prices_opencode_shows(unsubscribed, opencode_config):
    unsubscribed.routes[("GET", "models")] = PRICED_CATALOG
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY

    result = runner.invoke(app, ["connect", "opencode", "--wallet", "--yes"])

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    # OpenCode shows a session's spend from the V2 cost, in USD per million tokens.
    assert {
        model_id: model.get("cost") for model_id, model in written["providers"]["jarvislabs"]["models"].items()
    } == {
        "deepseek-v4.1-flash-1017": {"input": 0.14, "output": 0.28, "cache": {"read": 0.014}},
        # No cached price, so no cache key.
        "glm-5.3": {"input": 0.55, "output": 2.2},
        "gemma-3-1b-it": None,
    }
    # The V1 entry, read by OpenCode 1.x, puts the cached rate beside the other two.
    assert {model_id: model.get("cost") for model_id, model in written["provider"]["jarvislabs"]["models"].items()} == {
        "deepseek-v4.1-flash-1017": {"input": 0.14, "output": 0.28, "cache_read": 0.014},
        "glm-5.3": {"input": 0.55, "output": 2.2},
        "gemma-3-1b-it": None,
    }


def test_a_subscription_connect_writes_no_prices(subscribed, opencode_config):
    subscribed.routes[("GET", "models")] = PRICED_CATALOG

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    # The plan pays nothing per token, so a cost readout there would be wrong.
    models = {**written["providers"]["jarvislabs"]["models"], **written["provider"]["jarvislabs"]["models"]}
    assert [model_id for model_id, model in models.items() if "cost" in model] == []


def test_a_model_priced_in_rupees_uses_its_usd_rates(unsubscribed, opencode_config):
    unsubscribed.routes[("GET", "models")] = {
        "object": "list",
        "data": [
            {
                **DEEPSEEK,
                "pricing": {
                    "currency": "INR",
                    "input_per_million_tokens": 12.0,
                    "cached_input_per_million_tokens": 1.2,
                    "output_per_million_tokens": 24.0,
                    "usd": {
                        "currency": "USD",
                        "input_per_million_tokens": 0.14,
                        "cached_input_per_million_tokens": 0.014,
                        "output_per_million_tokens": 0.28,
                    },
                },
            }
        ],
    }
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY

    result = runner.invoke(app, ["connect", "opencode", "--wallet", "--yes"])

    assert result.exit_code == 0, result.output
    models = read_json(opencode_config)["providers"]["jarvislabs"]["models"]
    assert models["deepseek-v4.1-flash-1017"]["cost"] == {"input": 0.14, "output": 0.28, "cache": {"read": 0.014}}


def test_a_model_priced_in_rupees_without_usd_rates_gets_no_prices(unsubscribed, opencode_config):
    # A row priced in INR without a usd block: jl has no USD rate to write.
    unsubscribed.routes[("GET", "models")] = {
        "object": "list",
        "data": [
            {
                **DEEPSEEK,
                "pricing": {
                    "currency": "INR",
                    "input_per_million_tokens": 12.0,
                    "cached_input_per_million_tokens": 1.2,
                    "output_per_million_tokens": 24.0,
                },
            }
        ],
    }
    unsubscribed.routes[("POST", "users/api_keys")] = WALLET_KEY

    result = runner.invoke(app, ["connect", "opencode", "--wallet", "--yes"])

    assert result.exit_code == 0, result.output
    written = read_json(opencode_config)
    assert "cost" not in written["providers"]["jarvislabs"]["models"]["deepseek-v4.1-flash-1017"]
    assert "cost" not in written["provider"]["jarvislabs"]["models"]["deepseek-v4.1-flash-1017"]


def test_a_help_example_for_print_names_a_printable_tool():
    result = runner.invoke(app, ["connect", "--help"], env={"COLUMNS": "200"})

    assert "jl connect --print zed" in result.output
    assert "--print claude-code" not in result.output


def test_a_mixed_preview_says_set_up(subscribed, opencode_config, terminal, tmp_path):
    connect_before(terminal, "opencode")
    program(tmp_path / "bin", "kilo")

    result = runner.invoke(app, ["connect", "opencode", "kilo", "--dry-run"])

    assert "jl will set up the Jarvislabs provider" in said(result)


def zed_installed(tmp_path):
    """Put Zed's command on PATH, as Zed's "Install CLI" does."""
    for name in ("zed", "zed.cmd"):
        (tmp_path / "installed-tools" / name).write_text("")
        (tmp_path / "installed-tools" / name).chmod(0o755)


def test_zed_connects_and_its_key_goes_to_the_clipboard(subscribed, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    copied = []
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: copied.append(text) or True)

    result = runner.invoke(app, ["connect", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    provider = read_json(tmp_path / "zed" / "settings.json")["language_models"]["openai_compatible"]["Jarvislabs"]
    assert provider["api_url"] == "https://models.jarvislabs.net/v1"
    # Zed keeps the key in the OS keychain: never in its settings file.
    assert "jlsk-new-secret" not in (tmp_path / "zed" / "settings.json").read_text()
    assert copied == ["jlsk-new-secret"]
    text = said(result)
    # Said before the gate; after it, a "!" row, not a ✓ that reads as done, and the steps come
    # last, after the test and before Next, with the key off the screen.
    assert "then paste your key into Zed; jl can't save it there" in text
    assert "! Zed added; finish by pasting your key (steps below)" in text
    assert "✓ Zed" not in result.output
    steps = text[text.index("API test passed") :]
    assert "! Finish connecting Zed: paste your key" in steps
    assert 'run "agent: open settings".' in steps
    assert "2. Find Jarvislabs under LLM Providers, paste your key (it's on your clipboard) and press Enter." in steps
    assert "More help: https://zed.dev/docs/ai/use-api-access#api-keys" in steps
    assert "3. To check, pick a Jarvislabs model in the agent panel and send a message." in steps
    # Zed isn't ready until it has the key, so the ending says so.
    assert "Next: zed . start Zed once you've pasted the key" in text
    assert "jlsk-new-secret" not in result.output


def test_zed_shows_the_key_when_there_is_no_clipboard(subscribed, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: False)

    result = runner.invoke(app, ["connect", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    assert "2. Find Jarvislabs under LLM Providers, paste your key (shown below) and press Enter." in said(result)
    # On a line of its own, right under the step that pastes it, easy to select.
    lines = [line.strip() for line in result.output.splitlines()]
    assert lines[lines.index("jlsk-new-secret") + 1].startswith("3. ")


def test_reconnecting_zed_still_shows_how_to_add_the_key(subscribed, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: True)
    runner.invoke(app, ["connect", "zed", "--yes"])

    result = runner.invoke(app, ["connect", "zed", "--yes", "--model", "glm-5.3"])

    assert result.exit_code == 0, result.output
    # jl can't see Zed's keychain, so it never assumes the key was pasted: the steps come back,
    # worded for a key that may already be there.
    assert "! Zed updated; check its key (steps below)" in said(result)
    # jl can't see Zed's keychain, so it says so rather than assuming either way.
    assert "! Zed: paste your key only if Jarvislabs shows none" in said(result)
    # The preview doesn't tell a reconnect to paste: the key may already be in Zed.
    assert "then paste your key into Zed" not in result.output
    # The paste is conditional: the key may already be there.
    assert "Find Jarvislabs under LLM Providers; if it has no key, paste yours" in said(result)
    assert "✓ Zed" not in result.output


def test_a_new_key_tells_zed_users_to_paste_it(subscribed, opencode_config, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: True)
    runner.invoke(app, ["connect", "opencode", "zed", "--yes"])
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}

    result = runner.invoke(app, ["connect", "--rotate-key", "--yes"])

    assert result.exit_code == 0, result.output
    # The refresh rewrote OpenCode's file; Zed's keychain is the user's to update.
    # The old key is revoked; jl can't see whether Zed ever had it, so it says "if".
    assert "! If Zed has your old key, paste the new one" in said(result)
    assert "paste the new key over the old one (it's on your clipboard) and press Enter." in said(result)
    assert "updated 0 tools" not in said(result)


def test_zed_counts_as_installed_from_its_app_alone(subscribed, tmp_path, monkeypatch):
    app_bundle = tmp_path / "Zed.app"
    app_bundle.mkdir()
    patched = tuple(dataclasses.replace(t, apps=(str(app_bundle),)) if t.id == "zed" else t for t in tools.TOOLS)
    monkeypatch.setattr(connect, "TOOLS", patched)
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: True)

    result = runner.invoke(app, ["connect", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    assert "Next: open Zed" in result.output


def test_no_clipboard_is_used_over_ssh(subscribed, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 22 10.0.0.2 22")
    monkeypatch.setattr(
        connect.subprocess, "run", lambda *args, **kwargs: pytest.fail("clipboard command ran over SSH")
    )

    result = runner.invoke(app, ["connect", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    assert "shown below" in said(result)
    assert "jlsk-new-secret" in result.output


def test_disconnecting_zed_says_the_key_stays_in_zed(subscribed, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: True)
    runner.invoke(app, ["connect", "zed", "--yes"])
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}

    result = runner.invoke(app, ["disconnect", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    # jl created the file, so it goes with jl's entries.
    assert not (tmp_path / "zed" / "settings.json").exists()
    # jl can't see Zed's keychain, so it says what holds either way.
    expected = "a key you pasted into Zed stays there, but no longer works"
    assert expected in said(result)


def test_a_tool_whose_file_was_removed_reads_added_again(subscribed, opencode_config):
    runner.invoke(app, ["connect", "opencode", "--yes"])
    # The user (or a restore) removes the file; jl's record of the connection stays.
    opencode_config.unlink()

    result = runner.invoke(app, ["connect", "opencode", "--yes"])

    assert result.exit_code == 0, result.output
    # The preview says + add, so the result row says added, not updated.
    assert "+ OpenCode" in result.output
    assert "✓ OpenCode  added" in result.output


def test_zed_next_step_names_zed_as_waiting_for_its_key(subscribed, opencode_config, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setattr(connect, "_copy_to_clipboard", lambda text: True)

    result = runner.invoke(app, ["connect", "opencode", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    # Every tool is in the ending, which says which one still waits for its key; the steps come
    # last before it, so a user reading from the bottom finds them.
    assert "Next: opencode or zed . start a tool in your project folder; start Zed once you've pasted the key" in said(
        result
    )
    # While Zed waits for its key, that is the next thing to do: no "add another tool" before it.
    assert "Add another tool" not in result.output


def test_over_ssh_the_zed_steps_name_both_shortcuts(subscribed, tmp_path, monkeypatch):
    zed_installed(tmp_path)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 22 10.0.0.2 22")

    result = runner.invoke(app, ["connect", "zed", "--yes"])

    assert result.exit_code == 0, result.output
    # This machine's OS isn't the one the user's Zed runs on.
    assert "(Cmd-Shift-P on a Mac, Ctrl-Shift-P elsewhere)" in said(result)


def test_connect_with_model_updates_already_connected_tool(subscribed, opencode_config, terminal):
    connect_before(terminal, "opencode")

    result = runner.invoke(app, ["connect", "--model", "glm-5.3", "--yes"])

    assert result.exit_code == 0, result.output
    assert "already connected" not in said(result)
    assert read_json(opencode_config)["model"] == "jarvislabs/glm-5.3"


def test_connect_all_opens_picker_even_when_installed_tools_are_already_connected(
    subscribed, opencode_config, terminal
):
    connect_before(terminal, "opencode")
    terminal.picked = []

    result = runner.invoke(app, ["connect", "--all"])

    assert result.exit_code == 0, result.output
    assert "already connected" not in said(result)
    assert terminal.picker is not None


def test_refresh_connected_skips_cline_vscode_while_vscode_runs(subscribed, opencode_config, tmp_path, monkeypatch):
    ext = tmp_path / ".vscode" / "extensions" / "saoudrizwan.claude-dev-3.0.0"
    ext.mkdir(parents=True)
    runner.invoke(app, ["connect", "opencode", "cline-vscode", "--yes"])
    cline_secrets = tmp_path / ".cline" / "data" / "secrets.json"
    before = read_json(cline_secrets)["openAiApiKey"]
    subscribed.routes[("POST", "users/api_keys")] = {**CREATED_KEY, "id": "key_2", "token": "jlsk-rotated"}
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    monkeypatch.setattr(connect, "is_vscode_running", lambda: True)

    result = runner.invoke(app, ["connect", "--rotate-key"])

    assert result.exit_code == 0, result.output
    assert "Cline (VS Code) skipped: VS Code is running" in said(result)
    assert read_json(cline_secrets)["openAiApiKey"] == before
    assert read_json(opencode_config)["provider"]["jarvislabs"]["options"]["apiKey"] == "jlsk-rotated"


def test_refresh_connected_continues_after_oserror_on_one_tool(subscribed, opencode_config, tmp_path, monkeypatch):
    runner.invoke(app, ["connect", "opencode", "aider", "--yes"])
    subscribed.routes[("POST", "users/api_keys")] = {**CREATED_KEY, "id": "key_2", "token": "jlsk-rotated"}
    subscribed.routes[("DELETE", "users/api_keys/key_1")] = {"success": True}
    real_apply = connect.apply_plan

    def fail_opencode(plan, previous=None):
        if plan.tool.id == "opencode":
            raise PermissionError("read-only config")
        return real_apply(plan, previous)

    monkeypatch.setattr(connect, "apply_plan", fail_opencode)

    result = runner.invoke(app, ["connect", "--rotate-key"])

    assert result.exit_code == 0, result.output
    assert "Could not refresh OpenCode" in said(result)
    assert "jlsk-rotated" in (tmp_path / ".aider.conf.yml").read_text()
