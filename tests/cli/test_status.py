from __future__ import annotations

import json
import re
import shutil

import pytest
from typer.testing import CliRunner

from jarvislabs import config, tools
from jarvislabs.cli import commands, connect, setup, update  # noqa: F401
from jarvislabs.cli.app import app
from jarvislabs.exceptions import JarvislabsError, NotFoundError
from tests.cli.helpers import said

runner = CliRunner()


@pytest.mark.parametrize(
    ("connected", "on_path", "expected"),
    [
        (True, True, ["✓ OpenCode", "connected", "default glm-5.3"]),
        (False, False, ["OpenCode", "not installed", "jl connect opencode"]),
    ],
    ids=["connected", "not-connected"],
)
def test_status_lists_tools_and_their_connection(
    subscribed, opencode_config, monkeypatch, connected, on_path, expected
):
    if connected:
        runner.invoke(app, ["connect", "opencode", "--yes", "--model", "glm-5.3"])
    monkeypatch.setattr(shutil, "which", lambda name, path=None: f"/usr/bin/{name}" if on_path else None)

    result = runner.invoke(app, ["status"] if connected else ["status", "--all"])

    assert result.exit_code == 0, result.output
    (line,) = [line for line in result.output.splitlines() if "OpenCode" in line]
    assert re.split(r"\s{2,}", line.strip("│ ")) == expected


def test_status_lists_connected_tools_first_then_installed_then_the_rest(subscribed, opencode_config):
    runner.invoke(app, ["connect", "pi", "--yes"])
    # Every CLI tool is on PATH (the server fixture), but not Zed or VS Code; no VS Code extension
    # is installed.

    result = runner.invoke(app, ["status", "--all"])

    assert result.exit_code == 0, result.output
    panel = result.output[result.output.index("Coding tools") :]
    rows = [re.split(r"\s{2,}", line.strip("│ ")) for line in panel.splitlines() if line.strip("│ ") and line[0] == "│"]
    states = [row[1] for row in rows]
    assert states == ["connected", *["installed"] * 10, *["not installed"] * 4]


def test_a_partial_connect_table_is_a_clean_error(subscribed):
    path = config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[connect]\nid = "key_1"\ntoken = "t"\n')

    result = runner.invoke(app, ["status"])

    # main() turns this into one line; the point is that it is jl's error, not a KeyError traceback.
    assert isinstance(result.exception, JarvislabsError)
    assert "Can't read this machine's saved connection" in str(result.exception)
    assert "[connect]" in str(result.exception)


def test_a_wrong_shaped_connect_table_is_a_clean_error(subscribed):
    path = config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A string where the tool records belong, as a hand edit might leave it.
    path.write_text('[connect]\nid = "key_1"\nname = "n"\nkind = "subscription"\ntoken = "t"\ntools = "opencode"\n')

    result = runner.invoke(app, ["status"])

    assert isinstance(result.exception, JarvislabsError)
    assert "Can't read this machine's saved connection" in str(result.exception)


def test_status_says_a_connected_tool_was_uninstalled(subscribed, opencode_config, monkeypatch):
    runner.invoke(app, ["connect", "pi", "--yes"])
    monkeypatch.setattr(commands, "is_installed", lambda tool: tool.id != "pi")

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if " pi " in line)
    assert "not installed" in row
    assert "jl disconnect pi" in row


def test_status_not_installed_rows_name_their_command(subscribed, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)

    result = runner.invoke(app, ["status", "--all"])

    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "OpenCode" in line)
    assert re.split(r"\s{2,}", row.strip("│ ")) == ["OpenCode", "not installed", "jl connect opencode"]


def test_status_hides_tools_that_are_not_installed(subscribed, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    assert "OpenCode" not in result.output
    # Nothing is shown, so the hint says what --all lists rather than "more".
    assert re.search(r"\d+ tools jl can connect: jl status --all", result.output)

    full = runner.invoke(app, ["status", "--all"])
    assert "OpenCode" in full.output


def test_status_names_a_missing_skill_as_a_hint_not_a_warning(subscribed, monkeypatch, tmp_path):
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / "none" / "SKILL.md")
    monkeypatch.setattr(setup, "ADDITIONAL_AGENTS", {})

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    assert "No jl agent skill is installed. Run jl setup to add one." in result.output
    assert "! No jl agent skill" not in result.output


def test_status_ends_with_what_to_run_next(subscribed, opencode_config):
    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    assert result.output.endswith("Next: jl connect\n      connect a tool\n")


def test_status_reads_back_the_default_of_goose_aider_and_crush(subscribed, tmp_path, monkeypatch):
    runner.invoke(app, ["connect", "goose", "aider", "crush", "--yes", "--model", "glm-5.3"])
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    rows = [re.split(r"\s{2,}", line.strip("│ ")) for line in result.output.splitlines()]
    assert [row for row in rows if row[0] in ("✓ Goose", "✓ Aider", "✓ Crush")] == [
        [f"✓ {name}", "connected", "default glm-5.3"] for name in ("Goose", "Aider", "Crush")
    ]


@pytest.mark.parametrize("args", [[], ["--json"]], ids=["text", "json"])
def test_status_offers_the_switch_to_a_subscribed_wallet_user(wallet_machine, args):
    result = runner.invoke(app, ["status", *args])

    assert result.exit_code == 0, result.output
    if args:
        assert json.loads(result.stdout)["switch_available"] is True
    else:
        said = " ".join(result.output.split())
        assert "! These tools pay from your wallet" in said
        assert "You have a subscription now. Run jl connect to switch them to your plan." in said


def test_status_offers_no_switch_without_a_plan(wallet_machine):
    wallet_machine.routes[("GET", "subscription/usage")] = NotFoundError("This account has no active subscription.")

    result = runner.invoke(app, ["status", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["switch_available"] is False


def test_status_counts_one_hidden_tool_in_the_singular(subscribed, monkeypatch):
    # Every tool installed but Aider: exactly one hidden from the panel.
    hidden = next(tool for tool in tools.TOOLS if tool.id == "aider")
    monkeypatch.setattr(commands, "is_installed", lambda tool: tool is not hidden)

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.output
    assert "1 more tool: jl status --all" in said(result)


def test_status_marks_printed_tool_as_printed_not_connected(subscribed):
    runner.invoke(app, ["connect", "--print", "zed"])

    as_json = runner.invoke(app, ["status", "--json"])
    assert as_json.exit_code == 0, as_json.output
    zed = next(row for row in json.loads(as_json.stdout)["tools"] if row["id"] == "zed")
    assert zed["printed"] is True
    assert zed["connected"] is False
    assert zed["default_model"] is None

    as_text = runner.invoke(app, ["status"])
    assert as_text.exit_code == 0, as_text.output
    row = next(line for line in as_text.output.splitlines() if "Zed" in line)
    assert "config printed" in row
