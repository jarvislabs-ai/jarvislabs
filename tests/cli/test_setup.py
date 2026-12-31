from __future__ import annotations

import io
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console
from rich.style import Style
from typer.testing import CliRunner

from jarvislabs import client as client_module, config
from jarvislabs.cli import render, setup, state
from jarvislabs.cli.app import app
from jarvislabs.exceptions import AuthError
from tests.cli.helpers import ctrl_c_at

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


@pytest.fixture()
def typed(server: MagicMock, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A first-time setup in a terminal: fill the returned list with the API keys typed, in order.

    Only "jarvis-key" is a valid key; the server refuses any other with "Invalid token".
    """
    monkeypatch.delenv("JL_API_KEY")
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    refused = MagicMock(request=MagicMock(side_effect=AuthError("Invalid token")))
    monkeypatch.setattr(client_module, "Transport", lambda token: server if token == "jarvis-key" else refused)
    keys: list[str] = []

    def password(message: str, **kwargs):
        return MagicMock(ask=lambda: keys.pop(0))

    monkeypatch.setattr(setup.questionary, "password", password)
    return keys


def test_the_key_is_asked_with_a_masked_questionary_prompt(typed: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    typed += ["jarvis-key"]
    asked = []
    answered = []

    def password(message: str, **kwargs):
        question = MagicMock(ask=lambda: "jarvis-key")
        asked.append((message, kwargs, question))
        return question

    real_answer = render.answer

    def answer(question):
        answered.append(question)
        return real_answer(question)

    monkeypatch.setattr(setup.questionary, "password", password)
    monkeypatch.setattr(setup.render, "answer", answer)

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    # Through questionary's masked prompt and render.answer, which turns Ctrl-C into exit 130.
    assert [message for message, _, _ in asked] == ["API key:"]
    assert asked[0][1]["style"] is render.PROMPT_STYLE
    assert answered == [asked[0][2]]


def test_ctrl_c_at_the_key_prompt_aborts_with_130(typed: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup.questionary, "password", lambda message, **kwargs: MagicMock(ask=lambda: None))

    result = runner.invoke(app, ["setup"])

    assert result.exit_code == 130, result.output


def test_the_key_prompt_shows_a_star_per_character(server: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JL_API_KEY")
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    refused = MagicMock(request=MagicMock(side_effect=AuthError("Invalid token")))
    monkeypatch.setattr(client_module, "Transport", lambda token: server if token == "jarvis-key" else refused)
    screen = io.StringIO()
    real_password = setup.questionary.password

    def password(message: str, **kwargs):
        size = Size(rows=40, columns=80)
        with create_pipe_input() as keys:
            keys.send_text("jarvis-key\r")
            output = Vt100_Output(screen, lambda: size, term="dumb")
            typed = real_password(message, input=keys, output=output, **kwargs).ask()
        return MagicMock(ask=lambda: typed)

    monkeypatch.setattr(setup.questionary, "password", password)

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "API key:" in screen.getvalue()
    assert "**********" in screen.getvalue()
    assert "jarvis-key" not in screen.getvalue()


def test_setup_asks_again_after_a_wrong_key(typed: list[str]) -> None:
    typed += ["wrong-key", "jarvis-key"]

    # No to installing the skill files.
    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "Authentication failed: Invalid token" in result.output
    assert "Logged in as Ada" in result.output
    assert config.load_config()["auth"] == {"token": "jarvis-key"}


def test_setup_stops_after_three_wrong_keys(typed: list[str]) -> None:
    typed += ["wrong-1", "wrong-2", "wrong-3", "jarvis-key"]

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 1
    assert result.output.count("Authentication failed: Invalid token") == 3
    assert typed == ["jarvis-key"]
    assert "auth" not in config.load_config()


def test_setup_from_the_installer_skips_the_next_steps(typed: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    typed += ["jarvis-key"]
    monkeypatch.setenv("JL_FROM_INSTALLER", "1")

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "GET STARTED" not in result.output
    assert "jl create --gpu A100" not in result.output
    assert "Next:" not in result.output


def test_setup_ends_with_a_neutral_next_step(typed: list[str]) -> None:
    typed += ["jarvis-key"]

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[-2] == "Next: jl --help"
    assert lines[-1] == "      see all commands"
    assert lines[-3] == ""
    assert "GET STARTED" in result.output
    assert "quick reference" not in result.output


@pytest.mark.parametrize("args", [["setup"], ["setup", "--token", "jarvis-key"]], ids=["typed", "token"])
def test_setup_leaves_at_most_one_blank_line_between_blocks(typed: list[str], args: list[str]) -> None:
    typed += ["jarvis-key"]

    result = runner.invoke(app, args, input="n\n", env={"COLUMNS": "80"})

    assert result.exit_code == 0, result.output
    # The wordmark, which needs 80 columns, is where the extra blank line was.
    assert setup.WORDMARK.splitlines()[0] in result.output
    assert "\n\n\n" not in result.output


def test_setup_has_no_untitled_rule_before_the_account_panel(typed: list[str]) -> None:
    typed += ["jarvis-key"]

    # Yes to the skills, so the block before the panel ends on its own lines rather than a prompt.
    result = runner.invoke(app, ["setup"], input="y\n")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    account = next(i for i, line in enumerate(lines) if "Account" in line and line.startswith("╭"))
    assert lines[account - 1] == ""
    # Only titled phase rules and the panel frame draw lines, never a bare grey rule.
    assert not any(line and set(line) == {"─"} for line in lines)


def test_enter_at_install_agent_skills_installs_them(
    typed: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    typed += ["jarvis-key"]
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / "skills" / "SKILL.md")
    # No agent-specific path ticked.
    monkeypatch.setattr(setup.questionary, "checkbox", lambda message, choices, **kwargs: MagicMock(ask=lambda: []))

    result = runner.invoke(app, ["setup"], input="\n")

    assert result.exit_code == 0, result.output
    assert "? Install agent skills? (Y/n)" in result.output
    assert (tmp_path / "skills" / "SKILL.md").exists()


def test_the_installed_skill_path_is_a_dim_hint(server, monkeypatch, tmp_path):
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / "skills" / "SKILL.md")
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, color_system="standard", theme=render.theme)
    monkeypatch.setattr(render, "console", console)

    result = runner.invoke(app, ["setup", "--token", "jarvis-key", "--agents", "universal"])

    assert result.exit_code == 0, result.output
    out = buffer.getvalue()
    assert "Agent skills installed" in out
    (path_line,) = [line for line in out.splitlines() if "~/skills/SKILL.md" in line]
    assert "\x1b[2m" in path_line


@pytest.mark.parametrize("question", ["skills", "agents"])
def test_ctrl_c_in_setup_aborts_with_130(typed: list[str], monkeypatch: pytest.MonkeyPatch, question: str) -> None:
    typed += ["jarvis-key"]
    if question == "skills":
        ctrl_c_at(monkeypatch, "Install agent skills?")
    else:
        # One extra agent has no picker now, so give it a second row to Ctrl-C on.
        monkeypatch.setitem(setup.ADDITIONAL_AGENTS, "other-agent", ("Other Agent", None))
    # questionary's questions answer None to Ctrl-C.
    monkeypatch.setattr(setup.questionary, "checkbox", lambda message, choices, **kwargs: MagicMock(ask=lambda: None))

    # Yes to installing the skills, for the agents picker that follows.
    result = runner.invoke(app, ["setup"], input="y\n")

    assert result.exit_code == 130, result.output


@pytest.fixture()
def script(server: MagicMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A script or coding agent running jl setup: no terminal, nothing on stdin. Returns the skills folder."""
    monkeypatch.delenv("JL_API_KEY")
    monkeypatch.setattr(render, "can_prompt", lambda: False)
    skills = tmp_path / "skills"
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", skills / "SKILL.md")
    return skills


def test_setup_without_a_terminal_logs_in_and_skips_the_skills(script: Path) -> None:
    result = runner.invoke(app, ["setup", "--token", "jarvis-key"])

    assert result.exit_code == 0, result.output
    assert "Logged in as Ada" in result.output
    assert "Skipped agent skills" not in result.output
    assert config.load_config()["auth"] == {"token": "jarvis-key"}
    assert not script.exists()


def test_setup_without_a_terminal_keeps_the_saved_login(script: Path) -> None:
    config.save_config({"auth": {"token": "jarvis-key"}})

    result = runner.invoke(app, ["setup"])

    assert result.exit_code == 0, result.output
    assert "Logged in as Ada" in result.output
    assert config.load_config()["auth"] == {"token": "jarvis-key"}


ANSI = re.compile(r"\x1b\[[0-9;]*m")
WORDMARK_TOP_ROW = "   ▗▄▄▄▄▖                     ▄▄        ██▌        ▐█▌"


@pytest.fixture()
def terminal(server, monkeypatch):
    """A first-time setup in an interactive terminal 80 columns wide; the API key typed is "jarvis-key"."""
    # Rich's Style._add caches rendered ANSI codes on Style instances across consoles of different colour systems.
    Style._add.cache_clear()
    monkeypatch.setattr(render, "can_prompt", lambda: True)
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(setup.questionary, "password", lambda message, **kwargs: MagicMock(ask=lambda: "jarvis-key"))
    monkeypatch.setattr("rich.console.getpass", lambda prompt, stream=None: "jarvis-key")
    return monkeypatch


def test_first_setup_opens_with_the_wordmark(terminal):
    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    assert WORDMARK_TOP_ROW in result.output
    assert "CLI Setup" not in result.output


@pytest.mark.parametrize(
    ("saved_key", "columns", "tty", "args"),
    [
        pytest.param(True, "79", True, ["setup"], id="re-run-narrow"),
        pytest.param(False, "79", True, ["setup"], id="narrow"),
        pytest.param(False, "80", False, ["setup"], id="piped"),
        pytest.param(False, "80", True, ["setup", "--yes"], id="yes"),
    ],
)
def test_setup_shows_the_one_line_header_otherwise(terminal, saved_key, columns, tty, args):
    if saved_key:
        config.save_config({"auth": {"token": "jarvis-key"}})
    terminal.setenv("COLUMNS", columns)
    terminal.setattr(render, "can_prompt", lambda: tty)

    result = runner.invoke(app, args, input="n\nn\n")

    assert result.exit_code == 0, result.output
    assert "\nJarvislabs CLI setup\n" in result.output
    assert WORDMARK_TOP_ROW not in result.output


def test_setup_asks_for_the_jarvis_key(terminal):
    terminal.setattr(render, "can_prompt", lambda: False)

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "Get your API key at: https://jarvislabs.ai/settings/api-keys" in result.output
    assert "? API key: " in result.output
    assert "JarvisLabs" not in result.output
    assert "API token" not in result.output


def test_a_repeat_setup_in_a_wide_terminal_still_shows_the_wordmark(terminal):
    config.save_config({"auth": {"token": "jarvis-key"}})
    terminal.setenv("COLUMNS", "80")
    terminal.setattr(render, "can_prompt", lambda: True)

    result = runner.invoke(app, ["setup"], input="n\nn\n")

    assert result.exit_code == 0, result.output
    assert WORDMARK_TOP_ROW in result.output


def test_truecolor_setup_opens_with_the_gradient_mark_beside_the_wordmark_within_80_columns(terminal):
    buffer = io.StringIO()
    console = Console(file=buffer, width=80, force_terminal=True, color_system="truecolor", theme=render.theme)
    terminal.setattr(render, "console", console)
    terminal.setattr(render, "MARKS", render.UNICODE_MARKS)

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    raw_banner_lines = buffer.getvalue().splitlines()[1:7]
    # First banner line has 24-bit RGB colour (38;2;) for the diamond peak before the wordmark.
    assert any("\x1b[38;2;" in line for line in raw_banner_lines)
    plain_lines = [ANSI.sub("", line) for line in raw_banner_lines]
    # 11-column mark + 2-space gap + 66-column wordmark = 79 columns max, so 80 columns never wraps.
    assert len(plain_lines) == 6
    assert max(len(line) for line in plain_lines) == 79
    assert plain_lines[0].endswith(WORDMARK_TOP_ROW)
    assert "▀" in plain_lines[0] or "▄" in plain_lines[0]


def test_256_colour_setup_opens_with_a_quantised_mark_beside_the_wordmark(terminal):
    buffer = io.StringIO()
    console = Console(file=buffer, width=80, force_terminal=True, color_system="256", theme=render.theme)
    terminal.setattr(render, "console", console)
    terminal.setattr(render, "MARKS", render.UNICODE_MARKS)

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    raw_banner_lines = buffer.getvalue().splitlines()[1:7]
    assert any("\x1b[38;5;" in line for line in raw_banner_lines)
    plain_lines = [ANSI.sub("", line) for line in raw_banner_lines]
    assert max(len(line) for line in plain_lines) == 79
    assert plain_lines[0].endswith(WORDMARK_TOP_ROW)


@pytest.mark.parametrize(
    ("color_system", "no_color", "marks"),
    [
        pytest.param("standard", False, render.UNICODE_MARKS, id="16-colour"),
        pytest.param(None, True, render.UNICODE_MARKS, id="no-color"),
        pytest.param("truecolor", False, render.ASCII_MARKS, id="ascii-marks"),
    ],
)
def test_setup_omits_the_gradient_mark_on_unsupported_consoles(terminal, color_system, no_color, marks):
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        force_terminal=True,
        color_system=color_system,
        no_color=no_color,
        theme=render.theme,
    )
    terminal.setattr(render, "console", console)
    terminal.setattr(render, "MARKS", marks)

    result = runner.invoke(app, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    raw_banner_lines = buffer.getvalue().splitlines()[1:7]
    assert not any("\x1b[38;2;" in line or "\x1b[38;5;" in line for line in raw_banner_lines)
    plain_lines = [ANSI.sub("", line) for line in raw_banner_lines]
    # Wordmark alone (max 66 columns), with no 11-column mark prefix.
    assert plain_lines[0] == WORDMARK_TOP_ROW
    assert max(len(line) for line in plain_lines) == 66


# ── Helpers ──────────────────────────────────────────────────────────────────


def _fake_client(name="Test User", balance=42.50, currency="USD"):
    """Return a mock Client that passes user_info() validation."""
    client = MagicMock()
    client.account.user_info.return_value = SimpleNamespace(name=name, user_id="u_123")
    client.account.balance.return_value = SimpleNamespace(balance=balance, grants=0)
    client.account.resource_metrics.return_value = SimpleNamespace(running_instances=0, paused_instances=0)
    client.account.currency.return_value = currency
    return client


SKILL_CONTENT = "---\nname: jarvislabs\n---\n# Test skill content\n"


# ── _login_flow ──────────────────────────────────────────────────────────────


def test_login_flow_skips_when_existing_token_valid(monkeypatch):
    monkeypatch.setattr(setup, "load_config", lambda: {"auth": {"token": "existing"}})
    # User declines re-auth
    monkeypatch.setattr(setup.render, "confirm", lambda msg, skip=False, **kwargs: False)

    client = _fake_client()
    import jarvislabs.client

    monkeypatch.setattr(jarvislabs.client, "Client", lambda api_key: client)
    result = setup._login_flow(token=None)

    assert result is client


def test_login_flow_saves_new_token(monkeypatch):
    saved = {}
    monkeypatch.setattr(setup, "load_config", lambda: {})
    monkeypatch.setattr(setup, "save_config", lambda config: saved.update(config))
    monkeypatch.setattr(setup.render, "spinner", lambda msg: MagicMock(__enter__=MagicMock(), __exit__=MagicMock()))

    client = _fake_client()
    import jarvislabs.client

    monkeypatch.setattr(jarvislabs.client, "Client", lambda api_key: client)

    result = setup._login_flow(token="new-token-123")

    assert saved["auth"]["token"] == "new-token-123"
    assert result is client


def test_login_flow_returns_client(monkeypatch):
    monkeypatch.setattr(setup, "load_config", lambda: {"auth": {"token": "valid"}})
    monkeypatch.setattr(setup.render, "confirm", lambda msg, skip=False, **kwargs: False)

    client = _fake_client()
    import jarvislabs.client

    monkeypatch.setattr(jarvislabs.client, "Client", lambda api_key: client)

    result = setup._login_flow(token=None)
    assert result is client


def test_login_flow_reauths_when_user_confirms(monkeypatch):
    saved = {}
    monkeypatch.setattr(setup, "load_config", lambda: {"auth": {"token": "old-token"}})
    monkeypatch.setattr(setup, "save_config", lambda config: saved.update(config))
    monkeypatch.setattr(setup.render, "spinner", lambda msg: MagicMock(__enter__=MagicMock(), __exit__=MagicMock()))
    # User accepts re-auth
    monkeypatch.setattr(setup.render, "confirm", lambda msg, skip=False, **kwargs: True)
    monkeypatch.setattr(setup.render.console, "input", lambda prompt, password=False: "new-token")

    client = _fake_client()
    import jarvislabs.client

    monkeypatch.setattr(jarvislabs.client, "Client", lambda api_key: client)

    result = setup._login_flow(token=None)
    assert saved["auth"]["token"] == "new-token"
    assert result is client


def test_login_flow_falls_back_when_saved_token_invalid(monkeypatch):
    from jarvislabs.exceptions import JarvislabsError

    saved = {}
    monkeypatch.setattr(setup, "load_config", lambda: {"auth": {"token": "bad-token"}})
    monkeypatch.setattr(setup, "save_config", lambda config: saved.update(config))
    monkeypatch.setattr(setup.render, "spinner", lambda msg: MagicMock(__enter__=MagicMock(), __exit__=MagicMock()))
    monkeypatch.setattr(setup.render.console, "input", lambda prompt, password=False: "fresh-token")

    call_count = 0
    client = _fake_client()

    def fake_client(api_key):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise JarvislabsError("invalid")
        return client

    import jarvislabs.client

    monkeypatch.setattr(jarvislabs.client, "Client", fake_client)

    result = setup._login_flow(token=None)
    assert saved["auth"]["token"] == "fresh-token"
    assert result is client


def test_login_flow_dies_on_empty_input(monkeypatch):
    monkeypatch.setattr(setup, "load_config", lambda: {})
    monkeypatch.setattr(setup.render.console, "input", lambda prompt, password=False: "  ")
    monkeypatch.setattr(setup.render, "die", MagicMock(side_effect=SystemExit(1)))

    with pytest.raises(SystemExit):
        setup._login_flow(token=None)


def test_login_flow_dies_on_auth_failure(monkeypatch):
    from contextlib import contextmanager

    from jarvislabs.exceptions import JarvislabsError

    @contextmanager
    def fake_spinner(msg):
        yield

    monkeypatch.setattr(setup, "load_config", lambda: {})
    monkeypatch.setattr(setup.render, "spinner", fake_spinner)
    monkeypatch.setattr(setup.render, "die", MagicMock(side_effect=SystemExit(1)))

    import jarvislabs.client

    monkeypatch.setattr(jarvislabs.client, "Client", MagicMock(side_effect=JarvislabsError("denied")))

    with pytest.raises(SystemExit):
        setup._login_flow(token="bad-token")


# ── _load_bundled_skill ──────────────────────────────────────────────────────


def test_load_bundled_skill_reads_file():
    content = setup._load_bundled_skill()
    assert "jarvislabs" in content
    assert "JarvisLabs" in content


# ── _parse_agents_flag ───────────────────────────────────────────────────────


def test_parse_agents_all():
    result = setup._parse_agents_flag("all")
    assert result == list(setup.ADDITIONAL_AGENTS.keys())


def test_parse_agents_specific():
    result = setup._parse_agents_flag("claude-code")
    assert result == ["claude-code"]


def test_parse_agents_universal_filtered_out():
    result = setup._parse_agents_flag("universal,claude-code")
    assert result == ["claude-code"]


def test_parse_agents_invalid_dies(monkeypatch):
    monkeypatch.setattr(setup.render, "die", MagicMock(side_effect=SystemExit(1)))
    with pytest.raises(SystemExit):
        setup._parse_agents_flag("invalid-agent")


# ── _install_skill_to_path ───────────────────────────────────────────────────


def test_install_skill_to_path_writes_content(tmp_path):
    path = tmp_path / "skills" / "jarvislabs" / "SKILL.md"
    resolved = setup._install_skill_to_path(SKILL_CONTENT, path)
    assert resolved.exists()
    assert resolved.read_text() == SKILL_CONTENT


def test_install_skill_to_path_creates_directories(tmp_path):
    deep_path = tmp_path / "a" / "b" / "c" / "SKILL.md"
    setup._install_skill_to_path(SKILL_CONTENT, deep_path)
    assert deep_path.exists()
    assert deep_path.read_text() == SKILL_CONTENT


def test_install_skill_to_path_overwrites_existing(tmp_path):
    skill_path = tmp_path / "SKILL.md"
    skill_path.write_text("old content")
    setup._install_skill_to_path(SKILL_CONTENT, skill_path)
    assert skill_path.read_text() == SKILL_CONTENT


# ── _select_additional_agents_interactive ────────────────────────────────────


def _add_second_agent(monkeypatch):
    """Give the picker a second row, so the interactive path is exercised."""
    monkeypatch.setitem(setup.ADDITIONAL_AGENTS, "other-agent", ("Other Agent", None))


def test_a_single_extra_agent_is_installed_without_a_question(monkeypatch, tmp_path):
    (tmp_path / ".claude").mkdir()
    monkeypatch.setattr(setup.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    monkeypatch.setattr(setup.questionary, "checkbox", lambda *args, **kwargs: pytest.fail("asked a one-row picker"))

    assert setup._select_additional_agents_interactive() == ["claude-code"]


def test_a_single_extra_agent_not_on_the_machine_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(setup.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    monkeypatch.setattr(setup.questionary, "checkbox", lambda *args, **kwargs: pytest.fail("asked a one-row picker"))

    assert setup._select_additional_agents_interactive() == []


def test_select_additional_agents_interactive_exits_on_ctrl_c(monkeypatch):
    import typer

    _add_second_agent(monkeypatch)
    monkeypatch.setattr(setup.questionary, "checkbox", lambda message, choices, **kw: MagicMock(ask=lambda: None))
    with pytest.raises(typer.Exit):
        setup._select_additional_agents_interactive()


def test_the_skills_picker_ticks_installed_agents(monkeypatch, tmp_path):
    (tmp_path / ".claude").mkdir()
    monkeypatch.setattr(setup.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    _add_second_agent(monkeypatch)
    seen = {}

    def checkbox(message, choices, **kwargs):
        seen["choices"] = choices
        return MagicMock(ask=lambda: [])

    monkeypatch.setattr(setup.questionary, "checkbox", checkbox)

    setup._select_additional_agents_interactive()

    (claude,) = [choice for choice in seen["choices"] if choice.value == "claude-code"]
    assert claude.checked is True


def test_the_skills_picker_says_space_ticks_and_enter_continues(monkeypatch, tmp_path):
    monkeypatch.setattr(setup.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    _add_second_agent(monkeypatch)
    seen = {}

    def checkbox(message, choices, **kwargs):
        seen.update(kwargs)
        return MagicMock(ask=lambda: [])

    monkeypatch.setattr(setup.questionary, "checkbox", checkbox)

    setup._select_additional_agents_interactive()

    from jarvislabs.cli import render

    assert f"Space toggles{render.MARKS['sep']}Enter continues" in seen["instruction"]


# ── _skill_install_flow ──────────────────────────────────────────────────────


def test_skill_install_flow_skips_when_declined(monkeypatch):
    monkeypatch.setattr(state, "yes", False)
    monkeypatch.setattr(setup.render, "confirm", lambda msg, skip=False, **kwargs: False)

    result = setup._skill_install_flow(agents_flag=None)
    assert result == []


def test_skill_install_flow_always_installs_universal(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / ".agents" / "skills" / "jarvislabs" / "SKILL.md")
    monkeypatch.setattr(setup, "ADDITIONAL_AGENTS", {})
    monkeypatch.setattr(state, "yes", True)

    confirm_calls = iter([True])
    monkeypatch.setattr(setup.render, "confirm", lambda msg, skip=False, **kwargs: next(confirm_calls))

    result = setup._skill_install_flow(agents_flag=None)
    # Universal is always installed
    assert len(result) >= 1
    assert result[0][1].exists()


def test_skill_install_flow_with_agents_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / ".agents" / "skills" / "jarvislabs" / "SKILL.md")
    monkeypatch.setattr(
        setup,
        "ADDITIONAL_AGENTS",
        {"claude-code": ("Claude Code", tmp_path / ".claude" / "skills" / "jarvislabs" / "SKILL.md")},
    )
    monkeypatch.setattr(state, "yes", True)

    result = setup._skill_install_flow(agents_flag="claude-code")
    # Universal + claude-code
    assert len(result) == 2
    for _label, path in result:
        assert path.exists()


def test_skill_install_flow_with_yes_installs_universal_and_all_additional(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / ".agents" / "skills" / "jarvislabs" / "SKILL.md")
    monkeypatch.setattr(
        setup,
        "ADDITIONAL_AGENTS",
        {"claude-code": ("Claude Code", tmp_path / ".claude" / "SKILL.md")},
    )
    monkeypatch.setattr(state, "yes", True)

    confirm_calls = iter([True])
    monkeypatch.setattr(setup.render, "confirm", lambda msg, skip=False, **kwargs: next(confirm_calls))

    result = setup._skill_install_flow(agents_flag=None)
    # Universal + claude-code
    assert len(result) == 2


def test_skill_install_flow_invalid_flag_writes_nothing(tmp_path, monkeypatch):
    universal = tmp_path / ".agents" / "skills" / "jarvislabs" / "SKILL.md"
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", universal)
    monkeypatch.setattr(setup.render, "die", MagicMock(side_effect=SystemExit(1)))
    monkeypatch.setattr(state, "yes", True)

    with pytest.raises(SystemExit):
        setup._skill_install_flow(agents_flag="invalid-agent")

    assert not universal.exists()


def test_skill_install_puts_the_agent_names_on_a_dim_line(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    buffer = io.StringIO()
    console = Console(file=buffer, width=120, force_terminal=True, color_system="standard", theme=setup.render.theme)
    monkeypatch.setattr(setup.render, "console", console)
    monkeypatch.setattr(setup, "UNIVERSAL_PATH", tmp_path / "SKILL.md")
    monkeypatch.setattr(setup, "ADDITIONAL_AGENTS", {})
    monkeypatch.setattr(state, "yes", True)

    setup._skill_install_flow(agents_flag="universal")

    plain = re.sub(r"\x1b\[[0-9;]*m", "", buffer.getvalue())
    assert "✓ Agent skills installed" in plain
    assert "  for Codex, Cursor, OpenCode, Amp, Cline, Gemini CLI, GitHub Copilot, Kimi Code CLI and Warp" in plain
    assert "  \x1b[2mfor Codex" in buffer.getvalue()


# ── _show_next_steps ─────────────────────────────────────────────────────────


def test_next_steps_start_with_connect(monkeypatch, capsys):
    monkeypatch.setattr(state, "json_output", False)

    setup._show_next_steps()

    err = capsys.readouterr().err
    assert "jl connect" in err
    assert "add Jarvislabs models to your coding tools" in err


def test_next_steps_do_not_say_status_shows_a_plan(monkeypatch, capsys):
    monkeypatch.setattr(state, "json_output", False)

    setup._show_next_steps()

    err = capsys.readouterr().err
    assert "balance and connected tools" in err
    assert "plan, balance and connected tools" not in err


# ── Paths ────────────────────────────────────────────────────────────────────


def test_universal_path_uses_agents_skills():
    assert ".agents/skills/jarvislabs" in str(setup.UNIVERSAL_PATH)


def test_all_paths_use_jarvislabs_name():
    assert "jarvislabs" in str(setup.UNIVERSAL_PATH)
    for _label, path in setup.ADDITIONAL_AGENTS.values():
        assert "jarvislabs" in str(path)
