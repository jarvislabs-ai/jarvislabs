from __future__ import annotations

import io
import re
import sys
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from jarvislabs.cli import render, state
from jarvislabs.models import ServerMetaGPU

COLOUR = re.compile(r"\x1b\[[0-9;]*(3[0-9]|9[0-7]|38;)")


def test_a_usage_bar_fills_to_the_percentage_and_warns_near_the_limit():
    assert str(render.usage_bar(0)) == " " * 32
    assert str(render.usage_bar(50)) == "█" * 16 + " " * 16
    assert render.usage_bar(10).style == "default"
    assert render.usage_bar(85).style == "warning"
    full = render.usage_bar(100)
    assert str(full) == "█" * 32
    assert full.style == "error"


def test_a_link_is_accent_underlined_and_clickable():
    buffer = io.StringIO()
    Console(file=buffer, force_terminal=True, color_system="standard", theme=render.theme).print(
        render.link("https://example.com")
    )

    out = buffer.getvalue()
    assert "\x1b[4;36mhttps://example.com" in out  # underline, in the theme's cyan
    assert "\x1b]8;" in out  # OSC 8, so the terminal makes it clickable
    assert "https://example.com" in out


@pytest.fixture(autouse=True)
def human_output(monkeypatch):
    """Output for a person, as an earlier command's --json may have left it otherwise."""
    monkeypatch.setattr(state, "json_output", False)


@pytest.fixture()
def out(monkeypatch):
    """The stderr and stdout consoles, 40 columns wide and writing to the returned buffer, with no terminal."""
    buffer = io.StringIO()
    for name in ("console", "stdout_console"):
        monkeypatch.setattr(render, name, Console(file=buffer, width=40, theme=render.theme))
    return buffer


@pytest.fixture()
def coloured(monkeypatch):
    """The stderr console as a colour terminal, 80 columns wide, writing to the returned buffer."""
    buffer = io.StringIO()
    console = Console(file=buffer, width=80, theme=render.theme, force_terminal=True, color_system="standard")
    monkeypatch.setattr(render, "console", console)
    return buffer


def test_a_hint_wraps_hanging_under_its_headline(out):
    render.warning("No subscription found", hint="Just subscribed? Give it a minute, then run `jl connect` again.")

    # 40 columns: the hint wraps at 38, two spaces in, with nothing trailing.
    assert out.getvalue().splitlines() == [
        "! No subscription found",
        "  Just subscribed? Give it a minute,",
        "  then run jl connect again.",
    ]


def test_a_command_in_a_hint_is_in_the_accent(coloured):
    render.warning("Goose skipped: not installed", hint="Then run `jl connect goose`.")

    # Cyan (36) starts at the command and ends after it.
    assert re.search(r"\x1b\[[0-9;]*36mjl connect goose\x1b\[0m", coloured.getvalue())


def test_info_and_hints_are_not_faint(coloured):
    # Sanctioned dim sites are tertiary only: borders, legends, IDs, paths, unavailable rows and
    # confirm choices. Instructions and hints are never faint.
    assert render.theme.styles["info"].dim is None
    assert render.theme.styles["hint"].dim is None
    assert render.theme.styles["hint"].color.name == "default"

    render.info("Resolving changes")
    render.hint_line("run `jl connect`")

    out = coloured.getvalue()
    plain = re.sub(r"\x1b\[[0-9;]*m", "", out)
    assert "Resolving changes" in plain
    assert "run jl connect" in plain
    # SGR 2 is dim: instructions are never the faintest text on screen.
    assert "\x1b[2m" not in out


def test_success_colours_its_mark_not_its_message(coloured):
    render.success("OpenCode connected")

    line = coloured.getvalue()
    assert "\x1b[32m✓ \x1b[0m" in line
    # Green on the mark, not the sentence.
    assert "\x1b[32mOpenCode" not in line


def test_an_error_colours_the_whole_line(coloured):
    render.error("Test request failed")

    line = coloured.getvalue()
    assert re.sub(r"\x1b\[[0-9;]*m", "", line).endswith("Test request failed\n")
    assert "\x1b[1;31m" in line.split("Test request")[0]
    assert "\x1b[1;31mTest request failed" in line


def test_without_colour_marks_and_words_still_carry_the_state(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    buffer = io.StringIO()
    monkeypatch.setattr(render, "console", Console(file=buffer, theme=render.theme, force_terminal=True))

    render.success("OpenCode connected")
    render.error("Test request failed", hint="Run `jl connect` again.")

    assert not COLOUR.search(buffer.getvalue())
    assert re.sub(r"\x1b\[[0-9;]*m", "", buffer.getvalue()).splitlines() == [
        "✓ OpenCode connected",
        "✗ Test request failed",
        "  Run jl connect again.",
    ]


@pytest.mark.parametrize(
    ("platform", "env", "encoding", "ascii_marks"),
    [
        # PowerShell 5.1's own window: no Windows Terminal, no VS Code.
        ("win32", {}, "utf-8", True),
        ("win32", {"WT_SESSION": "1"}, "utf-8", False),
        ("win32", {"TERM_PROGRAM": "vscode"}, "utf-8", False),
        # A Windows redirect under Python's default code page.
        ("win32", {"WT_SESSION": "1"}, "cp1252", True),
        ("linux", {}, "utf-8", False),
    ],
)
def test_a_legacy_windows_console_or_a_non_utf8_stream_gets_ascii_marks(
    monkeypatch, platform, env, encoding, ascii_marks
):
    monkeypatch.setattr(sys, "platform", platform)
    for var in ("WT_SESSION", "TERM_PROGRAM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding=encoding))

    marks = render.choose_marks()

    assert marks == (render.ASCII_MARKS if ascii_marks else render.UNICODE_MARKS)


def test_ascii_marks_print_in_place_of_unicode_ones(out, monkeypatch):
    monkeypatch.setattr(render, "MARKS", render.ASCII_MARKS)

    render.success("Logged in as Ada")
    render.error("Test request failed")

    assert out.getvalue().splitlines() == ["+ Logged in as Ada", "x Test request failed"]


def test_change_rows_align_mark_name_and_files_with_notes_under_the_files(out):
    render.change_rows(
        [
            render.ChangeRow("add", "OpenCode", "~/.config/opencode/opencode.json"),
            render.ChangeRow("change", "Kilo", "~/kilo.jsonc", warning="replaces anthropic/claude-sonnet-4"),
            render.ChangeRow("remove", "pi", "~/.pi/agent/models.json", note="delete the file jl created"),
        ]
    )

    # The name column is the longest name, OpenCode, and two spaces: the files start at column 12 of 40, so a
    # longer line wraps under them.
    assert out.getvalue().splitlines() == [
        "+ OpenCode  ~/.config/opencode/opencode.",
        "            json",
        "~ Kilo      ~/kilo.jsonc",
        "            replaces",
        "            anthropic/claude-sonnet-4",
        "- pi        ~/.pi/agent/models.json",
        "            delete the file jl created",
    ]


def test_next_step_names_the_commands_to_type(out):
    render.next_step("start a tool in this folder:", ["opencode", "cline -i"])

    # The command comes first, the explanation under it, with a blank line before. "or", not a
    # separator: either command is the next step, and "a · b" read as one command to type.
    assert out.getvalue().splitlines() == ["", "Next: opencode  or  cline -i", "      start a tool in this folder"]


def test_a_heading_opens_a_phase_after_a_blank_line(out):
    render.heading("Connect your coding tools", "to the API")

    assert out.getvalue().splitlines() == ["", "Connect your coding tools  to the API"]


def test_a_long_heading_note_wraps_under_the_title(out):
    render.heading("Connect tools", "to the Jarvislabs Models API, then start one")

    lines = out.getvalue().splitlines()
    assert lines[0] == ""
    assert lines[1] == "Connect tools  to the Jarvislabs Models"
    assert all(line.startswith(" " * len("Connect tools  ")) for line in lines[2:])
    assert " ".join(" ".join(lines[1:]).split()) == "Connect tools to the Jarvislabs Models API, then start one"


def test_a_long_change_rows_note_wraps_under_the_title(out):
    render.change_rows(
        [render.ChangeRow("add", "OpenCode", "~/x")],
        title="Connect tools",
        note="to the Jarvislabs Models API, then start one",
    )

    lines = out.getvalue().splitlines()
    assert lines[0] == "Connect tools  to the Jarvislabs Models"
    assert lines[1].startswith(" " * len("Connect tools  "))
    assert " ".join(" ".join(lines[0:2]).split()) == "Connect tools to the Jarvislabs Models API, then start one"


def test_an_empty_wrapped_line_has_no_trailing_spaces(out):
    render.print_wrapped(render.Text("xx "), render.Text("first\n\nsecond"), render.console)

    assert out.getvalue().splitlines() == ["xx first", "", "   second"]


def test_the_confirmation_mark_is_the_accent_colour_bold(coloured, monkeypatch):
    monkeypatch.setattr(render.console, "input", lambda prompt, **k: render.console.print(prompt, end="") or "n")

    assert render.confirm("Continue?") is False
    assert re.search(r"\x1b\[1;36m\? \x1b\[0m", coloured.getvalue())


def test_short_path_shows_the_home_folder_as_a_tilde(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert render.short_path(tmp_path / ".config" / "kilo" / "kilo.jsonc") == "~/.config/kilo/kilo.jsonc"
    assert render.short_path(tmp_path.parent / "elsewhere") == (tmp_path.parent / "elsewhere").as_posix()


def test_paths_label_uses_posix_separators(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    label = render.paths_label(
        [tmp_path / ".config" / "kilo" / "kilo.jsonc", tmp_path / ".config" / "kilo" / "settings.json"]
    )

    assert label == "~/.config/kilo/kilo.jsonc, settings.json"


def test_a_url_in_a_row_note_is_a_clickable_link():
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, color_system="standard", width=120, theme=render.theme)

    render.change_row(
        render.ChangeRow("todo", "Zed", "added", note="Zed's guide: https://zed.dev/docs/x#y"), 3, console
    )

    # OSC 8 makes it clickable where the terminal supports it; the underline is the signal elsewhere.
    assert "\x1b]8;" in buffer.getvalue() and "https://zed.dev/docs/x#y" in buffer.getvalue()
    assert "\x1b[4;36m" in buffer.getvalue() or "\x1b[36;4m" in buffer.getvalue()


def test_a_url_in_a_warning_hint_is_a_link_too(monkeypatch):
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, color_system="standard", width=120, theme=render.theme)
    monkeypatch.setattr(render, "console", console)

    render.warning("Zed needs your key", "Zed's guide: https://zed.dev/docs/x#y")

    assert "\x1b]8;" in buffer.getvalue()


def test_linked_strips_trailing_sentence_punctuation_from_url(coloured):
    render.warning("Docs", "See https://docs.jarvislabs.ai/coding-plan.")

    out = coloured.getvalue()
    assert ";https://docs.jarvislabs.ai/coding-plan\x1b\\" in out
    assert ";https://docs.jarvislabs.ai/coding-plan.\x1b\\" not in out


def test_service_url_rows_maps_builtin_and_custom_ports():
    inst = SimpleNamespace(
        url="https://abc123.notebooksn.jarvislabs.net/lab?token=test",
        vs_url="https://abc1230.notebooksn.jarvislabs.net",
        endpoints=[
            "https://abc1231.notebooksn.jarvislabs.net",
            "https://abc1232.notebooksn.jarvislabs.net",
            "https://abc1233.notebooksn.jarvislabs.net",
        ],
        http_ports="7860,8080",
    )

    rows = render._service_url_rows(inst)

    assert [field for field, _ in rows] == [
        "URL",
        "Port 7007",
        "Port 6006",
        "Port 7860",
        "Port 8080",
    ]
    assert "abc123.notebooksn.jarvislabs.net" in rows[0][1]
    assert "abc1230.notebooksn.jarvislabs.net" in rows[1][1]
    assert "abc1231.notebooksn.jarvislabs.net" in rows[2][1]
    assert "abc1232.notebooksn.jarvislabs.net" in rows[3][1]
    assert "abc1233.notebooksn.jarvislabs.net" in rows[4][1]


# ── Helpers for instance_detail() tests ─────────────────────────────────────


def _capture_detail(inst, currency="USD"):
    """Render instance_detail() and return captured text."""
    buf = StringIO()
    old_console = render.stdout_console
    render.stdout_console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    try:
        render.instance_detail(inst, currency)
    finally:
        render.stdout_console = old_console
    return buf.getvalue()


def _make_inst(**overrides):
    """Create a minimal instance namespace with sensible defaults."""
    defaults = {
        "machine_id": 100,
        "name": "test-inst",
        "status": "Running",
        "gpu_type": "A100",
        "num_gpus": 1,
        "template": "pytorch",
        "storage_gb": 40,
        "region": "india-noida-01",
        "cost": 0.50,
        "ssh_command": "ssh root@1.2.3.4 -p 22",
        "public_ip": "1.2.3.4",
        "private_ip": None,
        "vpc_id": None,
        "http_ports": "",
        "url": None,
        "vs_url": None,
        "endpoints": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# ── instance_detail(): Connection details ────────────────────────────────────


def test_instance_detail_shows_ssh_command_when_available():
    inst = _make_inst(ssh_command="ssh root@1.2.3.4")
    output = _capture_detail(inst)
    assert "SSH" in output
    assert "ssh root@1.2.3.4" in output


def test_instance_detail_hides_ssh_command_when_unavailable():
    inst = _make_inst(status="Paused", ssh_command=None)
    output = _capture_detail(inst)
    assert "SSH" not in output


def test_instance_detail_shows_public_ip_for_running_vm():
    inst = _make_inst(template="vm", status="Running", public_ip="203.0.113.10")
    output = _capture_detail(inst)
    assert "Public IP" in output
    assert "203.0.113.10" in output


def test_instance_detail_hides_public_ip_when_unavailable():
    inst = _make_inst(template="vm", status="Paused", public_ip=None)
    output = _capture_detail(inst)
    assert "Public IP" not in output


def test_instance_detail_shows_public_ip_for_running_container():
    inst = _make_inst(template="pytorch", status="Running", public_ip="5.6.7.8")
    output = _capture_detail(inst)
    assert "Public IP" in output
    assert "5.6.7.8" in output


def test_instance_detail_hides_public_ip_for_vm_with_no_ip():
    inst = _make_inst(template="vm", status="Running", public_ip=None)
    output = _capture_detail(inst)
    assert "Public IP" not in output


# ── instance_detail(): Private IP and VPC display ──────────────────────────────────────


def test_instance_detail_shows_private_ip_for_running_container():
    inst = _make_inst(template="pytorch", status="Running", private_ip="10.11.2.10")
    output = _capture_detail(inst)
    assert "Private IP" in output
    assert "10.11.2.10" in output


def test_instance_detail_hides_private_ip_when_unavailable():
    inst = _make_inst(template="pytorch", status="Paused", private_ip=None)
    output = _capture_detail(inst)
    assert "Private IP" not in output


def test_instance_detail_shows_private_ip_and_vpc_for_paused_vpc_vm():
    inst = _make_inst(
        template="vm",
        status="Paused",
        public_ip=None,
        private_ip="10.0.0.2",
        vpc_id="vpc-abc123",
        ssh_command=None,
    )
    output = _capture_detail(inst)
    assert "Private IP" in output
    assert "10.0.0.2" in output
    assert "VPC" in output
    assert "vpc-abc123" in output


def test_instance_detail_hides_private_ip_for_paused_non_vpc_vm():
    inst = _make_inst(template="vm", status="Paused", public_ip=None, private_ip=None, ssh_command=None)
    output = _capture_detail(inst)
    assert "Private IP" not in output
    assert "VPC" not in output


# ── instance_detail(): HTTP Ports hidden for VMs ─────────────────────────────


def test_instance_detail_hides_http_ports_for_vm():
    inst = _make_inst(template="vm", status="Running")
    output = _capture_detail(inst)
    assert "HTTP Ports" not in output


def test_instance_detail_shows_http_ports_for_container():
    inst = _make_inst(template="pytorch", status="Running", http_ports="7860,8080")
    output = _capture_detail(inst)
    assert "HTTP Ports" in output


# ── gpu_table(): workload_type split ────────────────────────────────────────


def _capture_gpu_table(gpus, currency="USD"):
    buf = StringIO()
    old_console = render.stdout_console
    render.stdout_console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    try:
        render.gpu_table(gpus, currency)
    finally:
        render.stdout_console = old_console
    return buf.getvalue()


def _make_gpu(**overrides):
    defaults = {
        "gpu_type": "H100",
        "region": "india-noida-01",
        "num_free_devices": 4,
        "price_per_hour": 3.50,
        "vram": "80",
        "cpus_per_gpu": 12,
        "ram_per_gpu": 96,
        "workload_type": None,
    }
    defaults.update(overrides)
    return ServerMetaGPU(**defaults)


def test_gpu_table_splits_container_and_vm():
    gpus = [
        _make_gpu(workload_type="container", num_free_devices=8),
        _make_gpu(workload_type="vm", num_free_devices=2),
    ]
    output = _capture_gpu_table(gpus)
    assert "GPU Containers" in output
    assert "GPU VMs" in output
    assert output.count("● available") == 1


def test_gpu_table_container_only():
    gpus = [_make_gpu(workload_type="container")]
    output = _capture_gpu_table(gpus)
    assert "GPU Containers" in output
    assert "GPU VMs" not in output


def test_gpu_table_uses_effective_free_devices_for_on_demand_availability():
    gpus = [
        _make_gpu(
            gpu_type="H100",
            workload_type="container",
            num_free_devices=0,
            effective_num_free_devices=7,
            spot_price=1.19,
        ),
        _make_gpu(gpu_type="A100-80GB", workload_type="container", num_free_devices=0, effective_num_free_devices=0),
    ]

    output = _capture_gpu_table(gpus)

    h100_row = next(line for line in output.splitlines() if "H100" in line)
    a100_row = next(line for line in output.splitlines() if "A100-80GB" in line)
    assert "●" in h100_row
    assert "○" in a100_row


def test_spot_free_devices_prefers_spot_count():
    assert _make_gpu(num_free_devices=0, spot_num_free_devices=3).spot_free_devices == 3
    assert _make_gpu(num_free_devices=2).spot_free_devices == 2


def test_spot_cell_is_green_when_only_spot_gpus_are_free():
    gpu = _make_gpu(
        workload_type="container",
        num_free_devices=0,
        effective_num_free_devices=0,
        spot_num_free_devices=2,
        spot_price=0.29,
    )
    assert render._spot_cell(gpu, "$", empty="—") == "[green]$0.29[/green]"


def test_gpu_table_dims_spot_price_when_spot_capacity_is_not_free():
    gpus = [
        _make_gpu(
            gpu_type="H100",
            workload_type="container",
            num_free_devices=0,
            effective_num_free_devices=7,
            spot_price=1.19,
        ),
    ]

    output = _capture_gpu_table(gpus)

    # Spot price is still shown (not "—") when on-demand is available but no spot capacity is free.
    assert "$1.19" in output


def test_gpu_table_vm_only():
    gpus = [_make_gpu(workload_type="vm")]
    output = _capture_gpu_table(gpus)
    assert "GPU VMs" in output
    assert "GPU Containers" not in output
    assert "Spot" in output


def test_gpu_table_null_appears_in_both():
    gpus = [_make_gpu(workload_type=None)]
    output = _capture_gpu_table(gpus)
    assert "GPU Containers" in output
    assert "GPU VMs" in output


def test_gpu_table_empty(capsys):
    render.gpu_table([], "USD")
    assert "No GPU data available" in capsys.readouterr().err
    assert "GPU Containers" not in capsys.readouterr().out


# ── Interactive prompts ──────────────────────────────────────────────────────

HEADINGS = ("NAME", "SLUG", "REGION")


def test_select_row_columns_line_up_with_long_values(monkeypatch):
    shown = []

    def fake_select(message, choices, **kwargs):
        shown.extend(choices)
        return SimpleNamespace(ask=lambda: choices[1].value, application=SimpleNamespace())

    monkeypatch.setattr(render.questionary, "select", fake_select)
    rows = [("GLM-5.2", "glm-5.2", "IN2"), ("Nemotron 3.5 Lightning", "nemotron-3.5-lightning-30b-a3b-bf16", "IN1")]
    assert render.select_row("Pick", HEADINGS, rows, ["a", "b"]) == "a"

    heading, *choices = shown
    lines = [choice.title for choice in choices]  # plain text, so questionary can highlight it
    # Every column starts at the same position in the heading and in each row.
    assert lines[0].index("glm-5.2") == heading.title.index("SLUG")
    assert lines[0].index("IN2") == lines[1].index("IN1") == heading.title.index("REGION")


def _capture_validators(monkeypatch):
    validators = []
    monkeypatch.setattr(
        render.questionary,
        "text",
        lambda message, default, validate, **k: validators.append(validate) or SimpleNamespace(ask=lambda: default),
    )
    return validators


@pytest.mark.parametrize(("text", "ok"), [("0", True), (" 100 ", True), ("-1", False), ("abc", False), ("", False)])
def test_ask_value_number_validation(monkeypatch, text, ok):
    validators = _capture_validators(monkeypatch)
    assert render.ask_value("min_workers", "Min workers:", 2) == 2
    assert (validators[0](text) is True) == ok


def test_ask_value_text_rejects_empty(monkeypatch):
    validators = _capture_validators(monkeypatch)
    assert render.ask_value("name", "Deployment name:", "glm") == "glm"
    assert validators[0]("  ") is not True
    assert validators[0]("mine") is True


def test_ask_value_keeps_flag_given_on_command_line(monkeypatch):
    monkeypatch.setattr(render.cli_options, "option_was_explicit", lambda param: True)
    monkeypatch.setattr(render.questionary, "text", lambda *a, **k: pytest.fail("should not prompt"))
    assert render.ask_value("max_workers", "Max workers:", 1) == 1


def test_select_row_with_nothing_to_choose(monkeypatch):
    errors = []
    monkeypatch.setattr(render, "error", errors.append)
    with pytest.raises(SystemExit):
        render.select_row("Pick", HEADINGS, [], [])
    assert errors == ["There is nothing to choose from."]


def test_user_named_rows_and_links_print_brackets(monkeypatch):
    buf = StringIO()
    monkeypatch.setattr(render, "stdout_console", Console(file=buf, color_system=None, width=200))
    render.ssh_keys_table([SimpleNamespace(key_id="k1", key_name="hello [/]", ssh_key="ssh-ed25519 AAAA")])
    render.scripts_table([SimpleNamespace(script_id=1, script_name="setup [gpu]")])
    render._print_detail_table([("URL", render._link_value("https://x.test/?filter[world]=1"))])
    out = buf.getvalue()
    assert "hello [/]" in out
    assert "setup [gpu]" in out
    assert "?filter[world]=1" in out


@pytest.mark.parametrize("show", [render.error, render.warning, render.info, render.success])
def test_message_text_is_not_read_as_markup(monkeypatch, show):
    buf = StringIO()
    monkeypatch.setattr(render, "console", Console(file=buf, color_system=None))
    show("echo 'hello [world]' [/]")
    assert "echo 'hello [world]' [/]" in buf.getvalue()


def test_confirm_text_is_not_read_as_markup(monkeypatch):
    buf = StringIO()
    console = Console(file=buf, color_system=None)
    monkeypatch.setattr(console, "input", lambda prompt, **k: console.print(prompt, end="") or "n")
    monkeypatch.setattr(render, "console", console)
    assert render.confirm("Delete deployment [/]?") is False
    assert "Delete deployment [/]?" in buf.getvalue()


# ── account_status() ────────────────────────────────────────────────────────


def _capture_account_status(monkeypatch, *, grants, running, paused):
    buf = StringIO()
    monkeypatch.setattr(
        render, "stdout_console", Console(file=buf, force_terminal=True, color_system="standard", width=80)
    )
    info = SimpleNamespace(name="Ada", user_id="u_123")
    bal = SimpleNamespace(balance=42.5, grants=grants)
    metrics = SimpleNamespace(running_instances=running, paused_instances=paused)
    render.account_status(info, bal, metrics, "$")
    return buf.getvalue()


def test_account_status_shows_the_user_id_dim(monkeypatch):
    out = _capture_account_status(monkeypatch, grants=0, running=0, paused=0)

    assert "\x1b[2m  u_123" in out
    assert "\x1b[36m  u_123" not in out


def test_account_status_leaves_zero_grants_and_counts_in_the_default_colour(monkeypatch):
    out = _capture_account_status(monkeypatch, grants=0, running=0, paused=0)

    assert "\x1b[1m$0.00" in out
    assert "\x1b[1m0" in out
    assert "\x1b[1;33m$0.00" not in out
    assert "\x1b[1;32m0" not in out
    assert "\x1b[1;33m0" not in out


def test_account_status_colours_only_what_needs_attention(monkeypatch):
    out = _capture_account_status(monkeypatch, grants=5, running=2, paused=1)

    # Values are content: green is for done marks, so a balance, grants or running count stay bold.
    assert "\x1b[1m$42.50" in out
    assert "\x1b[1m$5.00" in out
    assert "\x1b[1m2" in out
    # Paused machines still bill for storage: that is worth a look.
    assert "\x1b[1;33m1" in out


def test_account_status_warns_on_an_empty_wallet(monkeypatch):
    buf = StringIO()
    monkeypatch.setattr(
        render, "stdout_console", Console(file=buf, force_terminal=True, color_system="standard", width=80)
    )
    info = SimpleNamespace(name="Ada", user_id="u_123")
    render.account_status(
        info, SimpleNamespace(balance=0, grants=0), SimpleNamespace(running_instances=0, paused_instances=0), "$"
    )

    assert "\x1b[1;33m$0.00" in buf.getvalue()
