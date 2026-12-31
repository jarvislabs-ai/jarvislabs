"""`jl connect` and `jl disconnect`: configure coding tools for the Models API."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NoReturn

import click
import questionary
import typer
from rich.text import Text

from jarvislabs.cli import options as cli_options, render, state
from jarvislabs.cli.app import app, get_client
from jarvislabs.cli.subscription import subscribe
from jarvislabs.client import Client
from jarvislabs.config import (
    Connection,
    ToolRecord,
    load_config,
    load_connection,
    save_config,
    save_connection,
    wallet_chosen,
)
from jarvislabs.constants import MODELS_API_URL, RECOMMENDED_MODEL
from jarvislabs.exceptions import APIError, JarvislabsError, NotFoundError
from jarvislabs.tools import (
    TOOLS,
    CodingTool,
    ConfigPlan,
    ConnectConfig,
    apply_plan,
    check_version,
    format_snippet,
    is_connectable,
    is_installed,
    is_launchable,
    is_printable,
    is_vscode_running,
    plan_connect,
    plan_disconnect,
    read_default_model,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from jarvislabs.models import CreatedApiKey, ModelInfo

MACHINE_ID_FILE = Path("/etc/machine-id")
API_KEYS_URL = "https://jarvislabs.ai/settings/api-keys"
SWITCH_TO_PLAN = "You have a subscription now. Switch this machine's tools from your wallet to your plan?"
SWITCH_HINT = (
    "You have a subscription, but this machine pays from your wallet. "
    "Run jl connect in a terminal to switch it to your plan, or run jl connect again with --yes."
)
NO_SUBSCRIPTION_FOUND = "No subscription found. If you've just subscribed, give it a minute and run jl connect again."
NOT_NOW = "Not now"
# Cline's extension rewrites its settings while VS Code runs, so jl waits for it to quit.
VSCODE_RUNNING_HINT = (
    "Quit VS Code first: Cline rewrites its settings while it runs. Then run `jl connect cline-vscode`."
)


@dataclass(frozen=True)
class DisconnectResult:
    """Structured outcome returned by disconnect_tool in --json mode."""

    tool: str
    connected: bool | None = None
    files: tuple[str, ...] | None = None
    backups: tuple[str, ...] | None = None
    key_revoked: bool | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize populated fields for JSON output."""
        data: dict[str, object] = {"tool": self.tool}
        if self.connected is not None:
            data["connected"] = self.connected
        if self.files is not None:
            data["files"] = list(self.files)
        if self.backups is not None:
            data["backups"] = list(self.backups)
        if self.key_revoked is not None:
            data["key_revoked"] = self.key_revoked
        return data


@app.command(rich_help_panel="Coding plan")
def connect(
    tools: Annotated[
        list[str] | None,
        typer.Argument(
            metavar="TOOL...",
            help="Tool IDs to connect; run jl connect --list for IDs and names.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            metavar="MODEL",
            help=f"Default model for the tools (default: {RECOMMENDED_MODEL}). IDs: jl models list.",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the changes and make none: no file or key.")
    ] = False,
    show_all: Annotated[bool, typer.Option("--all", help="Include tools that aren't installed in the picker.")] = False,
    list_tools: Annotated[bool, typer.Option("--list", help="List every tool ID and name, then exit.")] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help=(
                "Answer yes to every question: write the changes, and move this machine from the wallet to your "
                "plan. With no subscription it stops; add --wallet to pay from the wallet."
            ),
        ),
    ] = False,
    print_tool: Annotated[
        str | None,
        typer.Option(
            "--print",
            metavar="TOOL",
            help="Print a tool's config to paste by hand, key filled in. IDs: jl connect --list.",
        ),
    ] = None,
    rotate_key: Annotated[
        bool,
        typer.Option("--rotate-key", help="Revoke this machine's key and write a new one into every connected tool."),
    ] = False,
    wallet: Annotated[
        bool, typer.Option("--wallet", help="Pay from the wallet when the account has no subscription, without asking.")
    ] = False,
) -> None:
    """Write the Jarvislabs provider into your coding tools.

    Each tool gets the Models API URL, this machine's key, and the model catalog, so it can use your plan's models. With no tool named, jl asks which of the installed ones. Undo one tool with jl disconnect <tool>.

    [bold]Examples:[/bold]

      # Pick the tools to connect from a list
      [bold cyan]jl connect[/bold cyan]

      # List every tool ID and name
      [bold cyan]jl connect --list[/bold cyan]

      # Connect one tool, or see how to install it
      [bold cyan]jl connect qwen[/bold cyan]

      # Connect OpenCode, with GLM-5.4 as its default model
      [bold cyan]jl connect opencode --model glm-5.4[/bold cyan]

      # Print Zed's config, to paste by hand
      [bold cyan]jl connect --print zed[/bold cyan]
    """
    cli_options.apply_command_options(yes=yes)
    if list_tools:
        _print_tools()
        raise typer.Exit()
    if print_tool and dry_run:
        render.die("--print writes no file, so it takes no --dry-run. Run it without --dry-run.")
    printed = _resolve_printable_tool(print_tool) if print_tool else None
    only_rotate = rotate_key and not tools and not printed
    if not (printed or only_rotate or tools):
        # Stop before subscription checks when no supported tool is installed.
        _stop_without_a_tool()
    named = [] if printed or only_rotate else _resolve_connect_tools(tools)
    client = get_client()
    kept = load_connection()
    if only_rotate and (kept is None or not kept.tools):
        _run_rotate_without_tools(client, kept, dry_run=dry_run)
        return
    if not (printed or only_rotate):
        render.rule("CONNECT TOOLS")
        render.console.print(Text("Sets up the Jarvislabs provider in your coding tools.", "dim"))
        render.console.print()

    with render.spinner("Checking your subscription..."):
        usage = client.subscription.usage()
    if usage is None:
        _continue_on_wallet(wallet, dry_run)
    kind: Literal["payg", "subscription"] = "payg" if usage is None else "subscription"
    with render.spinner("Fetching models..."):
        models = tuple(client.models.list())
    default = model or RECOMMENDED_MODEL
    if default not in {m.id for m in models}:
        render.die(f"Unknown model {default}. See jl models list.")

    if printed:
        _run_print_snippet(client, printed, kind=kind, rotate_key=rotate_key, models=models, default=default)
        return

    skipped: list[tuple[str, str]] = []
    chosen: list[CodingTool] = []
    if not only_rotate:
        if not named and kept and kept.kind == kind and model is None and not show_all:
            _stop_if_up_to_date(kept, models, client)
        chosen = _filter_ready_tools(named or _pick_connect_tools(show_all), skipped=skipped)

    saved = load_connection()
    config = ConnectConfig(
        base_url=MODELS_API_URL,
        api_key=saved.token if saved else "",
        models=models,
        default_model=default,
        include_pricing=kind == "payg",
    )
    plans = _plan_chosen_tools(chosen, config, skipped)
    _report_skipped(skipped, connected=bool(plans) or not chosen)
    if plans:
        _show_connect_preview(plans, saved=saved, rotate_key=rotate_key, model_count=len(models), default=default)
    if dry_run:
        _report_dry_run(kept, chosen, rotate_key=rotate_key)
        return
    if plans:
        render.console.print()
        if not render.confirm("Write these changes?", skip=yes, default=True):
            raise typer.Exit(1 if skipped else 0)

    # Create or rotate the machine key only after confirmation so dry runs and declines leave no key.
    connection, new_key = _ensure_machine_key(client, kind, rotate_key)
    include_pricing = connection.kind == "payg"
    if connection.token != config.api_key or include_pricing != config.include_pricing:
        config = dataclasses.replace(config, api_key=connection.token, include_pricing=include_pricing)
        plans = [plan_connect(plan.tool, config) for plan in plans]

    connected, pending = _apply_plans(client, plans, connection, new_key=new_key, default=default)
    if new_key:
        refreshed = refresh_connected()
        # Tools keeping keys in an OS keychain can't be refreshed automatically after rotation.
        pending += [
            (tool, "replace")
            for tool in TOOLS
            if tool.key_by_hand and tool.id in connection.tools and tool not in connected
        ]
        if rotate_key:
            updated = len(connected) + refreshed
            files = f"; updated {updated} tool{'' if updated == 1 else 's'}" if updated else ""
            render.success(f"Replaced this machine's key{files}.")
    _print_connect_footer(connected, pending, connection, default=default)


def _run_rotate_without_tools(client: Client, kept: Connection | None, *, dry_run: bool) -> None:
    """Handle ``jl connect --rotate-key`` when no tools are currently connected."""
    if kept is None:
        render.info("No tools are connected, so there is no key to rotate.")
        return
    if dry_run:
        render.info(f"Would revoke this machine's key {kept.name}. No tools are connected.")
        return
    _revoke_unused_key(client, kept)
    render.success(f"Revoked this machine's key {kept.name}. No tools are connected, so jl made no new one.")


def _run_print_snippet(
    client: Client,
    tool: CodingTool,
    *,
    kind: Literal["payg", "subscription"],
    rotate_key: bool,
    models: tuple[ModelInfo, ...],
    default: str,
) -> None:
    """Ensure a machine key, print a paste-ready config snippet, and record the tool."""
    connection, new_key = _ensure_machine_key(client, kind, rotate_key)
    if new_key:
        # Refresh existing tools before recording the printed tool (which has no files on disk).
        refresh_connected()
        connection = load_connection() or connection
    config = ConnectConfig(
        base_url=MODELS_API_URL,
        api_key=connection.token,
        models=models,
        default_model=default,
        include_pricing=connection.kind == "payg",
    )
    render.stdout_console.print(format_snippet(tool, config), end="", markup=False, highlight=False, soft_wrap=True)
    connection.tools.setdefault(tool.id, ToolRecord())
    save_connection(connection)


def _plan_chosen_tools(
    chosen: Sequence[CodingTool], config: ConnectConfig, skipped: list[tuple[str, str]]
) -> list[ConfigPlan]:
    """Plan connect edits for chosen tools, recording unreadable configs in skipped."""
    plans = []
    for tool in chosen:
        try:
            plans.append(plan_connect(tool, config))
        except JarvislabsError as e:
            skipped.append((f"{tool.name} skipped", str(e)))
    return plans


def _build_preview_rows(
    plans: Sequence[ConfigPlan], *, saved: Connection | None, rotate_key: bool
) -> list[render.ChangeRow]:
    """Build preview rows, annotating tools that require a manual key paste."""
    rows = []
    for plan in plans:
        row = _preview_row(plan)
        needs_manual_key = plan.tool.key_by_hand and (rotate_key or saved is None or plan.tool.id not in saved.tools)
        if needs_manual_key:
            warning = "\n".join(
                filter(None, [row.warning, f"then paste your key into {plan.tool.name}; jl can't save it there"])
            )
            row = dataclasses.replace(row, warning=warning)
        rows.append(row)
    return rows


def _show_connect_preview(
    plans: Sequence[ConfigPlan],
    *,
    saved: Connection | None,
    rotate_key: bool,
    model_count: int,
    default: str,
) -> None:
    """Render the connect change preview heading, legend, and rows."""
    changes = {plan.preview.change for plan in plans}
    verb = "update" if changes == {"update"} else "set up" if "update" in changes else "add"
    many = not all(plan.tool.one_model for plan in plans)
    shared = f"{model_count} models, default {default}" if many else f"default {default}"
    rows = _build_preview_rows(plans, saved=saved, rotate_key=rotate_key)
    render.change_rows(rows, f"jl will {verb} the Jarvislabs provider", shared)


def _report_dry_run(kept: Connection | None, chosen: Sequence[CodingTool], *, rotate_key: bool) -> None:
    """Print dry-run summary without writing files or touching keys."""
    if rotate_key and kept:
        connectable_ids = {tool.id for tool in TOOLS if is_connectable(tool)}
        updated = {tool.id for tool in chosen} | (set(kept.tools) & connectable_ids)
        suffix = "" if len(updated) == 1 else "s"
        render.info(f"Would replace this machine's key {kept.name} and update {len(updated)} tool{suffix}.")
    render.info("Dry run: nothing was written.")


def _apply_plans(
    client: Client,
    plans: Sequence[ConfigPlan],
    connection: Connection,
    *,
    new_key: bool,
    default: str,
) -> tuple[list[CodingTool], list[tuple[CodingTool, str]]]:
    """Write planned files, persist connection records, and render result rows."""
    connected: list[CodingTool] = []
    # Tools requiring manual key entry and why: "add", "check", or "replace".
    pending: list[tuple[CodingTool, str]] = []
    width = max((len(plan.tool.name) for plan in plans), default=0)
    for plan in plans:
        tool = plan.tool
        previous = connection.tools.get(tool.id)
        try:
            record = apply_plan(plan, previous)
        except OSError as e:
            path = e.filename or plan.writes[0].path
            if new_key and not connection.tools:
                # Created in this run and no tool holds it: revoke instead of leaking an active key.
                _revoke_unused_key(client, connection)
            render.die(f"Could not write {path}: {e.strerror or e}. Fix it, then run jl connect again.")
        connection.tools[tool.id] = record
        save_connection(connection)
        connected.append(tool)
        # Match the preview's verb so an "+ add" row isn't followed by "updated".
        label = "added" if plan.preview.change == "add" else "updated"
        backups = [b for b in record.backups if not previous or b not in previous.backups]
        notes = [f"your old config is at {', '.join(render.short_path(b) for b in backups)}"] if backups else []
        if tool.note:
            notes.append(tool.note.format(model=default))
        if tool.key_by_hand:
            fresh = previous is None or new_key
            pending.append((tool, "add" if fresh else "check"))
            step = "finish by pasting your key" if fresh else "check its key"
            row = render.ChangeRow("todo", tool.name, f"{label}; {step} (steps below)", note="\n".join(notes))
            render.change_row(row, width, render.console)
            continue
        render.change_row(render.ChangeRow("ok", tool.name, label, note="\n".join(notes)), width, render.console)
    return connected, pending


def _print_connect_footer(
    connected: Sequence[CodingTool],
    pending: Sequence[tuple[CodingTool, str]],
    connection: Connection,
    *,
    default: str,
) -> None:
    """Run the smoke test request, print manual-key warnings, and show the Next: step."""
    _test_request(connection.token, default)
    if connected and not pending:
        # Under curl | sh, this window's PATH predates jl's folder, so jl runs only in a new terminal.
        if os.environ.get("JL_FROM_INSTALLER"):
            render.hint_line("Add another tool later: open a new terminal, then run `jl connect`")
        else:
            render.hint_line("Add another tool: `jl connect`")
    for tool, reason in pending:
        headline = {
            "add": f"Finish connecting {tool.name}: paste your key",
            "check": f"{tool.name}: paste your key only if Jarvislabs shows none",
            "replace": f"If {tool.name} has your old key, paste the new one",
        }[reason]
        render.console.print()
        render.warning(headline, _key_steps(tool, connection.token, reason))
    if connected:
        waiting = [tool for tool, _ in pending if tool in connected]
        ready = [tool for tool in connected if tool not in waiting]
        text = "start a tool in your project folder"
        if waiting:
            after = {
                "add": "once you've pasted the key",
                "check": "once its key is in place",
                "replace": "once you've pasted the new key",
            }
            reasons = {tool.id: reason for tool, reason in pending}
            waits = "; ".join(f"start {tool.name} {after[reasons[tool.id]]}" for tool in waiting)
            text = f"{text}; {waits}" if ready else waits
        render.next_step(text, [_start_command(tool) for tool in [*ready, *waiting]])


@app.command(rich_help_panel="Coding plan")
def disconnect(
    tool: Annotated[
        str | None,
        typer.Argument(
            metavar="TOOL",
            help="The tool ID; with none, jl asks which. IDs: jl connect --list.",
        ),
    ] = None,
    yes: cli_options.YesOption = False,
    json_output: cli_options.JsonOption = False,
) -> None:
    """Remove jl's provider and key from your coding tools.

    Your account stays signed in; jl logout also signs you out. With no tool named, jl asks which of the connected ones. Disconnecting the last tool also revokes this machine's key. The backups jl made at connect stay, and their paths are printed.

    [bold]Examples:[/bold]

      # Pick the tools to disconnect from a list
      [bold cyan]jl disconnect[/bold cyan]

      # Disconnect one tool
      [bold cyan]jl disconnect opencode[/bold cyan]
    """
    cli_options.apply_command_options(json_output=json_output, yes=yes)
    chosen = [_resolve_disconnect_tool(tool)] if tool is not None else _pick_disconnect_tools(load_connection())
    _disconnect_many(chosen, yes=yes)


def _resolve_disconnect_tool(tool_id: str) -> CodingTool:
    """Look up a tool ID for ``jl disconnect``, or die with a list pointer."""
    tool = next((t for t in TOOLS if t.id == tool_id), None)
    if tool is None:
        render.die(f"Unknown tool {tool_id}. See every tool ID: jl connect --list")
    return tool


def _pick_disconnect_tools(connection: Connection | None) -> list[CodingTool]:
    """Select connected tools to disconnect interactively, or exit cleanly if none."""
    if not _can_ask():
        raise click.MissingParameter(param_hint="'TOOL'", param_type="argument")
    connected = [tool for tool in TOOLS if connection and tool.id in connection.tools]
    if not connected:
        render.info("No tools are connected.")
        raise typer.Exit()
    if len(connected) == 1:
        return connected
    picked = render.answer(
        questionary.checkbox(
            "Disconnect which tool?",
            choices=[questionary.Choice(tool.name, tool.id) for tool in connected],
            use_search_filter=True,
            use_jk_keys=False,  # j and k must type into the filter
            instruction=(f"\n  Space toggles{render.MARKS['sep']}Enter continues{render.MARKS['sep']}type to filter"),
            style=render.PROMPT_STYLE,
        )
    )
    if not picked:
        render.info("No tools disconnected.")
        raise typer.Exit()
    return [tool for tool in connected if tool.id in picked]


def _disconnect_many(chosen: Sequence[CodingTool], *, yes: bool) -> None:
    """Preview and confirm removal for chosen tools together, then disconnect each."""
    if state.json_output:
        if not yes:
            render.die("--json requires --yes")
        files = _files_another_tool_uses(chosen, load_connection())[0]
        for tool in chosen:
            if result := disconnect_tool(tool, preview=False, keep=files):
                render.print_json(result.to_dict())
        return
    connection = load_connection()
    if connection is not None and not connection.tools:
        # A key kept by a logged-out disconnect: no tool holds it, so this run revokes it.
        for tool in chosen:
            disconnect_tool(tool, preview=False)
        return
    files, owners = _files_another_tool_uses(chosen, connection)
    plans = []
    for tool in chosen:
        if connection is None or tool.id not in connection.tools:
            render.info(f"{tool.name} isn't connected.")
            continue
        record = connection.tools[tool.id]
        plans.append((tool, plan_disconnect(tool, record, files), record))
    if not plans:
        return
    label = render.join_names([tool.name for tool, _, _ in plans])
    render.console.print()
    render.change_rows(
        [_preview_row(plan) for _, plan, _ in plans], f"jl will remove the Jarvislabs provider from {label}"
    )
    warned = set()
    for _, plan, _ in plans:
        touched = {write.path for write in plan.writes}
        for other, path in owners:
            if path in touched and (other.id, path) not in warned:
                warned.add((other.id, path))
                render.warning(
                    f"{other.name} shares {render.short_path(path)} and loses the Jarvislabs provider too. "
                    f"Run jl connect {other.id} afterwards."
                )
    render.console.print()
    if not render.confirm(f"Disconnect {label}?", skip=yes):
        return
    for index, (tool, _, _) in enumerate(plans):
        disconnect_tool(tool, preview=False, spaced=index == 0, keep=files)


def _files_another_tool_uses(
    chosen: Sequence[CodingTool], connection: Connection | None
) -> tuple[set[Path], list[tuple[CodingTool, Path]]]:
    """Return config paths written by other still-connected tools and their owners."""
    if connection is None:
        return set(), []
    chosen_ids = {tool.id for tool in chosen}
    shared: list[tuple[CodingTool, Path]] = []
    for other in TOOLS:
        if other.id in chosen_ids or other.id not in connection.tools:
            continue
        shared += [(other, path) for path in connection.tools[other.id].written]
    return {path for _, path in shared}, shared


def disconnect_tool(
    tool: CodingTool, *, spaced: bool = False, preview: bool = True, keep: Collection[Path] = ()
) -> DisconnectResult | None:
    """Remove jl's setup from one tool and revoke the machine key if it was the last.

    Returns a DisconnectResult in ``--json`` mode so batch callers can emit one JSON
    document; otherwise prints human output and returns None.
    """
    connection = load_connection()
    if connection and not connection.tools:
        # Kept by a disconnect without an API key: no tool holds this key any more.
        _revoke_unused_key(get_client(), connection)
        if state.json_output:
            return DisconnectResult(tool=tool.id, connected=False, key_revoked=True)
        render.success(f"Revoked this machine's key {connection.name}.")
        return None
    if connection is None or tool.id not in connection.tools:
        if state.json_output:
            return DisconnectResult(tool=tool.id, connected=False)
        render.info(f"{tool.name} isn't connected.")
        return None
    # A printed tool counts too: it may still hold the key by hand.
    last = len(connection.tools) == 1
    client = None
    if last:
        # Without an API key (after jl logout), clean files now and defer revocation until login.
        with contextlib.suppress(JarvislabsError):
            client = Client()
    record = connection.tools[tool.id]
    plan = plan_disconnect(tool, record, keep)
    if not state.json_output and preview:
        render.change_rows([_preview_row(plan)])
    if preview and plan.writes and not render.confirm(f"Disconnect {tool.name}?", skip=state.yes):
        return None

    apply_plan(plan, record)
    del connection.tools[tool.id]
    # Save before revoking so a failed revoke leaves the key stored rather than a tool pointing at it.
    save_connection(connection)
    if client:
        try:
            _revoke(client, connection.key_id)
        except JarvislabsError as e:
            render.die(f"Disconnected {tool.name}, but jl couldn't revoke this machine's key {connection.name}: {e}")
        save_connection(None)
    backups = tuple(str(backup) for backup in record.backups if backup.exists())
    revoked = client is not None
    if state.json_output:
        files = tuple(str(w.path) for w in plan.writes)
        return DisconnectResult(tool=tool.id, files=files, backups=backups, key_revoked=revoked)
    hints = []
    if revoked:
        hints.append(f"revoked this machine's key {connection.name}")
    elif last:
        hints.append(
            f"Run `jl setup`, then `jl disconnect {tool.id}` again to revoke this machine's key, "
            f"or revoke {connection.name} at {API_KEYS_URL}."
        )
    hints += [f"your config from before jl is still at {render.short_path(Path(backup))}" for backup in backups]
    if tool.key_by_hand:
        leftover = "but no longer works" if revoked else "unused"
        hints.append(f"a key you pasted into {tool.name} stays there, {leftover}")
    if spaced:
        render.console.print()
    render.success(f"{tool.name} disconnected", "\n".join(hints))
    return None


def _preview_row(plan: ConfigPlan) -> render.ChangeRow:
    """Convert a ConfigPlan into a ChangeRow for preview rendering."""
    preview = plan.preview
    files = render.paths_label([write.path for write in plan.writes])
    note = preview.detail if files else ""
    return render.ChangeRow(preview.change, plan.tool.name, files or preview.detail, preview.replaces, note)


def _test_request(api_key: str, model: str) -> None:
    """Send a minimal chat request with api_key to verify setup, exiting 1 on error."""
    started = time.monotonic()
    try:
        with render.spinner(f"Testing {model}..."):
            Client(api_key=api_key).models.chat(model, [{"role": "user", "content": "Say OK."}], max_tokens=16)
    except JarvislabsError as e:
        render.error(
            f"Test request to {model} failed", f"{e}\nYour tools are set up; they work once requests go through."
        )
        raise typer.Exit(1) from None
    render.info(f"API test passed in {time.monotonic() - started:.1f} s")


def _print_tools() -> None:
    """Print every coding tool ID, display name, and support level."""
    rows = [
        {
            "id": tool.id,
            "name": tool.name,
            "support": tool.support,
            "printable": is_printable(tool),
        }
        for tool in TOOLS
    ]
    if state.json_output:
        render.print_json(rows)
        return
    render.heading("Coding tools")
    shown = set()
    for row in rows:
        label = "connect" if row["support"] == "connect" else "coming soon"
        shown.add(label)
        render.stdout_console.print(f"  {row['id']:<16} {row['name']:<22} {label}", highlight=False)
    # On stdout with the rows so piping --list keeps the whole table.
    render.stdout_console.print()
    for term, meaning in (
        ("connect", "jl writes the config"),
        ("coming soon", "jl connect <id> links its docs"),
    ):
        if term in shown:
            render.stdout_console.print(f"  {term:<12} {meaning}", style="dim", highlight=False)


def _start_command(tool: CodingTool) -> str:
    """Return the command or app-open instruction for starting tool."""
    if tool.kind == "vscode":
        return "open VS Code"
    if tool.apps and not is_launchable(tool):
        return f"open {tool.name}"
    return shlex.join(tool.launch)


def _key_steps(tool: CodingTool, key: str, reason: str = "add") -> str:
    """Format numbered steps to paste key into a tool's keychain.

    Copies the key to the clipboard when available; otherwise displays it inline.
    """
    copied = _copy_to_clipboard(key)
    action = {
        "add": ", paste your key",
        "check": "; if it has no key, paste yours",
        "replace": ", paste the new key over the old one",
    }[reason]
    paste = f"{action} (it's on your clipboard)" if copied else f"{action} (shown below)"
    # Over SSH, this machine's OS isn't the one the user's desktop app runs on.
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        palette = "Cmd-Shift-P on a Mac, Ctrl-Shift-P elsewhere"
    else:
        palette = "Cmd-Shift-P" if sys.platform == "darwin" else "Ctrl-Shift-P"
    steps = []
    for i, step in enumerate(tool.key_by_hand, 1):
        steps.append(f"{i}. {step.format(palette=palette, paste=paste)}")
        if not copied and "{paste}" in step:
            steps.append(f"   {key}")
    if tool.docs_url:
        steps.append(f"More help: {tool.docs_url}")
    return "\n".join(steps)


def _copy_to_clipboard(text: str) -> bool:
    """Copy text to the local OS clipboard, returning False over SSH or if unavailable."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    if sys.platform == "darwin":
        commands = [["pbcopy"]]
    elif sys.platform == "win32":
        commands = [["clip"]]
    else:
        commands = []
        if os.environ.get("WAYLAND_DISPLAY"):
            commands.append(["wl-copy"])
        if os.environ.get("DISPLAY"):
            commands += [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    for command in commands:
        try:
            subprocess.run(command, input=text.encode(), check=True, timeout=5, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            continue
        return True
    return False


def _resolve_connect_tools(ids: list[str] | None) -> list[CodingTool]:
    """Resolve tool IDs for ``jl connect``, or return [] to open the picker."""
    if not ids:
        if state.json_output or not render.can_prompt():
            render.die("Name the tools to connect, e.g. jl connect opencode.")
        return []
    by_id = {tool.id: tool for tool in TOOLS}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        render.die(f"Unknown tool {', '.join(unknown)}. See every tool ID: jl connect --list")
    for tool in (by_id[i] for i in ids):
        if tool.support == "coming_soon":
            render.die(f"{tool.name} is coming soon: see {tool.docs_url}")
    return [by_id[i] for i in ids]


def _stop_without_a_tool() -> None:
    """Print three installable tools and exit 0 when no supported tool is installed."""
    supported = [tool for tool in TOOLS if is_connectable(tool)]
    if any(is_installed(tool) for tool in supported):
        return
    # Three popular ones so the list stays short; --list has the rest.
    offered = [tool for i in ("opencode", "pi", "kilo") for tool in supported if tool.id == i]
    width = max(len(tool.name) for tool in offered)
    body = Text()
    body.append("Install one, then run ")
    body.append("jl connect", render.ACCENT_BOLD)
    body.append(":\n")
    for tool in offered:
        body.append(f"{tool.name:<{width}}  ", "bold")
        body.append_text(render.link(tool.install_url or ""))
        body.append("\n")
    body.append("\nEvery tool jl knows: ")
    body.append("jl connect --list", render.ACCENT_BOLD)
    body.append("\n\nJust installed one? Open a new terminal, then run ")
    body.append("jl connect", render.ACCENT_BOLD)
    body.append(".")

    render.console.print()
    render.warning("No supported coding tool found", body)
    raise typer.Exit()


def _stop_if_up_to_date(connection: Connection | None, models: tuple[ModelInfo, ...], client: Client) -> None:
    """Exit 0 early if every installed tool is already connected and current."""
    supported = [tool for tool in TOOLS if is_connectable(tool)]
    installed_tools = [tool for tool in supported if is_installed(tool)]
    if not connection or not installed_tools:
        return
    if not {tool.id for tool in installed_tools} <= set(connection.tools):
        return
    # A key revoked on the console leaves every tool broken: continue so a new key is created.
    if connection.key_id not in {key.id for key in client.account.list_api_keys()}:
        return
    try:
        if not all(_refreshes_to_nothing(tool, connection, models) for tool in installed_tools):
            return
    except JarvislabsError:
        return
    label = render.join_names([tool.name for tool in installed_tools])
    render.success(f"{label} {'is' if len(installed_tools) == 1 else 'are'} already connected")
    render.next_step("check or change them:", ["jl status", "jl disconnect <tool>"])
    raise typer.Exit()


def _pick_connect_tools(show_all: bool = False) -> list[CodingTool]:
    """Prompt for installed tools to connect, auto-selecting if only one is installed."""
    supported = [tool for tool in TOOLS if is_connectable(tool)]
    ticked = [tool for tool in supported if is_installed(tool)]
    if len(ticked) == 1 and not show_all:
        render.hint_line(f"{ticked[0].name} is the only installed tool; `jl connect --all` lists the others.")
        render.console.print()
        return ticked
    choices: list[questionary.Choice] = [questionary.Choice(tool.name, tool.id, checked=True) for tool in ticked]
    if show_all:
        groups = (
            ("Not installed: jl connect <id> says where to get it", [tool for tool in supported if tool not in ticked]),
            (
                "Coming soon: jl connect <id> links its docs",
                [tool for tool in TOOLS if tool.support == "coming_soon"],
            ),
        )
        for heading, group in groups:
            if group:
                choices.append(questionary.Separator(heading))
                choices += [questionary.Choice(tool.name, tool.id, disabled=f"jl connect {tool.id}") for tool in group]
    picked = render.answer(
        questionary.checkbox(
            "Connect which tools?",
            choices=choices,
            use_search_filter=True,
            use_jk_keys=False,  # j and k must type into the filter
            instruction=(f"\n  Space toggles{render.MARKS['sep']}Enter continues{render.MARKS['sep']}type to filter"),
            style=render.PROMPT_STYLE,
        )
    )
    if not picked:
        _leave_for_now()
    return [tool for tool in TOOLS if tool.id in picked]


def _install_hint(tool: CodingTool) -> str:
    """Return the install URL or VS Code extension install command for tool."""
    if tool.kind == "vscode":
        return " ".join(("code", "--install-extension", *tool.extension))
    return tool.install_url or ""


def _filter_ready_tools(chosen: Sequence[CodingTool], *, skipped: list[tuple[str, str]]) -> list[CodingTool]:
    """Filter chosen tools to those installed, version-compatible, and writable now.

    Appends skip reasons to ``skipped`` and exits 1 if no tool remains.
    """
    ready = []
    for tool in chosen:
        if not is_installed(tool):
            if tool.kind == "vscode":
                reason, where = "the extension isn't installed", f"Install it with `{_install_hint(tool)}`"
            else:
                reason, where = "not installed", f"Install it from {_install_hint(tool)}"
            skipped.append((f"{tool.name} skipped: {reason}", f"{where}, then run `jl connect {tool.id}`."))
            continue
        if tool.id == "cline-vscode" and is_vscode_running():
            skipped.append((f"{tool.name} skipped: VS Code is running", VSCODE_RUNNING_HINT))
            continue
        try:
            check_version(tool)
        except JarvislabsError as e:
            skipped.append((f"{tool.name} skipped", str(e)))
            continue
        ready.append(tool)
    if not ready:
        _report_skipped(skipped, connected=False)
    return ready


def _report_skipped(skipped: Sequence[tuple[str, str]], *, connected: bool) -> None:
    """Print warnings for skipped tools and exit 1 if nothing can be connected."""
    for headline, hint in skipped:
        render.warning(headline, hint)
    if skipped:
        render.console.print()
    if not connected:
        raise typer.Exit(1)


def _resolve_printable_tool(tool_id: str) -> CodingTool:
    """Look up a tool ID for ``jl connect --print``, or die with supported choices."""
    tool = next((t for t in TOOLS if t.id == tool_id and is_printable(t)), None)
    if tool is None:
        coming = next((t for t in TOOLS if t.id == tool_id and t.support == "coming_soon"), None)
        if coming:
            render.die(f"{coming.name} is coming soon: see {coming.docs_url}")
        choices = ", ".join(t.id for t in TOOLS if is_printable(t))
        render.die(f"jl can't print a config for {tool_id}. Choose from: {choices}.")
    return tool


def _continue_on_wallet(wallet: bool, dry_run: bool) -> None:
    """Confirm wallet billing or prompt to pay from wallet, subscribe, or exit.

    Persists ``pays_from_wallet = true`` when the user chooses wallet billing outside dry runs.
    """
    if wallet or wallet_chosen():
        _warn_on_wallet()
        return
    if state.yes or not _can_ask():
        render.die(f"{NO_SUBSCRIPTION_FOUND} To pay from your wallet instead, run jl connect --wallet.")
    # One warning per screen: the state here, the cost after the choice (_warn_on_wallet).
    render.console.print(
        Text.assemble(
            ("No subscription on this account.", "bold"), (" Just subscribed? It can take a minute to show.", "dim")
        )
    )
    render.console.print()
    choice = render.answer(
        questionary.select(
            "How do you want to pay for requests?",
            # Wallet first: Enter must not open a purchase page by accident.
            choices=["Continue on wallet", "Subscribe now", NOT_NOW],
            instruction="(arrow keys, Enter)",
            style=render.PROMPT_STYLE,
        )
    )
    if choice == NOT_NOW:
        _leave_for_now()
    if choice == "Subscribe now":
        subscribe()
        raise typer.Exit()
    _warn_on_wallet()
    if dry_run:
        return
    saved = load_config()
    saved["pays_from_wallet"] = True
    save_config(saved)


def _warn_on_wallet() -> None:
    """Warn that requests are billed to the wallet and show how to subscribe."""
    render.warning("On wallet (no subscription)", "Requests are charged to your wallet. Run `jl subscribe` for a plan.")
    render.console.print()


def _leave_for_now() -> NoReturn:
    """Print how to resume ``jl connect`` later and exit 0."""
    render.next_step("set up a coding tool when you want:", ["jl connect"])
    raise typer.Exit()


def _ensure_machine_key(client: Client, kind: Literal["payg", "subscription"], rotate: bool) -> tuple[Connection, bool]:
    """Return this machine's active Connection and whether a new key was created.

    Replaces the saved key when ``rotate`` is True, the key was revoked remotely, or
    billing kind changes (switching wallet -> plan asks confirmation unless ``--yes``).
    Revokes the previous key before creating the replacement (which reuses the same name)
    and may prompt to free a key slot at the account cap; warns if creation aborts after
    revocation so the user knows connected tools hold a dead key.
    """
    connection = load_connection()
    replaced_key = None
    if connection and connection.key_id not in {key.id for key in client.account.list_api_keys()}:
        render.info(f"This machine's key {connection.name} was revoked, so jl creates a new one.")
    elif connection:
        switch = connection.kind != kind and (kind == "payg" or _agrees_to_switch())
        if not (switch or rotate):
            return connection, False
        kind = kind if switch else connection.kind
        _revoke(client, connection.key_id)
        replaced_key = connection.name
    try:
        key = _create_key(client, kind)
    except JarvislabsError as e:
        if replaced_key:
            raise JarvislabsError(
                f"{e} jl had already revoked {replaced_key}, so your connected tools hold a dead key: "
                "run jl connect to write a new one."
            ) from e
        raise
    except (SystemExit, typer.Exit):
        if replaced_key:
            render.warning(
                f"Your connected tools hold a dead key ({replaced_key} was already revoked)",
                "Run `jl connect` once the issue above is resolved to write a new key.",
            )
        raise
    tools = connection.tools if connection else {}
    connection = Connection(key_id=key.id, name=key.name, kind=key.kind, token=key.token, tools=tools)
    # Persist immediately because the server returns the key secret only once.
    save_connection(connection)
    return connection, True


def _agrees_to_switch() -> bool:
    """Ask whether to switch from wallet billing to the active subscription."""
    if state.yes:
        render.info("You have a subscription now, so jl switches this machine's tools to your plan.")
        return True
    if _can_ask():
        return render.confirm(SWITCH_TO_PLAN)
    render.info(SWITCH_HINT)
    return False


def _create_key(client: Client, kind: Literal["payg", "subscription"]) -> CreatedApiKey:
    """Create this machine's API key of kind, revoking and aborting on kind mismatch."""
    key = _create_api_key_with_retry(client, kind)
    if key.kind != kind:
        # Never write a key billed differently than requested into a tool config.
        try:
            _revoke(client, key.id)
        except JarvislabsError as error:
            render.die(
                Text.assemble(
                    f"jl couldn't revoke the key {key.name} it just created ({error}). Revoke it at ",
                    render.link(API_KEYS_URL),
                    ".",
                )
            )
        expected = "subscription" if kind == "subscription" else "wallet"
        render.die(f"The server created a {key.kind} key instead of a {expected} key, so jl revoked it.")
    return key


def _create_api_key_with_retry(client: Client, kind: Literal["payg", "subscription"]) -> CreatedApiKey:
    """Create this machine's API key, retrying after 409 name or 429 cap errors."""
    name = _key_name()
    # A full account can need both: a free slot (429), then the name freed (409).
    for _ in range(2):
        try:
            with render.spinner("Creating this machine's key..."):
                return client.account.create_api_key(name, kind)
        except APIError as error:
            if error.status_code == 409:
                _revoke_lost_key(client, name)
            elif error.status_code == 429:
                _free_a_key_slot(client, error.message)
            else:
                raise
    with render.spinner("Creating this machine's key..."):
        return client.account.create_api_key(name, kind)


def _revoke_lost_key(client: Client, name: str) -> None:
    """Revoke any account key named name whose secret this machine no longer has."""
    for key in client.account.list_api_keys():
        if key.name == name:
            _revoke(client, key.id)
            render.console.print(
                Text(f"Revoked the key {name}, whose secret this machine no longer has.", "dim"), highlight=False
            )


def _free_a_key_slot(client: Client, cap_message: str) -> None:
    """Revoke this machine's lost key or prompt to free another jl key at the cap."""
    keys = client.account.list_api_keys()
    if any(key.name == _key_name() for key in keys):
        _revoke_lost_key(client, _key_name())
        return
    ours = [key for key in keys if key.name.startswith("jl-")]
    rows = {
        key.id: (
            key.name,
            "plan" if key.kind == "subscription" else "wallet",
            f"{key.created_at:%Y-%m-%d}" if key.created_at else "-",
        )
        for key in keys
    }
    give_up = Text(
        "\n".join([cap_message, *(f"  {name} ({pays}, created {created})" for name, pays, created in rows.values())])
        + "\n"
    )
    give_up.append_text(Text.assemble("Revoke one at ", render.link(API_KEYS_URL), ", then run jl connect again."))
    if not ours or state.yes or not _can_ask():
        render.die(give_up)
    render.warning(cap_message)
    render.info(
        "Revoking another machine's key disconnects the coding tools on that machine until it runs jl connect again."
    )
    key_id = render.select_row(
        "Revoke one of jl's keys to make room for this machine's key:",
        ("NAME", "MACHINE", "PAYS FROM", "CREATED"),
        [
            *((name, _key_machine(name), *rest) for name, *rest in (rows[key.id] for key in ours)),
            ("Keep every key", "", "", ""),
        ],
        [*(key.id for key in ours), ""],
    )
    if not key_id:
        render.die(give_up)
    _revoke(client, key_id)


def _key_machine(name: str) -> str:
    """Extract the hostname segment from a jl machine key name."""
    return re.sub(r"^jl-|-[0-9a-f]{4}$", "", name)


def _revoke_unused_key(client: Client, connection: Connection) -> None:
    """Revoke a machine key held by no tools and clear the saved connection."""
    try:
        _revoke(client, connection.key_id)
    except JarvislabsError as e:
        render.die(f"jl couldn't revoke this machine's key {connection.name}: {e}")
    save_connection(None)


def _can_ask() -> bool:
    """Return whether interactive prompting is allowed (TTY and not --json)."""
    return render.can_prompt() and not state.json_output


def _revoke(client: Client, key_id: str) -> None:
    """Revoke key_id on the account, treating an already-deleted key as success."""
    with contextlib.suppress(NotFoundError):
        client.account.revoke_api_key(key_id)


def _key_name() -> str:
    """Build this machine's deterministic key name: 'jl-<hostname>-<4 hex digits>'."""
    # macOS hostnames end in ".local".
    host = re.sub(r"[^A-Za-z0-9_-]", "-", socket.gethostname().split(".")[0])
    return f"jl-{host}-{hashlib.sha256(_machine_id().encode()).hexdigest()[:4]}"


def _machine_id() -> str:
    """Return the OS machine ID, or persist and return a fallback in config.toml."""
    machine_id = _os_machine_id()
    if machine_id:
        return machine_id
    saved = load_config()
    if "machine_id" not in saved:
        saved["machine_id"] = uuid.uuid4().hex
        save_config(saved)
    return saved["machine_id"]


def _os_machine_id() -> str | None:
    """Read the OS-provided machine identifier, or return None if unavailable."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                return str(winreg.QueryValueEx(key, "MachineGuid")[0]) or None
        if sys.platform == "darwin":
            ioreg = ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"]
            output = subprocess.run(ioreg, capture_output=True, text=True, check=True).stdout
            match = re.search(r'"IOPlatformUUID" = "([^"]+)"', output)
            return match.group(1) if match else None
        return MACHINE_ID_FILE.read_text().strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _refresh_plan(
    tool: CodingTool, connection: Connection, models: tuple[ModelInfo, ...]
) -> tuple[ConfigPlan, str | None, str | None]:
    """Build a refresh ConfigPlan with current and replacement default models."""
    current = read_default_model(tool)
    default = RECOMMENDED_MODEL if current and current not in {m.id for m in models} else None
    config = ConnectConfig(
        base_url=MODELS_API_URL,
        api_key=connection.token,
        models=models,
        default_model=default,
        include_pricing=connection.kind == "payg",
    )
    return plan_connect(tool, config), current, default


def _unchanged(plan: ConfigPlan) -> bool:
    """Return whether every file in plan already matches disk byte-for-byte."""
    return all(write.path.exists() and write.path.read_text(encoding="utf-8") == write.text for write in plan.writes)


def _refreshes_to_nothing(tool: CodingTool, connection: Connection, models: tuple[ModelInfo, ...]) -> bool:
    """Return whether refreshing tool against models would produce no file changes."""
    return _unchanged(_refresh_plan(tool, connection, models)[0])


def refresh_connected() -> int:
    """Refresh model catalogs in all connected coding tools; return changed count.

    Keeps each tool's default model unless the catalog dropped it, in which case it
    falls back to RECOMMENDED_MODEL with a warning. Reports problems as warnings so
    ``jl update`` can finish cleanly.
    """
    connection = load_connection()
    if not connection:
        return 0
    connected = [tool for tool in TOOLS if is_connectable(tool) and tool.id in connection.tools]
    if not connected:
        return 0
    try:
        models = tuple(Client().models.list())
    except JarvislabsError as e:
        render.warning(f"Could not refresh the models in your coding tools: {e}")
        return 0
    refreshed = 0
    for tool in connected:
        if tool.id == "cline-vscode" and is_vscode_running():
            render.warning(f"{tool.name} skipped: VS Code is running", VSCODE_RUNNING_HINT)
            continue
        try:
            plan, current, default = _refresh_plan(tool, connection, models)
            if _unchanged(plan):
                continue
            connection.tools[tool.id] = apply_plan(plan, connection.tools.get(tool.id))
            save_connection(connection)
        except (JarvislabsError, OSError) as e:
            render.warning(f"Could not refresh {tool.name}: {e}" if isinstance(e, OSError) else str(e))
            continue
        refreshed += 1
        render.success(f"Refreshed {tool.name}." if tool.one_model else f"Refreshed {tool.name}: {len(models)} models.")
        if default:
            render.warning(f"{current} is no longer offered, so {tool.name}'s default model is now {default}.")
    return refreshed
