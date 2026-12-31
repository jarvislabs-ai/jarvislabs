"""`jl usage` and `jl subscribe`: manage the account's Models API coding plan."""

from __future__ import annotations

import os
import sys
import webbrowser
from typing import Annotated, Literal

import typer
from rich.text import Text

from jarvislabs.cli import options as cli_options, render, state
from jarvislabs.cli.app import app, get_client
from jarvislabs.constants import SUBSCRIBE_URL
from jarvislabs.exceptions import NotFoundError

NO_SUBSCRIPTION = Text.assemble("No subscription. Subscribe at ", render.link(SUBSCRIBE_URL))

usage_app = typer.Typer(
    context_settings=cli_options.HELP_CONTEXT,
    name="usage",
    help="Your plan's usage and limits, use balance, and billing. With no command, shows usage.",
    invoke_without_command=True,
)
app.add_typer(usage_app, rich_help_panel="Coding plan")


@usage_app.callback()
def usage_show(ctx: typer.Context, json_output: cli_options.JsonOption = False) -> None:
    """Show your plan, its renewal date and limits."""
    if ctx.invoked_subcommand:
        return
    cli_options.apply_command_options(json_output=json_output)
    with render.spinner("Fetching subscription..."):
        usage = get_client().subscription.usage()

    if state.json_output:
        render.print_json({"usage": usage})
        return
    if usage is None:
        render.warning("No subscription", "Requests are charged to your wallet.")
        render.next_step("get a plan", ["jl subscribe"])
        return
    render.subscription_usage(usage)
    windows = usage.windows
    # A window under 80% still has room, so the wallet is not the next step yet.
    near_a_limit = any(w.percent_used >= 80 for w in (windows.five_hour, windows.weekly, windows.monthly))
    if not usage.use_balance and near_a_limit:
        render.next_step("pay from your wallet once a limit is reached", ["jl usage use-balance on"])


@usage_app.command("use-balance")
def use_balance(
    setting: Annotated[Literal["on", "off"], typer.Argument(metavar="on|off")],
    json_output: cli_options.JsonOption = False,
) -> None:
    """Pay from wallet past plan limits (on), or refuse those requests (off)."""
    cli_options.apply_command_options(json_output=json_output)
    try:
        with render.spinner("Saving..."):
            on = get_client().subscription.set_use_balance(setting == "on")
    except NotFoundError:
        render.die(NO_SUBSCRIPTION)

    if state.json_output:
        render.print_json({"use_balance": on})
        return
    if on:
        render.success("Use balance is on: once the plan's limits are reached, requests are paid from your wallet.")
    else:
        render.success("Use balance is off: once the plan's limits are reached, requests are refused until they reset.")


@usage_app.command("manage")
def manage() -> None:
    """Open your billing page, where you manage or cancel your subscription."""
    cli_options.apply_command_options()
    try:
        with render.spinner("Opening the billing page..."):
            url = get_client().subscription.portal_url()
    except NotFoundError:
        render.die(NO_SUBSCRIPTION)
    _open_url(url)


@app.command(rich_help_panel="Coding plan")
def subscribe() -> None:
    """Open the page where you subscribe to a Models API plan."""
    cli_options.apply_command_options()
    _open_url(SUBSCRIBE_URL)
    render.next_step("after paying, connect your tools", ["jl connect"])


def _open_url(url: str) -> None:
    """Open url in the browser and print it, or only print it in headless sessions."""
    # Without a desktop (over SSH, or Linux without X11 or Wayland), webbrowser falls back to a
    # text browser that takes over the terminal. BROWSER names one that works there, such as VS Code
    # Remote-SSH's and Codespaces', which opens the page in the user's own browser.
    no_desktop = not os.environ.get("BROWSER") and (
        os.environ.get("SSH_CONNECTION")
        or (
            sys.platform not in ("darwin", "win32")
            and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        )
    )
    if no_desktop:
        render.stdout_console.print(Text.assemble("Open ", render.link(url), " in your browser."), soft_wrap=True)
        return
    render.stdout_console.print(Text.assemble("Opening ", render.link(url)), soft_wrap=True)
    webbrowser.open(url)
