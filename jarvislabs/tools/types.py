"""Shared types and constants for coding tool configuration."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ruamel.yaml.error import YAMLError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from jarvislabs.config import ToolRecord
    from jarvislabs.config_edit import KeyPath
    from jarvislabs.models import ModelInfo

# Provider ID written into each tool; models are selected as "jarvislabs/<model>".
PROVIDER_ID = "jarvislabs"
# Config reads fail on syntax errors (ValueError, YAMLError) and unexpected shapes (e.g. string where dict expected).
CONFIG_ERRORS = (ValueError, TypeError, AttributeError, KeyError, YAMLError)
# Cline holds a single OpenAI-compatible provider slot, which jl takes over.
CLINE_SLOT: KeyPath = ("providers", "openai-compatible")


@dataclass(frozen=True)
class ConnectConfig:
    """Inputs passed to a tool config writer.

    Attributes:
        default_model: Model ID to set as default, or None to leave the tool's default unchanged.
        include_pricing: Include per-token USD prices for wallet billing; False on plan billing.
    """

    base_url: str
    api_key: str
    models: tuple[ModelInfo, ...]
    default_model: str | None
    include_pricing: bool = False


@dataclass(frozen=True)
class ConfigEdit:
    """Edits to apply to one tool config file.

    Attributes:
        fmt: File format for edit_config, or "block" for a comment-marked block file.
        values: Mapping of key paths to values; for "block", the block lines live at ().
        keep: Key paths left in place on disconnect (e.g. Cline's schema version).
        items: Entries owned by jl inside lists shared with user entries.
        delete: Key paths to remove (e.g. models dropped from the catalog).
    """

    path: Path
    fmt: Literal["jsonc", "toml", "yaml", "block"]
    values: Mapping[KeyPath, object]
    keep: tuple[KeyPath, ...] = ()
    items: Mapping[KeyPath, Sequence[object]] = dataclasses.field(default_factory=dict)
    delete: tuple[KeyPath, ...] = ()


@dataclass(frozen=True)
class CodingTool:
    """A coding tool supported or tracked by `jl connect`.

    Attributes:
        id: CLI identifier (e.g. "opencode").
        kind: "cli" for a PATH executable, "vscode" for a VS Code extension.
        support: "connect" when jl writes its config, "coming_soon" otherwise.
        launch: Command argv that launches the tool in the current directory.
        writer: Builds ConfigEdits for a ConnectConfig, or None if not writable.
        note: Post-connect note template with "{model}" placeholder.
        one_model: True when the tool stores only the default model, not the full catalog.
        extension: VS Code extension ID followed by install flags.
        min_version: Minimum "<major>.<minor>.<patch>" required for jl's config format.
        apps: App bundle/binary paths checked when the CLI command is not on PATH.
        key_by_hand: Numbered manual key steps ("{palette}", "{paste}") when jl cannot write the key.
    """

    id: str
    name: str
    kind: Literal["cli", "vscode"]
    support: Literal["connect", "coming_soon"]
    launch: tuple[str, ...]
    writer: Callable[[ConnectConfig], tuple[ConfigEdit, ...]] | None = None
    docs_url: str | None = None
    note: str | None = None
    one_model: bool = False
    extension: tuple[str, ...] = ()
    install_url: str | None = None
    min_version: str | None = None
    apps: tuple[str, ...] = ()
    key_by_hand: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileWrite:
    """Planned contents for one config file; ``text=None`` deletes the file."""

    path: Path
    text: str | None


@dataclass(frozen=True)
class ChangePreview:
    """Summary of what a ConfigPlan does for preview rendering.

    Attributes:
        change: "add", "update", "change" (replaces user settings), or "remove".
        replaces: User settings replaced or overridden, or empty.
        detail: Extra row note (e.g. "default model only"), or empty.
    """

    change: Literal["add", "update", "change", "remove"]
    replaces: str = ""
    detail: str = ""


@dataclass(frozen=True)
class ConfigPlan:
    """Planned config file changes for connecting or disconnecting a coding tool."""

    tool: CodingTool
    writes: tuple[FileWrite, ...]
    record: ToolRecord
    preview: ChangePreview
