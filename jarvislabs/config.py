"""Config file R/W, token storage, atomic writes.

Config lives at ~/.config/jl/config.toml (XDG-compliant via platformdirs).
Token precedence: explicit arg > JL_API_KEY env var > config file > error.

The [connect] table holds this machine's Models API key and, per connected coding tool,
its persisted ToolRecord (overwritten values, backups, created files, and FileManifests).
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

import tomli_w
from platformdirs import user_config_dir

from jarvislabs.exceptions import JarvislabsError

CONFIG_DIR_NAME = "jl"
CONFIG_FILE = "config.toml"
ENV_VAR = "JL_API_KEY"


def config_dir() -> Path:
    """Platform-appropriate config directory (e.g. ~/.config/jl/)."""
    return Path(user_config_dir(CONFIG_DIR_NAME))


def config_path() -> Path:
    return config_dir() / CONFIG_FILE


def load_config() -> dict:
    """Read config.toml. Returns empty dict if file doesn't exist or is malformed."""
    path = config_path()
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text())
    except (tomllib.TOMLDecodeError, OSError):
        return {}


def write_private(path: Path, data: bytes) -> None:
    """Write bytes atomically with 0o600 permissions, creating parent folders.

    Writes through symlinks so dotfiles-managed configs keep their links. Cleans up
    the temp file on failure.
    """
    # Follow a link so the user's dotfiles stay the real config instead of being replaced by a copy.
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def save_config(config: dict) -> None:
    """Overwrite config.toml atomically with owner-only permissions."""
    write_private(config_path(), tomli_w.dumps(config).encode())


@dataclass(frozen=True)
class FileManifest:
    """What `jl connect` wrote to one config file for clean disconnect.

    Attributes:
        fmt: File format ("jsonc", "toml", "yaml", or "block").
        hashes: Per key path jl set, hash of the value last written; mismatch means user edit.
        parents: Pre-existing objects holding a key path jl added, restored if left empty.
        kept: Key paths disconnect leaves in place (e.g. Cline's schema version).
        items: Per shared-list key path, hashes of the entries jl wrote there.
    """

    fmt: Literal["jsonc", "toml", "yaml", "block"]
    hashes: dict[tuple[str, ...], str] = field(default_factory=dict)
    parents: tuple[tuple[str, ...], ...] = ()
    kept: tuple[tuple[str, ...], ...] = ()
    items: dict[tuple[str, ...], tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolRecord:
    """Persisted connection state for one coding tool.

    Attributes:
        values: Per config file, key paths jl overwrote mapped to their prior values.
        backups: Original config copies saved as "<config>.jl-backup".
        created: Config files created by jl (so no backup exists).
        written: Per config file, the FileManifest of what jl wrote.
    """

    values: dict[Path, dict[tuple[str, ...], object]] = field(default_factory=dict)
    backups: tuple[Path, ...] = ()
    created: tuple[Path, ...] = ()
    written: dict[Path, FileManifest] = field(default_factory=dict)


@dataclass
class Connection:
    """This machine's Models API key and connected coding tools.

    Attributes:
        key_id: Backend API key ID.
        name: Key name ("jl-<hostname>-<4 hex digits>").
        kind: Billing source: "subscription" (plan) or "payg" (wallet).
        token: Key secret (returned only on creation).
        tools: Per connected tool ID, its persisted connection record.
    """

    key_id: str
    name: str
    kind: Literal["payg", "subscription"]
    token: str
    tools: dict[str, ToolRecord] = field(default_factory=dict)


def load_connection() -> Connection | None:
    """Return this machine's saved key and connected tools, or None if unset.

    Raises:
        JarvislabsError: The [connect] table in config.toml is incomplete or malformed.
    """
    table = load_config().get("connect")
    if not table:
        return None
    try:
        return _connection_from(table)
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        raise JarvislabsError(
            f"Can't read this machine's saved connection in {config_path()}: {e}. "
            "Edit the file, or remove its [connect] table to start over."
        ) from e


def _connection_from(table: dict) -> Connection:
    """Parse a Connection from config.toml's [connect] table."""
    tools = {}
    for tool_id, record in table.get("tools", {}).items():
        values: dict[Path, dict[tuple[str, ...], object]] = {}
        for entry in record.get("replaced", []):
            values.setdefault(Path(entry["file"]), {})[tuple(entry["path"])] = json.loads(entry["value"])
        backups = tuple(Path(p) for p in record.get("backups", []))
        created = tuple(Path(p) for p in record.get("created", []))
        written = {
            Path(entry["file"]): FileManifest(
                entry["format"],
                {tuple(path): digest for path, digest in zip(entry["paths"], entry["hashes"], strict=True)},
                tuple(tuple(path) for path in entry["parents"]),
                tuple(tuple(path) for path in entry["kept"]),
                {tuple(path): tuple(digests) for path, digests in zip(entry["lists"], entry["items"], strict=True)},
            )
            for entry in record.get("written", [])
        }
        tools[tool_id] = ToolRecord(values, backups, created, written)
    return Connection(table["id"], table["name"], table["kind"], table["token"], tools)


def wallet_chosen() -> bool:
    """Return whether this machine is set to pay from the wallet."""
    config = load_config()
    return config.get("connect", {}).get("kind") == "payg" or bool(config.get("pays_from_wallet"))


def save_connection(connection: Connection | None) -> None:
    """Save or clear this machine's [connect] table in config.toml.

    Clearing a wallet key preserves ``pays_from_wallet = true`` so the choice outlasts
    the key; saving any key removes that flag because the key's kind carries it.
    """
    config = load_config()
    old = config.pop("connect", None)
    if connection is None and old and old.get("kind") == "payg":
        config["pays_from_wallet"] = True
    if connection is not None:
        config.pop("pays_from_wallet", None)
        config["connect"] = {
            "id": connection.key_id,
            "name": connection.name,
            "kind": connection.kind,
            "token": connection.token,
            "tools": {
                tool_id: {
                    # Values are stored as JSON, since TOML has no null.
                    "replaced": [
                        {"file": str(path), "path": list(key_path), "value": json.dumps(value)}
                        for path, paths in record.values.items()
                        for key_path, value in paths.items()
                    ],
                    "backups": [str(path) for path in record.backups],
                    "created": [str(path) for path in record.created],
                    "written": [
                        {
                            "file": str(path),
                            "format": manifest.fmt,
                            "paths": [list(key_path) for key_path in manifest.hashes],
                            "hashes": list(manifest.hashes.values()),
                            "parents": [list(key_path) for key_path in manifest.parents],
                            "kept": [list(key_path) for key_path in manifest.kept],
                            "lists": [list(key_path) for key_path in manifest.items],
                            "items": [list(digests) for digests in manifest.items.values()],
                        }
                        for path, manifest in record.written.items()
                    ],
                }
                for tool_id, record in connection.tools.items()
            },
        }
    save_config(config)


def resolve_token(explicit: str | None = None) -> str | None:
    """Return the API token using precedence: explicit > env > config file.

    Returns None if no token found anywhere (caller decides how to handle).
    """
    if explicit:
        return explicit

    from_env = os.environ.get(ENV_VAR)
    if from_env:
        return from_env

    config = load_config()
    return config.get("auth", {}).get("token")
