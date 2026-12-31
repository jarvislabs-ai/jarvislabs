"""Tool detection, config planning, atomic apply, and snippet formatting."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from ruamel.yaml.error import YAMLError

from jarvislabs.config import FileManifest, ToolRecord, write_private
from jarvislabs.config_edit import (
    MISSING,
    KeyPath,
    edit_config,
    lookup_path,
    parse_config,
    read_block,
    replace_block,
)
from jarvislabs.constants import MODELS_API_URL
from jarvislabs.exceptions import JarvislabsError
from jarvislabs.tools.types import (
    CLINE_SLOT,
    CONFIG_ERRORS,
    PROVIDER_ID,
    ChangePreview,
    CodingTool,
    ConfigEdit,
    ConfigPlan,
    ConnectConfig,
    FileWrite,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

# Alphanumeric sentinel passed to writers by read_default_model so filename sanitizers accept it untouched.
_DEFAULT_MODEL_PROBE = "__jl_default_model_probe__"


@dataclass(frozen=True)
class _CleanedFile:
    text: str
    restored: tuple[str, ...]
    kept: tuple[str, ...]


def is_installed(tool: CodingTool) -> bool:
    """Return whether tool is installed on this machine."""
    if tool.kind == "vscode":
        # VS Code unpacks extensions into ~/.vscode/extensions/<id>-<version>[-<platform>] and
        # marks uninstalled ones in .obsolete until its next start.
        folder = Path.home() / ".vscode" / "extensions"
        obsolete = _obsolete_extensions(folder)
        return any(path.name not in obsolete for path in folder.glob(f"{tool.extension[0]}-*"))
    return is_launchable(tool) or any(Path(os.path.expandvars(app)).expanduser().exists() for app in tool.apps)


def _obsolete_extensions(folder: Path) -> set[str]:
    """Return uninstalled VS Code extension folder names listed in .obsolete."""
    try:
        data = json.loads((folder / ".obsolete").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return set(data) if isinstance(data, dict) else set()


def is_launchable(tool: CodingTool) -> bool:
    """Return whether tool's launch command is on PATH or in a known installer folder."""
    return _find_program(tool.launch[0]) is not None


def check_version(tool: CodingTool) -> None:
    """Reject a tool whose ``--version`` output is older than ``tool.min_version``.

    Unreadable or unparseable versions pass without error.

    Raises:
        JarvislabsError: The installed version is below ``tool.min_version``.
    """
    if not tool.min_version:
        return
    found = re.search(r"\bv?(\d+)\.(\d+)\.(\d+)", _run_output([tool.launch[0], "--version"]))
    if found and tuple(map(int, found.groups())) < tuple(map(int, tool.min_version.split("."))):
        version = ".".join(found.groups())
        raise JarvislabsError(
            f"{tool.name} {version} is too old for jl's setup: update it to {tool.min_version} or later, "
            f"then run jl connect {tool.id}."
        )


def is_connectable(tool: CodingTool) -> bool:
    """Return whether jl can write config files for tool."""
    return tool.support == "connect"


def is_printable(tool: CodingTool) -> bool:
    """Return whether ``jl connect --print`` supports tool."""
    return tool.writer is not None


def is_vscode_running() -> bool:
    """Return whether VS Code is currently running, or False if the check cannot run."""
    if sys.platform == "win32":
        argv = ["tasklist", "/FI", "IMAGENAME eq Code.exe", "/NH"]
    elif sys.platform == "darwin":
        argv = ["pgrep", "-f", "Visual Studio Code.app"]
    else:
        argv = ["pgrep", "-x", "code"]
    try:
        found = subprocess.run(argv, capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    # tasklist exits 0 whether or not it found Code.exe; pgrep exits 0 only when it did.
    return b"Code.exe" in found.stdout if sys.platform == "win32" else found.returncode == 0


def _unreadable(path: Path, error: Exception, command: str) -> JarvislabsError:
    """Build a user-facing JarvislabsError for an unreadable or malformed config file."""
    detail = (
        str(error) if isinstance(error, (OSError, ValueError, YAMLError)) else "jl expected a different shape there"
    )
    return JarvislabsError(f"Can't read {path}: {detail}. Fix the file, then run jl {command} again.")


def plan_connect(tool: CodingTool, config: ConnectConfig) -> ConfigPlan:
    """Build the connect plan for tool without writing any files.

    Raises:
        ValueError: Tool has no config writer.
        JarvislabsError: An existing config file cannot be read or parsed.
    """
    if tool.writer is None:
        raise ValueError(f"{tool.id} has no writer")
    edits = tool.writer(config)
    writes, replaced, written, block_found, overridden = [], {}, {}, False, []
    for edit in edits:
        try:
            text = edit.path.read_text(encoding="utf-8") if edit.path.exists() else ""
        except (OSError, UnicodeDecodeError) as e:
            raise _unreadable(edit.path, e, "connect") from e
        if edit.fmt == "block":
            # Removing jl's block brings back the user's own lines, so nothing is recorded as replaced.
            writes.append(FileWrite(edit.path, _edited(text, edit)))
            block_found = block_found or read_block(text) is not None
            overridden += _overridden_lines(text, str(edit.values[()]))
            written[edit.path] = FileManifest("block")
            continue
        try:
            current = parse_config(text, edit.fmt)
            new_text = _edited(text, edit)
        except CONFIG_ERRORS as e:
            raise _unreadable(edit.path, e, "connect") from e
        writes.append(FileWrite(edit.path, new_text))
        # Empty path represents the whole file (e.g. a top-level list), never a replaced scalar.
        old = {path: value for path in edit.values if path and (value := lookup_path(current, path)) is not MISSING}
        hashes = {path: _hash(value) for path, value in edit.values.items() if path not in (*edit.keep, *edit.items)}
        parents = {_holder(current, path) for path in edit.values if path not in old} - {()}
        items = {path: tuple(_hash(item) for item in ours) for path, ours in edit.items.items()}
        written[edit.path] = FileManifest(edit.fmt, hashes, tuple(sorted(parents)), edit.keep, items)
        if old:
            replaced[edit.path] = old
    preview = _build_preview(
        tool, config, replaced, {edit.path: edit.values for edit in edits}, block_found, overridden
    )
    return ConfigPlan(tool, tuple(writes), ToolRecord(replaced, written=written), preview)


def plan_disconnect(tool: CodingTool, record: ToolRecord, keep: Collection[Path] = ()) -> ConfigPlan:
    """Build the disconnect plan removing jl's entries without writing files.

    Preserves values edited by the user unless they still reference Jarvislabs. Deletes
    files created by jl once emptied, except paths in ``keep`` (shared with another tool).

    Raises:
        JarvislabsError: A config file cannot be read or parsed.
    """
    writes: list[FileWrite] = []
    restored: list[str] = []
    kept: list[str] = []
    for path, manifest in record.written.items():
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise _unreadable(path, e, "disconnect") from e
        if manifest.fmt == "block":
            new_text = replace_block(text, None)
            empty = not new_text.strip()
        else:
            try:
                cleaned = _without_jl(text, path, manifest, record.values.get(path, {}))
                new_text = cleaned.text
                restored.extend(cleaned.restored)
                kept.extend(cleaned.kept)
                # Keys kept for tool schema compatibility don't count as user content.
                fmt = cast("Literal['jsonc', 'toml', 'yaml']", manifest.fmt)
                empty = not parse_config(edit_config(new_text, fmt, {}, manifest.kept), fmt)
            except CONFIG_ERRORS as e:
                raise _unreadable(path, e, "disconnect") from e
        if path in record.created and empty and path not in keep:
            writes.append(FileWrite(path, None))
        elif new_text != text:
            writes.append(FileWrite(path, new_text))
    if len(writes) == 1:
        parts = ["delete the file jl created" if writes[0].text is None else "remove the Jarvislabs entries"]
    else:
        parts = [
            f"delete {write.path.name}"
            if write.text is None
            else f"remove the Jarvislabs entries from {write.path.name}"
            for write in writes
        ]
    if restored:
        parts.append("put back your " + ", ".join(dict.fromkeys(restored)))
    if kept:
        parts.append("kept " + ", ".join(dict.fromkeys(kept)) + ", which you changed after jl set it")
    detail = ", ".join(parts) if parts else "jl wrote no files, so only its record goes"
    return ConfigPlan(tool, tuple(writes), ToolRecord(), ChangePreview("remove", detail=detail))


def apply_plan(plan: ConfigPlan, previous: ToolRecord | None = None) -> ToolRecord:
    """Write or delete each file in plan atomically with owner-only permissions.

    Saves a one-time ``<file>.jl-backup`` copy before modifying a pre-existing file that
    jl did not create. Merges the resulting ToolRecord with ``previous`` on reconnect.
    """
    backups, created = [], []
    for write in plan.writes:
        backup = write.path.with_name(write.path.name + ".jl-backup")
        if write.text is None:
            # Never unlink symlinks (e.g. dotfiles links) or directories.
            if write.path.is_file() and not write.path.is_symlink():
                write.path.unlink()
            continue
        if not write.path.exists():
            # A dangling symlink belongs to the user, not a file jl created.
            if not write.path.is_symlink():
                created.append(write.path)
        elif not backup.exists() and not (previous and write.path in previous.created):
            write_private(backup, write.path.read_bytes())
            backups.append(backup)
        write_private(write.path, write.text.encode("utf-8"))
    now = dataclasses.replace(plan.record, backups=tuple(backups), created=tuple(created))
    return _merged(previous, now) if previous else now


def read_default_model(tool: CodingTool) -> str | None:
    """Return the Jarvislabs default model currently configured for tool, or None.

    Probes ``tool.writer`` with a sentinel model ID to locate the default-model path and
    format, then reads that path back from disk.
    """
    if tool.writer is None:
        return None
    marker = _DEFAULT_MODEL_PROBE
    # Pass the real base URL so companion checks (e.g. Aider's openai-api-base) verify it points to us.
    for edit in tool.writer(ConnectConfig(base_url=MODELS_API_URL, api_key="", models=(), default_model=marker)):
        leaves = _leaves(edit.values)
        for path, value in leaves.items():
            if not (isinstance(value, str) and marker in value):
                continue
            current: object
            try:
                text = edit.path.read_text(encoding="utf-8") if edit.path.exists() else ""
                if edit.fmt == "block":
                    value, current = _block_word(value, read_block(text) or "", marker)
                else:
                    data = parse_config(text, edit.fmt)
                    current = lookup_path(data, path)
                    # Confirm companion fields (e.g. Goose's active_provider or Cline's baseUrl) still point to us.
                    beside = [
                        (p, v)
                        for p, v in leaves.items()
                        if (p in edit.values or p[:-1] == path[:-1]) and isinstance(v, str) and v and marker not in v
                    ]
                    if any(lookup_path(data, p) != v for p, v in beside):
                        return None
            except (OSError, ValueError, YAMLError):
                return None
            prefix, suffix = value.split(marker)
            middle = current[len(prefix) : len(current) - len(suffix)] if isinstance(current, str) else ""
            return middle if middle and current == prefix + middle + suffix else None
    return None


def format_snippet(tool: CodingTool, config: ConnectConfig) -> str:
    """Return a paste-ready config snippet with key and models filled in.

    Raises:
        ValueError: Tool has no config writer.
    """
    if tool.writer is None:
        raise ValueError(f"{tool.id} has no writer")
    text = "\n".join(f"Add this to {edit.path}:\n{_edited('', edit)}" for edit in tool.writer(config))
    if config.api_key not in text:
        text += f"\nThen give {tool.name} your key: {config.api_key}\n"
    return text


def _windows_path() -> str | None:
    """Return user and machine PATH from the Windows registry, or None off Windows."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:  # pragma: no cover - os.name says Windows but there is no registry
        return None
    folders = []
    for root, key_name in (
        (winreg.HKEY_CURRENT_USER, "Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(root, key_name) as key:
                value = str(winreg.QueryValueEx(key, "Path")[0])
        except OSError:
            continue
        folders.append(_expand_windows_vars(value))
    return os.pathsep.join(folders) if folders else None


def _expand_windows_vars(value: str) -> str:
    """Expand %VAR% tokens in a Windows registry Path case-insensitively."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1).upper()
        return next((env_value for env, env_value in os.environ.items() if env.upper() == name), match.group(0))

    return re.sub(r"%([^%]+)%", replace, value)


def _path_env(name: str, program: str) -> dict[str, str] | None:
    """Return an updated env when program was found outside this process's PATH."""
    registry_path = _windows_path()
    if shutil.which(name) is None and os.path.isabs(program):
        # Found off PATH: Node scripts (e.g. Cline under nvm) locate the node binary beside them.
        path = os.path.dirname(program) + os.pathsep + (registry_path or os.environ.get("PATH", ""))
        return {**os.environ, "PATH": path}
    if registry_path:
        # Append after this window's own PATH so an active shell choice stays first.
        return {**os.environ, "PATH": os.environ.get("PATH", "") + os.pathsep + registry_path}
    return None


def _run_output(argv: list[str]) -> str:
    """Run argv with a 30s timeout and return UTF-8 stdout, or empty string on error."""
    program = _find_program(argv[0]) or argv[0]
    try:
        output = subprocess.run(
            [program, *argv[1:]], capture_output=True, timeout=30, env=_path_env(argv[0], program)
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return output.decode("utf-8", errors="replace")


def _find_program(program: str) -> str | None:
    """Locate program on PATH, Windows registry Path, or tool installer folders."""
    found = shutil.which(program)
    if found:
        return found
    registry_path = _windows_path()
    if registry_path and (found := shutil.which(program, path=registry_path)):
        return found
    xdg = os.environ.get("XDG_CONFIG_HOME")
    # nvm's own rule for its folder: $NVM_DIR, else $XDG_CONFIG_HOME/nvm, else ~/.nvm.
    nvm = Path(os.environ.get("NVM_DIR") or (Path(xdg) / "nvm" if xdg else Path.home() / ".nvm")).expanduser().resolve()
    versions = sorted(
        (nvm / "versions" / "node").glob("v*/bin"),
        key=lambda folder: [int(n) for n in re.findall(r"\d+", folder.parent.name)],
        reverse=True,
    )
    home = Path.home()
    folders = [
        home / ".opencode" / "bin",
        home / ".kilo" / "bin",
        home / ".pi" / "agent" / "bin",
        home / ".kimi-code" / "bin",
        *versions,
    ]
    # Passing path= ensures Windows resolves PATHEXT (.exe/.cmd) on Python 3.10.
    return shutil.which(program, path=os.pathsep.join(map(str, folders)))


def _holder(data: object, path: KeyPath) -> KeyPath:
    """Return the deepest existing dict ancestor of path in data, or () for root."""
    parent = path[:-1]
    while parent and not isinstance(lookup_path(data, parent), dict):
        parent = parent[:-1]
    return parent


def _hash(value: object) -> str:
    """Return a 16-char SHA-256 hex digest of value's canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _is_jl_value(manifest: FileManifest | None, path: Path, key_path: KeyPath, value: object) -> bool:
    """Return whether value matches jl's recorded hash or references Jarvislabs."""
    if manifest and manifest.hashes.get(key_path) == _hash(value):
        return True
    if manifest and any(key_path[: len(p)] == p for p in manifest.hashes if len(p) < len(key_path)):
        return True
    return PROVIDER_ID in (path.name + json.dumps([key_path, value], default=str)).lower()


def _merged(previous: ToolRecord, now: ToolRecord) -> ToolRecord:
    """Merge a reconnect's ToolRecord into the previous record."""
    values = {path: dict(paths) for path, paths in previous.values.items()}
    written = dict(previous.written)
    for path, new in now.written.items():
        before = now.values.get(path, {})
        for key_path in new.hashes:
            if key_path not in before:
                values.get(path, {}).pop(key_path, None)
            elif not _is_jl_value(previous.written.get(path), path, key_path, before[key_path]):
                values.setdefault(path, {})[key_path] = before[key_path]
        old = written.get(path)
        if old:
            # Parents are the user's only on jl's first write to the file; later ones may be jl's own.
            kept = tuple({*old.kept, *new.kept})
            new = FileManifest(new.fmt, {**old.hashes, **new.hashes}, old.parents, kept, {**old.items, **new.items})
        written[path] = new
    return ToolRecord(
        {path: paths for path, paths in values.items() if paths},
        tuple(dict.fromkeys(previous.backups + now.backups)),
        tuple(dict.fromkeys(previous.created + now.created)),
        written,
    )


def _without_jl(text: str, path: Path, manifest: FileManifest, values: Mapping[KeyPath, object]) -> _CleanedFile:
    """Remove jl's values from text, restoring user values and keeping user edits."""
    fmt = cast("Literal['jsonc', 'toml', 'yaml']", manifest.fmt)
    data = parse_config(text, fmt)
    ours = [
        key_path
        for key_path in manifest.hashes
        if (value := lookup_path(data, key_path)) is not MISSING and _is_jl_value(manifest, path, key_path, value)
    ]
    kept = tuple(
        ".".join(key_path)
        for key_path in manifest.hashes
        if key_path not in ours and lookup_path(data, key_path) is not MISSING
    )
    # A path inside another owned path goes with its parent so restoring the parent isn't undone.
    ours = [key_path for key_path in ours if not any(key_path[: len(p)] == p for p in ours if len(p) < len(key_path))]
    restore = {key_path: values[key_path] for key_path in ours if key_path in values}
    restored = tuple(".".join(key_path) for key_path in restore)
    deleted = [key_path for key_path in ours if key_path not in restore]
    for key_path, hashes in manifest.items.items():
        entries = lookup_path(data, key_path)
        if not isinstance(entries, list):
            continue
        # Entries naming Jarvislabs are removed even if edited by the user.
        left = [
            entry
            for entry in entries
            if _hash(entry) not in hashes and PROVIDER_ID not in json.dumps(entry, default=str).lower()
        ]
        if left:
            restore[key_path] = left
        else:
            deleted.append(key_path)
    text = edit_config(text, fmt, restore, deleted)
    if manifest.parents:
        # Deleting jl's last entry from an object removes the object too; put back pre-existing empty ones.
        data = parse_config(text, fmt)
        gone = [parent for parent in manifest.parents if lookup_path(data, parent) is MISSING]
        if gone:
            text = edit_config(text, fmt, {parent: {} for parent in sorted(gone, key=len)})
    return _CleanedFile(text, restored, kept)


def _leaves(values: Mapping[KeyPath, object]) -> dict[KeyPath, object]:
    """Flatten nested dict values to their full key paths."""
    leaves: dict[KeyPath, object] = {}
    for path, value in values.items():
        if isinstance(value, dict):
            leaves.update(_leaves({(*path, key): item for key, item in value.items()}))
        else:
            leaves[path] = value
    return leaves


def _edited(text: str, edit: ConfigEdit) -> str:
    """Apply a ConfigEdit to text and return the updated text."""
    if edit.fmt == "block":
        return replace_block(text, str(edit.values[()]))
    return edit_config(text, edit.fmt, edit.values, edit.delete)


def _block_word(block: str, text: str, marker: str) -> tuple[str, str | None]:
    """Return the block shell word holding marker and its match in text, or None."""
    want = next(shlex.split(line) for line in block.splitlines() if marker in line)
    i = next(i for i, word in enumerate(want) if marker in word)
    suffix = want[i + 1 :]
    for line in text.splitlines():
        words = shlex.split(line)
        if (
            len(words) >= len(want)
            and words[:i] == want[:i]
            and (not suffix or words[i + 1 : i + 1 + len(suffix)] == suffix)
        ):
            return want[i], words[i]
    return want[i], None


def _build_preview(
    tool: CodingTool,
    config: ConnectConfig,
    replaced: Mapping[Path, Mapping[KeyPath, object]],
    new: Mapping[Path, Mapping[KeyPath, object]],
    block_found: bool,
    overridden: list[str],
) -> ChangePreview:
    """Build the ChangePreview describing what connecting tool will change."""
    verb: Literal["add", "update"] = "update" if block_found else "add"
    old = []
    for file, values in replaced.items():
        for path, value in values.items():
            if _jl_own(file, path, value, config):
                verb = "update"
            elif value is None or value == new[file][path] or isinstance(value, list):
                continue
            elif path == CLINE_SLOT:
                url = lookup_path(value, ("settings", "baseUrl"))
                old.append(f"the OpenAI-compatible provider at {url} (Cline holds only one)")
            else:
                # Show replaced string values as-is, except secrets which are shown by key path.
                key = new[file][path] == config.api_key
                old.append(value if isinstance(value, str) and not key else ".".join(path))
    parts = [f"replaces {', '.join(old)}"] if old else []
    parts += [f"overrides your {', '.join(overridden)}"] if overridden else []
    detail = "default model only" if tool.one_model else ""
    return ChangePreview("change" if parts else verb, ", ".join(parts), detail)


def _overridden_lines(text: str, block: str) -> list[str]:
    """Return user lines outside jl's block that set Crush's model large/small slots."""
    kinds = {tuple(line.split()[:2]) for line in block.splitlines()} & {("model", "large"), ("model", "small")}
    outside = replace_block(text, None).splitlines()
    return [" ".join(line.split()[:3]) for line in outside if tuple(line.split()[:2]) in kinds]


def _jl_own(file: Path, path: KeyPath, value: object, config: ConnectConfig) -> bool:
    """Return whether a pre-existing value belongs to an earlier jl connect."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return PROVIDER_ID in path or PROVIDER_ID in file.name or config.base_url in text
