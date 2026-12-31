"""Per-tool config writers for `jl connect`."""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

from jarvislabs.config_edit import KeyPath, read_block, read_config_value
from jarvislabs.constants import MODELS_DEFAULT_MAX_TOKENS
from jarvislabs.models import ModelInfo
from jarvislabs.tools.types import CLINE_SLOT, PROVIDER_ID, ConfigEdit, ConnectConfig


def usd_rates(model: ModelInfo) -> tuple[float, float | None, float] | None:
    """Return a model's (input, cached_input, output) USD rates per 1M, or None."""
    pricing = model.pricing
    if pricing is None:
        return None
    if pricing.currency.upper() != "USD":
        pricing = pricing.usd
        if pricing is None:
            return None
    return (
        pricing.input_per_million_tokens,
        pricing.cached_input_per_million_tokens,
        pricing.output_per_million_tokens,
    )


def _xdg_config_home() -> Path:
    """Return XDG_CONFIG_HOME when set, else ~/.config."""
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def _limits(model: ModelInfo) -> tuple[int, int]:
    """Return a model's (context_window, output_cap) in tokens.

    Caps output at 10% of context because compacting tools send conversation + max_tokens
    together, and the Models API rejects requests exceeding context_length (and defaults
    to 1024 output tokens when no output limit is sent).
    """
    # The catalog always has a context length; the fallback only keeps such a model usable.
    context = model.context_length or MODELS_DEFAULT_MAX_TOKENS
    # Compaction keeps a 15% buffer, so 10% always fits (0.85 + 0.10 < 1) even on smaller windows.
    return context, min(model.max_output_tokens or MODELS_DEFAULT_MAX_TOKENS, context // 10)


def _default_effort(model: ModelInfo) -> str | None:
    """Return the fixed reasoning effort to pin when a tool lacks an effort picker."""
    efforts = model.thinking.supported_efforts
    if model.thinking.default_effort in efforts:
        return model.thinking.default_effort
    return efforts[0] if len(efforts) == 1 else None


def _cline_data_dir() -> Path:
    """Return Cline's data directory from CLINE_DATA_DIR, CLINE_DIR, or ~/.cline."""
    if data_dir := os.environ.get("CLINE_DATA_DIR", "").strip():
        return Path(data_dir).expanduser()
    cline_dir = os.environ.get("CLINE_DIR", "").strip()
    return (Path(cline_dir) if cline_dir else Path.home() / ".cline").expanduser() / "data"


def _others(path: Path, key: KeyPath, field: str, ours: str) -> list[object]:
    """Return entries of a JSON list at key whose field does not equal ours."""
    current = read_config_value(path, key)
    if not isinstance(current, list):
        return []
    return [entry for entry in current if not (isinstance(entry, dict) and entry.get(field) == ours)]


def _model(config: ConnectConfig, model_id: str) -> ModelInfo:
    """Return the catalog ModelInfo for model_id, or a bare fallback if absent."""
    return next((model for model in config.models if model.id == model_id), ModelInfo(id=model_id))


def _input_modalities(model: ModelInfo, *, video: bool = False) -> list[str]:
    """Return the subset of model input modalities accepted by a tool."""
    kinds = ("text", "image", "video") if video else ("text", "image")
    return [kind for kind in kinds if kind in model.input_modalities]


def write_opencode(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the config edit for OpenCode (opencode.jsonc or opencode.json)."""
    # OpenCode reads opencode.jsonc after opencode.json, so a .jsonc file wins when both exist.
    folder = _xdg_config_home() / "opencode"
    path = folder / "opencode.jsonc" if (folder / "opencode.jsonc").exists() else folder / "opencode.json"
    return (ConfigEdit(path, "jsonc", _opencode_values(config)),)


def write_kilo(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the config edit for Kilo CLI and Kilo's VS Code extension (kilo.jsonc)."""
    # Kilo reads kilo.jsonc after config.json and kilo.json, and keeps a .jsonc file's comments when it
    # rewrites it. Without per-model limits Kilo sets the context to 0 and turns compaction off.
    return (ConfigEdit(_xdg_config_home() / "kilo" / "kilo.jsonc", "jsonc", _kilo_values(config)),)


def write_pi(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the config edits for pi (~/.pi/agent/models.json and settings.json)."""
    folder = Path.home() / ".pi" / "agent"
    provider = {
        "name": "Jarvislabs",
        "baseUrl": config.base_url,
        "api": "openai-completions",
        "apiKey": config.api_key,
        # pi treats unknown base URLs as OpenAI and sends store, developer role, and max_completion_tokens;
        # the Models API expects max_tokens.
        "compat": {"supportsStore": False, "supportsDeveloperRole": False, "maxTokensField": "max_tokens"},
        "models": [_pi_model(model, config.include_pricing) for model in config.models],
    }
    edits = [ConfigEdit(folder / "models.json", "jsonc", {("providers", PROVIDER_ID): provider})]
    if config.default_model:
        # pi starts each model at its global medium level; modelThinkingLevels pins the model's default effort.
        default: dict[KeyPath, object] = {("defaultProvider",): PROVIDER_ID, ("defaultModel",): config.default_model}
        for model in config.models:
            if level := _pi_starting_level(model):
                default[("modelThinkingLevels", f"{PROVIDER_ID}/{model.id}")] = level
        edits.append(ConfigEdit(folder / "settings.json", "jsonc", default))
    return tuple(edits)


def _pi_model(model: ModelInfo, include_pricing: bool = False) -> dict[str, object]:
    """Build one model entry for pi's models.json."""
    entry: dict[str, object] = {
        "id": model.id,
        "name": model.name or model.id,
        "reasoning": model.thinking.supported,
        "input": _input_modalities(model),
        "contextWindow": _limits(model)[0],
        "maxTokens": _limits(model)[1],
    }
    # pi refuses the whole file unless all four cost rates are present. cacheWrite is free on the
    # Models API; omit cost entirely if cached-input pricing is missing so cached reads aren't shown as free.
    if include_pricing and (rates := usd_rates(model)) and rates[1] is not None:
        entry["cost"] = {"input": rates[0], "output": rates[2], "cacheRead": rates[1], "cacheWrite": 0}
    efforts = model.thinking.supported_efforts
    if model.thinking.supported and efforts:
        # null removes unsupported levels from pi's picker; xhigh and max must be named to be offered.
        levels = ("minimal", "low", "medium", "high", "xhigh", "max")
        entry["thinkingLevelMap"] = {level: level if level in efforts else None for level in levels}
    return entry


def _pi_starting_level(model: ModelInfo) -> str | None:
    """Return pi's thinking level corresponding to model's default effort, or None."""
    effort = _default_effort(model)
    levels = _pi_model(model).get("thinkingLevelMap")
    if effort is None or not isinstance(levels, dict):
        return None
    return next((level for level, value in levels.items() if value == effort), None)


def write_kimi(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the TOML config edit for Kimi Code, deleting dropped catalog aliases."""
    folder = Path(os.environ.get("KIMI_CODE_HOME") or Path.home() / ".kimi-code").expanduser()
    path = folder / "config.toml"
    aliases = {f"{PROVIDER_ID}/{model.id}" for model in config.models}
    # Each model is its own table, so dropped catalog models must be deleted explicitly.
    stale = tuple(("models", alias) for alias in _kimi_aliases(path) if alias not in aliases)
    values: dict[KeyPath, object] = {
        ("providers", PROVIDER_ID): {
            "type": "openai",
            "base_url": config.base_url,
            "api_key": config.api_key,
        }
    }
    for model in config.models:
        alias = f"{PROVIDER_ID}/{model.id}"
        entry: dict[str, object] = {
            "provider": PROVIDER_ID,
            "model": model.id,
            # Required by Kimi Code; a model without one fails at startup.
            "max_context_size": _limits(model)[0],
            "max_output_size": _limits(model)[1],
        }
        if model.name:
            entry["display_name"] = model.name
        capabilities = _kimi_capabilities(model)
        if capabilities:
            entry["capabilities"] = capabilities
        if efforts := model.thinking.supported_efforts:
            # default_effort is ignored without support_efforts beside it.
            entry["support_efforts"] = efforts
            if effort := _default_effort(model):
                entry["default_effort"] = effort
            if model.thinking.supports_toggle:
                # Required by Kimi's thinking picker to turn thinking off without raising off-needs-offeffort.
                entry["off_effort"] = "none"
        values[("models", alias)] = entry
    if config.default_model:
        values[("default_model",)] = f"{PROVIDER_ID}/{config.default_model}"
    return (ConfigEdit(path, "toml", values, delete=stale),)


def _kimi_aliases(path: Path) -> list[str]:
    """Return model alias names under [models.*] pointing to jarvislabs in path."""
    models = read_config_value(path, ("models",), "toml")
    if not isinstance(models, dict):
        return []
    return [
        alias for alias, entry in models.items() if isinstance(entry, dict) and entry.get("provider") == PROVIDER_ID
    ]


def _kimi_capabilities(model: ModelInfo) -> list[str]:
    """Return Kimi Code capability tags for model in deterministic order."""
    tags = []
    if model.capabilities.tool_calling:
        tags.append("tool_use")
    if model.thinking.supported:
        tags.append("thinking" if model.thinking.supports_toggle else "always_thinking")
    for tag, modality in (("image_in", "image"), ("video_in", "video"), ("audio_in", "audio")):
        if modality in model.input_modalities:
            tags.append(tag)
    return tags


def write_cline(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the config edit for Cline CLI (providers.json).

    When ``default_model`` is None (a refresh), updates only ``apiKey`` if the slot still
    points to ``config.base_url``; otherwise returns an empty tuple.
    """
    path = _cline_data_dir() / "settings" / "providers.json"
    settings = (*CLINE_SLOT, "settings")
    if not config.default_model:
        if read_config_value(path, (*settings, "baseUrl")) != config.base_url:
            return ()
        return (ConfigEdit(path, "jsonc", {(*settings, "apiKey"): config.api_key}),)
    model = _model(config, config.default_model)
    context, output = _limits(model)
    capabilities = ["streaming"]
    if model.capabilities.tool_calling:
        capabilities.append("tools")
    if model.thinking.supported:
        capabilities.append("reasoning")
    if "image" in model.input_modalities:
        capabilities.append("vision")
    entry = {
        "settings": {
            "provider": CLINE_SLOT[1],
            "apiKey": config.api_key,
            "baseUrl": config.base_url,
            "model": model.id,
            "contextWindow": context,
            "maxTokens": output,
            "capabilities": capabilities,
        },
        # Cline's schema wants an ISO time with milliseconds and a "Z".
        "updatedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "tokenSource": "manual",
    }
    values: dict[KeyPath, object] = {CLINE_SLOT: entry, ("lastUsedProvider",): CLINE_SLOT[1]}
    if read_config_value(path, ("version",)) is None:
        # Cline treats a file without its schema version as empty and drops every provider on save.
        values["version",] = 1
    return (ConfigEdit(path, "jsonc", values, keep=(("version",),)),)


def write_cline_extension(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build config edits for Cline's VS Code extension.

    When ``default_model`` is None (a refresh), updates ``secrets.json`` only while
    ``globalState.json`` still points to ``config.base_url``.
    """
    edits = write_cline(config)
    data = _cline_data_dir()
    state, secrets = data / "globalState.json", data / "secrets.json"
    key: dict[KeyPath, object] = {("openAiApiKey",): config.api_key}
    if not config.default_model:
        if read_config_value(state, ("openAiBaseUrl",)) != config.base_url:
            return edits
        return (*edits, ConfigEdit(secrets, "jsonc", key))
    model = _model(config, config.default_model)
    context, output = _limits(model)
    # Without this the extension falls back to a 128k window for OpenAI-compatible models.
    info = {
        "contextWindow": context,
        "maxTokens": output,
        "supportsImages": "image" in model.input_modalities,
        "supportsPromptCache": False,
    }
    return (
        *edits,
        ConfigEdit(
            state,
            "jsonc",
            {
                # Cline shows its sign-in screen until this is set.
                ("welcomeViewCompleted",): True,
                # Legacy provider ID Cline's state transform folds "openai-compatible" back to.
                ("planModeApiProvider",): "openai",
                ("actModeApiProvider",): "openai",
                ("openAiBaseUrl",): config.base_url,
                ("planModeOpenAiModelId",): config.default_model,
                ("actModeOpenAiModelId",): config.default_model,
                ("planModeOpenAiModelInfo",): info,
                ("actModeOpenAiModelInfo",): info,
            },
        ),
        ConfigEdit(secrets, "jsonc", key),
    )


def write_qwen(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the config edit for Qwen Code (~/.qwen/settings.json)."""
    path = Path.home() / ".qwen" / "settings.json"
    key_env = "JARVISLABS_API_KEY"
    ours = []
    for model in config.models:
        entry: dict[str, object] = {
            "id": model.id,
            "name": model.name or model.id,
            # Qwen Code reads API keys only from the env var named here.
            "envKey": key_env,
            "baseUrl": config.base_url,
            "generationConfig": {
                "contextWindowSize": _limits(model)[0],
                "samplingParams": {"max_tokens": _limits(model)[1]},
                "modalities": {
                    "image": "image" in model.input_modalities,
                    "video": "video" in model.input_modalities,
                },
            },
        }
        if efforts := model.thinking.supported_efforts:
            # An empty ladder makes Qwen Code discard the capabilities declaration.
            reasoning: dict[str, object] = {"profile": "openai-effort", "efforts": efforts}
            if effort := _default_effort(model):
                reasoning["defaultEffort"] = effort
            entry["capabilities"] = {"reasoning": reasoning}
        ours.append(entry)
    # A custom provider loads only once providerProtocol names its protocol; ours speaks OpenAI.
    # security.auth.selectedType must stay "openai": a custom ID there crashes Qwen Code.
    values: dict[KeyPath, object] = {
        ("env", key_env): config.api_key,
        ("providerProtocol", PROVIDER_ID): "openai",
        ("modelProviders", PROVIDER_ID): _others(path, ("modelProviders", PROVIDER_ID), "baseUrl", config.base_url)
        + ours,
    }
    if config.default_model:
        values["security", "auth", "selectedType"] = "openai"
        values["model", "name"] = config.default_model
    return (ConfigEdit(path, "jsonc", values, items={("modelProviders", PROVIDER_ID): ours}),)


def write_copilot(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build config edits for Copilot CLI (providers.json and settings.json)."""
    folder = Path.home() / ".copilot"
    path = folder / "providers.json"
    # Copilot CLI treats "$VAR" literally in this file, so the raw key is written.
    provider = {
        "name": PROVIDER_ID,
        "type": "openai",
        "wireApi": "completions",
        "baseUrl": config.base_url,
        "apiKey": config.api_key,
    }
    models = []
    for model in config.models:
        entry: dict[str, object] = {
            "id": model.id,
            "provider": PROVIDER_ID,
            "name": model.name or model.id,
            "maxPromptTokens": _limits(model)[0],
            "maxOutputTokens": _limits(model)[1],
        }
        supports: dict[str, object] = {}
        if efforts := model.thinking.supported_efforts:
            supports["reasoning_effort"] = efforts
        if "image" in model.input_modalities:
            supports["vision"] = True
        if supports:
            entry["capabilities"] = {"supports": supports}
        models.append(entry)
    values: dict[KeyPath, object] = {
        ("providers",): [*_others(path, ("providers",), "name", PROVIDER_ID), provider],
        ("models",): _others(path, ("models",), "provider", PROVIDER_ID) + models,
    }
    edits = [ConfigEdit(path, "jsonc", values, items={("providers",): [provider], ("models",): models})]
    if config.default_model:
        # Without a default model here, Copilot CLI refuses a custom provider.
        edits.append(
            ConfigEdit(folder / "settings.json", "jsonc", {("model",): f"{PROVIDER_ID}/{config.default_model}"})
        )
    return tuple(edits)


def _junie_name(model_id: str) -> str:
    """Return a single-segment filename stem for a Junie model profile.

    Raises:
        ValueError: The model ID contains no valid filename characters.
    """
    safe = re.sub(r"[\\/]+", "-", model_id).replace("..", "-").strip(".")
    if not safe:
        raise ValueError(f"Invalid model ID for Junie profile: {model_id!r}")
    return safe


def write_junie(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build config edits for Junie CLI (models/*.json, settings.json, config.json)."""
    folder = Path.home() / ".junie"
    edits = [
        ConfigEdit(
            folder / "models" / f"{PROVIDER_ID}-{_junie_name(model.id)}.json",
            "jsonc",
            {
                ("id",): model.id,
                ("displayName",): model.name or model.id,
                # Junie appends no path to baseUrl.
                ("baseUrl",): config.base_url + "/chat/completions",
                ("apiType",): "OpenAICompletion",
                ("apiKey",): config.api_key,
                ("maxContextLength",): _limits(model)[0],
                ("extraBody",): {"max_tokens": _limits(model)[1]},
            },
        )
        for model in config.models
    ]
    if config.default_model:
        profile = f"custom:{PROVIDER_ID}-{_junie_name(config.default_model)}"
        # settings.json comes first so read_default_model reads it; config.json covers older Junie builds.
        edits.append(ConfigEdit(folder / "settings.json", "jsonc", {("modelForLaunch",): profile}))
        edits.append(ConfigEdit(folder / "config.json", "jsonc", {("model",): profile}))
    return tuple(edits)


def _opencode_values(config: ConnectConfig) -> dict[KeyPath, object]:
    """Build key-path values for OpenCode (both v2 providers and v1 provider entries)."""
    models = {}
    for model in config.models:
        context, output = _limits(model)
        reasoning: dict[str, object] = {"supported": model.thinking.supported}
        if efforts := model.thinking.supported_efforts:
            reasoning["effort"] = efforts
        entry: dict[str, object] = {
            "name": model.name or model.id,
            "capabilities": {
                "tools": bool(model.capabilities.tool_calling),
                "input": _input_modalities(model, video=True),
                "output": ["text"],
                "reasoning": reasoning,
            },
            "limit": {"context": context, "output": output},
        }
        if config.include_pricing and (rates := usd_rates(model)):
            cost: dict[str, object] = {"input": rates[0], "output": rates[2]}
            if rates[1] is not None:
                cost["cache"] = {"read": rates[1]}
            entry["cost"] = cost
        models[model.id] = entry
    values: dict[KeyPath, object] = {
        ("providers", PROVIDER_ID): {
            "name": "Jarvislabs",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": config.base_url, "apiKey": config.api_key},
            "models": models,
        },
        # Kept beside v2 providers for OpenCode installs predating 2.2.3.
        ("provider", PROVIDER_ID): _v1_provider(config),
    }
    if config.default_model:
        values["model",] = f"{PROVIDER_ID}/{config.default_model}"
    return values


def _kilo_values(config: ConnectConfig) -> dict[KeyPath, object]:
    """Build key-path values for Kilo using the v1 provider format with pinned effort."""
    values: dict[KeyPath, object] = {("provider", PROVIDER_ID): _v1_provider(config, fixed_effort=True)}
    if config.default_model:
        values["model",] = f"{PROVIDER_ID}/{config.default_model}"
    return values


def _v1_provider(config: ConnectConfig, *, fixed_effort: bool = False) -> dict[str, object]:
    """Build the v1 OpenCode/Kilo provider entry."""
    models = {}
    for model in config.models:
        context, output = _limits(model)
        entry: dict[str, object] = {
            "name": model.name or model.id,
            "tool_call": bool(model.capabilities.tool_calling),
            "limit": {"context": context, "output": output},
            "modalities": {
                "input": _input_modalities(model, video=True),
                "output": ["text"],
            },
        }
        if fixed_effort and (effort := _default_effort(model)):
            entry["options"] = {"reasoningEffort": effort}
        if config.include_pricing and (rates := usd_rates(model)):
            cost: dict[str, object] = {"input": rates[0], "output": rates[2]}
            if rates[1] is not None:
                cost["cache_read"] = rates[1]
            entry["cost"] = cost
        models[model.id] = entry
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Jarvislabs",
        "options": {"baseURL": config.base_url, "apiKey": config.api_key},
        "models": models,
    }


def write_zed(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the config edit for Zed settings.json (key stays in Zed's OS keychain)."""
    if sys.platform == "win32":
        folder = Path(os.environ["APPDATA"]) / "Zed"
    elif sys.platform == "darwin":
        folder = Path.home() / ".config" / "zed"
    else:
        folder = _xdg_config_home() / "zed"
    models = [
        {
            "name": model.id,
            "display_name": model.name or model.id,
            "max_tokens": _limits(model)[0],
            "max_output_tokens": _limits(model)[1],
            # Zed requires all four fields whenever capabilities is present or the whole provider fails to load.
            "capabilities": {
                "tools": bool(model.capabilities.tool_calling),
                "images": "image" in model.input_modalities,
                "parallel_tool_calls": bool(model.capabilities.tool_calling),
                "prompt_cache_key": False,
            },
        }
        for model in config.models
    ]
    values: dict[KeyPath, object] = {
        ("language_models", "openai_compatible", "Jarvislabs"): {"api_url": config.base_url, "available_models": models}
    }
    if config.default_model:
        values["agent", "default_model", "provider"] = "Jarvislabs"
        values["agent", "default_model", "model"] = config.default_model
    return (ConfigEdit(folder / "settings.json", "jsonc", values),)


def write_vscode_copilot(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build config edits for VS Code Copilot (chatLanguageModels + settings)."""
    if sys.platform == "win32":
        folder = Path(os.environ["APPDATA"]) / "Code" / "User"
    elif sys.platform == "darwin":
        folder = Path.home() / "Library" / "Application Support" / "Code" / "User"
    else:
        folder = _xdg_config_home() / "Code" / "User"
    path = folder / "chatLanguageModels.json"
    models = []
    for model in config.models:
        context, output = _limits(model)
        entry: dict[str, object] = {
            "id": model.id,
            "name": model.name or model.id,
            "url": f"{config.base_url}/chat/completions",
            "toolCalling": bool(model.capabilities.tool_calling),
            "vision": "image" in model.input_modalities,
            # VS Code bounds prompts by maxInputTokens; reserve output so prompt + output fits context_length.
            "maxInputTokens": context - output,
            "maxOutputTokens": output,
            # Without thinking=True, Custom Endpoint omits the output limit on the wire.
            "thinking": True,
            # VS Code reads group apiKey only from its own secret store, so pass the key in requestHeaders.
            "requestHeaders": {"Authorization": f"Bearer {config.api_key}"},
        }
        if model.thinking.supported_efforts:
            entry["supportsReasoningEffort"] = model.thinking.supported_efforts
        models.append(entry)
    group = {"name": "Jarvislabs", "vendor": "customendpoint", "models": models}
    edits = (ConfigEdit(path, "jsonc", {(): [*_others(path, (), "name", "Jarvislabs"), group]}, items={(): [group]}),)
    if not config.default_model:
        return edits
    default = {("chat.defaultModel",): f"customendpoint/Jarvislabs/{config.default_model}"}
    return (*edits, ConfigEdit(folder / "settings.json", "jsonc", default))


def write_goose(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build config edits for Goose (custom_providers/jarvislabs.json and config.yaml)."""
    folder = (
        Path(os.environ["APPDATA"]) / "Block" / "goose" / "config"
        if sys.platform == "win32"
        else _xdg_config_home() / "goose"
    )
    provider_models = []
    for model in config.models:
        entry: dict[str, object] = {
            "name": model.id,
            "context_limit": _limits(model)[0],
            "supports_vision": "image" in model.input_modalities,
        }
        request_params: dict[str, object] = {"max_tokens": _limits(model)[1]}
        if effort := _default_effort(model):
            request_params["reasoning_effort"] = effort
        entry["request_params"] = request_params
        if config.include_pricing and (rates := usd_rates(model)):
            entry["input_token_cost"] = rates[0] / 1_000_000
            entry["output_token_cost"] = rates[2] / 1_000_000
            entry["currency"] = "USD"
            if rates[1] is not None:
                entry["cache_read_token_cost"] = rates[1] / 1_000_000
        provider_models.append(entry)
    provider = {
        "name": PROVIDER_ID,
        "engine": "openai",
        "display_name": "Jarvislabs",
        "base_url": config.base_url + "/chat/completions",
        "models": provider_models,
        # Keep the context limits above instead of fetching /models.
        "dynamic_models": False,
        "supports_streaming": True,
        # Avoid Goose's keyring/secrets.yaml split by sending Authorization in our provider file.
        "requires_auth": False,
        "headers": {"Authorization": f"Bearer {config.api_key}"},
    }
    edits = (
        ConfigEdit(
            folder / "custom_providers" / f"{PROVIDER_ID}.json", "jsonc", {(k,): v for k, v in provider.items()}
        ),
    )
    if not config.default_model:
        return edits
    default: dict[KeyPath, object] = {
        ("active_provider",): PROVIDER_ID,
        ("providers", PROVIDER_ID, "enabled"): True,
        ("providers", PROVIDER_ID, "model"): config.default_model,
        ("providers", PROVIDER_ID, "configured"): True,
    }
    return (*edits, ConfigEdit(folder / "config.yaml", "yaml", default))


def write_aider(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build config edits for Aider (.aider.conf.yml, metadata, and settings).

    When ``default_model`` is None (a refresh), edits ``.aider.conf.yml`` only while its
    ``openai-api-base`` still points to ``config.base_url``.
    """
    metadata: dict[KeyPath, object] = {}
    for model in config.models:
        context, output = _limits(model)
        entry: dict[str, object] = {
            "max_input_tokens": context,
            "max_output_tokens": output,
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_vision": "image" in model.input_modalities,
        }
        if config.include_pricing and (rates := usd_rates(model)):
            entry["input_cost_per_token"] = rates[0] / 1_000_000
            entry["output_cost_per_token"] = rates[2] / 1_000_000
            if rates[1] is not None:
                entry["input_cost_per_token_cache_hit"] = rates[1] / 1_000_000
        metadata[(f"openai/{model.id}",)] = entry
    limits = ConfigEdit(Path.home() / ".aider.model.metadata.json", "jsonc", metadata)
    # .aider.model.settings.yml may hold user entries too, so jl's sit in a marked block.
    entries = "\n".join(
        f"- name: openai/{model.id}\n  extra_params:\n    max_tokens: {_limits(model)[1]}"
        + (f"\n    extra_body:\n      reasoning_effort: {effort}" if (effort := _default_effort(model)) else "")
        for model in config.models
    )
    model_settings = ConfigEdit(Path.home() / ".aider.model.settings.yml", "block", {(): entries}) if entries else None
    conf = Path.home() / ".aider.conf.yml"
    settings: dict[KeyPath, object] = {("openai-api-base",): config.base_url, ("openai-api-key",): config.api_key}
    if config.default_model:
        settings["model",] = f"openai/{config.default_model}"
        write_conf = True
    else:
        write_conf = read_config_value(conf, ("openai-api-base",), "yaml") == config.base_url
    edits = [ConfigEdit(conf, "yaml", settings)] if write_conf else []
    edits.append(limits)
    if model_settings:
        edits.append(model_settings)
    return tuple(edits)


def write_crush(config: ConnectConfig) -> tuple[ConfigEdit, ...]:
    """Build the marked-block config edit for Crush (crushrc).

    When ``default_model`` is None (a refresh), preserves existing ``model large`` and
    ``model small`` lines from jl's block.
    """
    lines = [
        f"provider add {PROVIDER_ID} --type completions --name Jarvislabs"
        f" --base-url {shlex.quote(config.base_url)} --api-key {shlex.quote(config.api_key)}"
    ]
    for model in config.models:
        context, output = _limits(model)
        images = "true" if "image" in model.input_modalities else "false"
        lines.append(
            f"model add {PROVIDER_ID}/{shlex.quote(model.id)} --name {shlex.quote(model.name or model.id)}"
            f" --context-window {context} --default-max-tokens {output} --supports-images {images}"
        )
    path = _xdg_config_home() / "crush" / "crushrc"
    if config.default_model:
        default = shlex.quote(config.default_model)
        # Slot lines carry the default model's effort because provider-level options apply to all models.
        options = ""
        model = next((m for m in config.models if m.id == config.default_model), None)
        if model and (effort := _default_effort(model)):
            options = f" --provider-options {shlex.quote(json.dumps({'reasoning_effort': effort}))}"
        lines += [f"model large {PROVIDER_ID}/{default}{options}", f"model small {PROVIDER_ID}/{default}{options}"]
    else:
        try:
            block = read_block(path.read_text(encoding="utf-8")) if path.exists() else None
        except (OSError, UnicodeDecodeError):
            block = None
        lines += [line for line in (block or "").splitlines() if line.startswith(("model large ", "model small "))]
    return (ConfigEdit(path, "block", {(): "\n".join(lines)}),)
