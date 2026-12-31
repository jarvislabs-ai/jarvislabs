from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from jarvislabs.cli import render

if TYPE_CHECKING:
    from pathlib import Path

USAGE = {
    "plan": {"id": 2, "name": "Pro"},
    "period": {"start": "2026-10-20T09:00:00Z", "renews_at": "2026-11-20T09:00:00Z", "cancel_at_period_end": False},
    "use_balance": False,
    "renewal_pending": False,
    "windows": {
        "five_hour": {"percent_used": 0.0, "resets_at": "2026-11-05T16:05:00Z"},
        "weekly": {"percent_used": 0.0, "resets_at": "2026-11-09T00:00:00Z"},
        "monthly": {"percent_used": 0.0, "resets_at": "2026-11-20T09:00:00Z"},
    },
    "slots": {"in_use": 0, "limit": 4},
}

DEEPSEEK = {
    "id": "deepseek-v4.1-flash-1017",
    "name": "DeepSeek V4.1 Flash",
    "context_length": 1048576,
    "max_output_tokens": 65536,
    "input_modalities": ["text", "image", "video"],
    "output_modalities": ["text"],
    "capabilities": {"tool_calling": True, "structured_output": None},
}
GLM = {
    "id": "glm-5.3",
    "name": "GLM-5.3",
    "context_length": 230000,
    "input_modalities": ["text"],
    "output_modalities": ["text"],
    "capabilities": {"tool_calling": True, "structured_output": None},
}
GEMMA = {
    "id": "gemma-3-1b-it",
    "name": "Gemma 3 1B IT",
    "context_length": 32768,
    "max_output_tokens": None,
    "input_modalities": ["text"],
    "output_modalities": ["text"],
    "capabilities": {"tool_calling": None, "structured_output": None},
}

CREATED_KEY = {
    "id": "key_1",
    "name": "jl-devbox-f7a7",
    "kind": "subscription",
    "token": "jlsk-new-secret",
    "created_at": "2026-11-05T10:00:00Z",
}
WALLET_KEY = {**CREATED_KEY, "kind": "payg", "token": "jlsk-wallet-secret"}

PRICED_CATALOG = {
    "object": "list",
    "data": [
        {
            **DEEPSEEK,
            "pricing": {
                "currency": "USD",
                "input_per_million_tokens": 0.14,
                "cached_input_per_million_tokens": 0.014,
                "output_per_million_tokens": 0.28,
            },
        },
        {
            **GLM,
            "pricing": {
                "currency": "USD",
                "input_per_million_tokens": 0.55,
                "cached_input_per_million_tokens": None,
                "output_per_million_tokens": 2.2,
            },
        },
        GEMMA,
    ],
}

REPLY = {"choices": [{"message": {"role": "assistant", "content": "OK"}}]}


class InTurn(list):
    """Responses a fake route gives to successive requests, one each."""


class Routes(dict):
    """Fake server routes where an InTurn value pops its next response per request."""

    def __getitem__(self, route):
        response = super().__getitem__(route)
        return response.pop(0) if isinstance(response, InTurn) else response


def read_json(path: Path):
    return json.loads(path.read_text())


def said(result) -> str:
    return " ".join(result.output.split())


def goose_dir(tmp_path: Path) -> Path:
    return tmp_path / "Block" / "goose" / "config" if os.name == "nt" else tmp_path / "goose"


def ctrl_c_at(monkeypatch, question: str) -> None:
    real_input = render.console.input

    def console_input(prompt, **kwargs):
        if question in str(prompt):
            raise KeyboardInterrupt
        return real_input(prompt, **kwargs)

    monkeypatch.setattr(render.console, "input", console_input)


def key_changes(server) -> list[tuple[str, str, object]]:
    return [call for call in server.calls if call[1].startswith("users/api_keys") and call[0] != "GET"]


def api_key(key_id: str, name: str, kind: str = "payg", created_at: str = "2026-10-01T10:00:00Z") -> dict[str, str]:
    return {"id": key_id, "name": name, "kind": kind, "created_at": created_at}
