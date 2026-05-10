from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ppl_tester.models import Message

from .base import InputLoadResult, InputSource, source_path


class SillyTavernJsonlInput(InputSource):
    name = "sillytavern-jsonl"

    @classmethod
    def can_handle(cls, source: str) -> bool:
        path = source_path(source)
        if path.suffix.lower() == ".jsonl":
            return True
        if not path.is_file():
            return False
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    return isinstance(row, dict) and "mes" in row
        except (OSError, json.JSONDecodeError):
            return False
        return False

    @classmethod
    def load(cls, source: str) -> InputLoadResult:
        path = source_path(source)
        rows = _load_jsonl(path)
        messages, hidden_count = _extract_messages(rows)
        return InputLoadResult(
            messages=messages,
            format_name=cls.name,
            source=str(path),
            stats={"rows": len(rows), "hidden_system_rows": hidden_count},
        )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"Invalid SillyTavern JSONL at line {line_no}: expected an object.")
            rows.append(data)
    return rows


def _extract_messages(rows: list[dict[str, Any]]) -> tuple[list[Message], int]:
    messages: list[Message] = []
    hidden_count = 0
    for row in rows:
        if bool(row.get("is_system", False)):
            hidden_count += 1
            continue
        if "mes" not in row:
            continue
        text = row.get("mes")
        if not isinstance(text, str) or not text.strip():
            continue
        role = "user" if bool(row.get("is_user", False)) else "assistant"
        name = row.get("name")
        if not isinstance(name, str) or not name.strip():
            name = None
        messages.append(Message(source_index=len(messages), role=role, name=name, text=text))
    return messages, hidden_count


INPUT_CLASS = SillyTavernJsonlInput
