from __future__ import annotations

import json
from typing import Any

from ppl_tester.models import Message

from .base import InputLoadResult, InputSource, source_path


class OpenAIChatCompletionsInput(InputSource):
    name = "openai-chat-completions"

    @classmethod
    def can_handle(cls, source: str) -> bool:
        path = source_path(source)
        if path.suffix.lower() not in {".json", ".jsonc"} and not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return _message_items(data) is not None

    @classmethod
    def load(cls, source: str) -> InputLoadResult:
        path = source_path(source)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.parse_payload(data, source=str(path))

    @classmethod
    def parse_payload(cls, payload: Any, source: str = "<payload>") -> InputLoadResult:
        raw_messages = _message_items(payload)
        if raw_messages is None:
            raise ValueError("Expected OpenAI chat-completions JSON with a messages array.")

        messages: list[Message] = []
        skipped = 0
        for raw in raw_messages:
            if not isinstance(raw, dict):
                skipped += 1
                continue
            role = raw.get("role")
            if role not in {"system", "user", "assistant"}:
                skipped += 1
                continue
            text = _content_to_text(raw.get("content"))
            if not text.strip():
                skipped += 1
                continue
            name = raw.get("name")
            if not isinstance(name, str) or not name.strip():
                name = None
            messages.append(Message(source_index=len(messages), role=role, name=name, text=text))

        return InputLoadResult(
            messages=messages,
            format_name=cls.name,
            source=source,
            stats={"raw_messages": len(raw_messages), "skipped_messages": skipped},
        )


def _message_items(payload: Any) -> list[Any] | None:
    if isinstance(payload, dict):
        messages = payload.get("messages")
        if isinstance(messages, list):
            return messages
        request = payload.get("request")
        if isinstance(request, dict) and isinstance(request.get("messages"), list):
            return request["messages"]
    if isinstance(payload, list):
        return payload
    return None


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(part for part in parts if part)
    return str(content)


INPUT_CLASS = OpenAIChatCompletionsInput
