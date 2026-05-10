from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ppl_tester.models import Message


@dataclass(frozen=True)
class InputLoadResult:
    messages: list[Message]
    format_name: str
    source: str
    stats: dict[str, Any] = field(default_factory=dict)


class InputSource:
    name: ClassVar[str] = "unknown"

    @classmethod
    def can_handle(cls, source: str) -> bool:
        raise NotImplementedError

    @classmethod
    def load(cls, source: str) -> InputLoadResult:
        raise NotImplementedError

    @classmethod
    def parse_payload(cls, payload: Any, source: str = "<payload>") -> InputLoadResult:
        raise NotImplementedError


def source_path(source: str) -> Path:
    return Path(source).expanduser()
