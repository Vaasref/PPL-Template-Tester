from __future__ import annotations

import importlib
import pkgutil
from typing import Type
from urllib.parse import urlparse

from .base import InputLoadResult, InputSource
from .openai_chat import OpenAIChatCompletionsInput
from .sillytavern import SillyTavernJsonlInput


def is_http_input(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def load_input(source: str, input_format: str | None = None) -> InputLoadResult:
    if is_http_input(source):
        raise ValueError("HTTP input URLs are not file inputs. Use --input-port to start receiver mode.")

    classes = _input_classes()
    if input_format:
        for input_cls in classes:
            if input_cls.name == input_format:
                return input_cls.load(source)
        known = ", ".join(input_cls.name for input_cls in classes)
        raise ValueError(f"Unknown input format {input_format!r}. Known formats: {known}")

    errors: list[str] = []
    for input_cls in classes:
        try:
            if input_cls.can_handle(source):
                return input_cls.load(source)
        except Exception as exc:
            errors.append(f"{input_cls.name}: {exc}")
    detail = "; ".join(errors) if errors else "no compatible input parser found"
    raise ValueError(f"Could not auto-detect input format for {source!r}: {detail}")


def parse_openai_chat_payload(payload: object, source: str = "<http>") -> InputLoadResult:
    return OpenAIChatCompletionsInput.parse_payload(payload, source=source)


def known_input_formats() -> list[str]:
    return [input_cls.name for input_cls in _input_classes()]


def _input_classes() -> list[Type[InputSource]]:
    classes: list[Type[InputSource]] = [SillyTavernJsonlInput, OpenAIChatCompletionsInput]
    package_name = __name__
    for module_info in pkgutil.iter_modules(__path__):
        if module_info.name in {"base", "sillytavern", "openai_chat"}:
            continue
        module = importlib.import_module(f"{package_name}.{module_info.name}")
        input_cls = getattr(module, "INPUT_CLASS", None)
        if isinstance(input_cls, type) and issubclass(input_cls, InputSource):
            classes.append(input_cls)
    return classes
