from __future__ import annotations

import importlib
import pkgutil
from typing import Type

from .base import ScoringBackend
from .llama_cpp import LlamaCppBackend
from .openai_compat import OpenAICompatBackend


def discover_backend(base_url: str, api_key: str | None = None) -> ScoringBackend:
    normalized = base_url.rstrip("/")
    errors: list[str] = []
    for backend_cls in _backend_classes():
        try:
            if backend_cls.can_handle(normalized, api_key=api_key):
                return backend_cls(normalized, api_key=api_key)
        except Exception as exc:
            errors.append(f"{backend_cls.name}: {exc}")
    detail = "; ".join(errors) if errors else "no compatible API endpoints found"
    raise RuntimeError(f"Could not auto-detect backend at {normalized}: {detail}")


def _backend_classes() -> list[Type[ScoringBackend]]:
    classes: list[Type[ScoringBackend]] = [LlamaCppBackend]
    package_name = __name__
    for module_info in pkgutil.iter_modules(__path__):
        if module_info.name in {"base", "llama_cpp", "openai_compat"}:
            continue
        module = importlib.import_module(f"{package_name}.{module_info.name}")
        backend_cls = getattr(module, "BACKEND_CLASS", None)
        if isinstance(backend_cls, type) and issubclass(backend_cls, ScoringBackend):
            classes.append(backend_cls)
    classes.append(OpenAICompatBackend)
    return classes
