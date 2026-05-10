from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, ClassVar, Iterable

from ppl_tester.models import TokenScore

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - exercised only when optional import is missing
    tqdm = None  # type: ignore[assignment]


@dataclass(frozen=True)
class GeneratedToken:
    token_id: int | None
    token: str
    logprob: float | None


class BackendError(RuntimeError):
    pass


class ScoringBackend:
    name: ClassVar[str] = "unknown"
    timeout: float = 300.0
    progress_enabled: bool = True

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("PPL_TESTER_API_KEY") or os.environ.get("TABBY_API_KEY")
        self.tokenizer: Any | None = None
        self.context_progress: Any | None = None
        self.measured_progress: Any | None = None
        self.context_after_prompt_desc: str | None = None

    def set_tokenizer(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    @classmethod
    def can_handle(cls, base_url: str, timeout: float = 3.0, api_key: str | None = None) -> bool:
        raise NotImplementedError

    def score_target_text(
        self,
        prompt_prefix: str,
        target_text: str,
    ) -> tuple[float | None, float | None, list[TokenScore], str]:
        raise NotImplementedError

    def count_text_tokens(self, text: str) -> int:
        if self.tokenizer is None:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def set_progress_bars(
        self,
        context_progress: Any | None,
        measured_progress: Any | None,
        context_after_prompt_desc: str | None = None,
    ) -> None:
        self.context_progress = context_progress
        self.measured_progress = measured_progress
        self.context_after_prompt_desc = context_after_prompt_desc

    def set_context_position(self, value: int) -> None:
        progress = self.context_progress
        if progress is None:
            return
        if value > 0 and self.context_after_prompt_desc is not None:
            progress.set_description_str(self.context_after_prompt_desc, refresh=False)
            self.context_after_prompt_desc = None
        current = getattr(progress, "n", 0)
        delta = value - current
        if delta > 0:
            progress.update(delta)
            progress.refresh()

    def set_measured_prompt_processing(self) -> None:
        progress = self.measured_progress
        if progress is None:
            return
        progress.set_description_str("Measured", refresh=False)
        progress.set_postfix({"phase": "prompt processing"}, refresh=False)
        progress.refresh()

    def set_measured_position(
        self,
        value: int,
        trace: list[TokenScore],
        logprob_sum: float,
    ) -> None:
        progress = self.measured_progress
        if progress is None:
            return
        current = getattr(progress, "n", 0)
        delta = value - current
        if delta > 0:
            progress.update(delta)
        progress.set_description_str("Measured", refresh=False)
        self.update_token_progress(progress, trace, logprob_sum)
        progress.refresh()

    def progress(
        self,
        iterable: Iterable[Any],
        *,
        total: int | None = None,
        desc: str = "",
        position: int = 0,
        unit: str = "it",
        leave: bool = False,
    ) -> Iterable[Any]:
        if not self.progress_enabled or tqdm is None:
            return iterable
        return tqdm(
            iterable,
            total=total,
            desc=desc,
            position=position,
            unit=unit,
            leave=leave,
            dynamic_ncols=True,
        )

    def update_token_progress(self, progress: Iterable[Any], trace: list[TokenScore], logprob_sum: float) -> None:
        set_postfix = getattr(progress, "set_postfix", None)
        if set_postfix is None:
            return
        scored_count = sum(1 for item in trace if item.logprob is not None)
        missing_count = sum(1 for item in trace if item.missing)
        if scored_count:
            avg_nll = -logprob_sum / scored_count
            ppl = math.exp(avg_nll) if avg_nll < 700 else math.inf
            ppl_text = f"{ppl:.4g}" if math.isfinite(ppl) else "inf"
        else:
            ppl_text = "-"
        set_postfix({"ppl": ppl_text, "missing": missing_count}, refresh=False)

    def get_json(self, path: str, timeout: float | None = None) -> dict[str, Any]:
        request = urllib.request.Request(self._url(path), method="GET")
        self._add_auth_headers(request)
        return self._request_json(request, timeout or self.timeout)

    def post_json(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            self._url(path),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self._add_auth_headers(request)
        return self._request_json(request, timeout or self.timeout)

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path if path.startswith('/') else '/' + path}"

    def _add_auth_headers(self, request: urllib.request.Request) -> None:
        if self.api_key:
            request.add_header("x-api-key", self.api_key)
            request.add_header("Authorization", f"Bearer {self.api_key}")

    def _request_json(self, request: urllib.request.Request, timeout: float) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise BackendError(f"HTTP {exc.code} from {request.full_url}: {body}") from exc
        except urllib.error.URLError as exc:
            raise BackendError(f"Request failed for {request.full_url}: {exc}") from exc
        except TimeoutError as exc:
            raise BackendError(f"Request timed out for {request.full_url}") from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise BackendError(f"Invalid JSON response from {request.full_url}: {exc}") from exc
        if not isinstance(data, dict):
            raise BackendError(f"Unexpected JSON response from {request.full_url}: {data!r}")
        return data


def finish_scores(trace: list[TokenScore], logprob_sum: float) -> tuple[float | None, float | None, str]:
    if not trace:
        return None, None, "empty_target"
    scored_count = sum(1 for item in trace if item.logprob is not None)
    if scored_count == 0:
        return None, None, "no_scored_tokens"
    avg_nll = -logprob_sum / scored_count
    ppl = math.exp(avg_nll) if avg_nll < 700 else math.inf
    status = "ok" if scored_count == len(trace) else "ok_with_missing_skipped"
    return ppl, avg_nll, status
