from __future__ import annotations

from typing import Any

from ppl_tester.models import TokenScore

from .base import GeneratedToken, ScoringBackend, finish_scores


class OpenAICompatBackend(ScoringBackend):
    name = "OpenAI-compatible"
    model: str | None = None

    @classmethod
    def can_handle(cls, base_url: str, timeout: float = 3.0, api_key: str | None = None) -> bool:
        backend = cls.__new__(cls)
        ScoringBackend.__init__(backend, base_url, api_key=api_key)
        backend.model = None
        try:
            response = backend.get_json("/v1/models", timeout=timeout)
        except Exception:
            return False
        return isinstance(response.get("data"), list)

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        super().__init__(base_url, api_key=api_key)
        self.model = self.detect_model()

    def detect_model(self) -> str:
        response = self.get_json("/v1/models", timeout=5.0)
        models = response.get("data")
        if not isinstance(models, list) or not models:
            raise RuntimeError(f"{self.name}: /v1/models did not return any models.")
        first = models[0]
        if isinstance(first, dict) and isinstance(first.get("id"), str):
            return first["id"]
        raise RuntimeError(f"{self.name}: could not read model id from /v1/models.")

    def completion_payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 0,
            "temperature": 0,
            "echo": True,
            "logprobs": 1,
            "stream": False,
        }

    def completion(self, prompt: str) -> dict[str, Any]:
        payload = self.completion_payload(prompt)
        try:
            return self.post_json("/v1/completions", payload)
        except Exception:
            payload["max_tokens"] = 1
            return self.post_json("/v1/completions", payload)

    def score_target_text(
        self,
        prompt_prefix: str,
        target_text: str,
    ) -> tuple[float | None, float | None, list[TokenScore], str]:
        if not target_text:
            return None, None, [], "empty_target"

        self.set_measured_prompt_processing()
        prompt_token_count = self.count_text_tokens(prompt_prefix)
        response = self.completion(prompt_prefix + target_text)
        self.set_context_position(prompt_token_count)
        tokens = _extract_completion_tokens(response)
        trace = _target_trace_from_echo(tokens, prompt_prefix, target_text)
        logprob_sum = 0.0
        for item in trace:
            if item.logprob is not None:
                logprob_sum += item.logprob
            self.set_context_position(prompt_token_count + item.index + 1)
            self.set_measured_position(item.index + 1, trace[: item.index + 1], logprob_sum)
        ppl, avg_nll, status = finish_scores(trace, logprob_sum)
        return ppl, avg_nll, trace, status


def _extract_completion_tokens(response: dict[str, Any]) -> list[GeneratedToken]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"Unexpected /v1/completions response: {response}")
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, dict):
        raise RuntimeError(f"/v1/completions did not return logprobs: {response}")

    raw_tokens = logprobs.get("tokens")
    raw_logprobs = logprobs.get("token_logprobs")
    if not isinstance(raw_tokens, list) or not isinstance(raw_logprobs, list):
        raise RuntimeError(f"Unexpected completion logprobs shape: {logprobs}")

    tokens: list[GeneratedToken] = []
    for index, raw_token in enumerate(raw_tokens):
        token = raw_token if isinstance(raw_token, str) else str(raw_token)
        raw_logprob = raw_logprobs[index] if index < len(raw_logprobs) else None
        logprob = float(raw_logprob) if isinstance(raw_logprob, (int, float)) else None
        tokens.append(GeneratedToken(token_id=None, token=token, logprob=logprob))
    return tokens


def _target_trace_from_echo(
    tokens: list[GeneratedToken],
    prompt_prefix: str,
    target_text: str,
) -> list[TokenScore]:
    combined = ""
    trace: list[TokenScore] = []
    target_start = len(prompt_prefix)
    target_end = target_start + len(target_text)

    for token in tokens:
        before_len = len(combined)
        combined += token.token
        after_len = len(combined)
        if after_len <= target_start:
            continue
        if before_len >= target_end:
            break

        piece_start = max(target_start - before_len, 0)
        piece_end = min(target_end - before_len, len(token.token))
        piece = token.token[piece_start:piece_end]
        if not piece:
            piece = token.token
        trace.append(TokenScore(
            index=len(trace),
            token_id=token.token_id,
            piece=piece,
            logprob=token.logprob,
            generated=token.token,
            generated_token_id=token.token_id,
            missing=token.logprob is None,
        ))
        if len(combined) >= len(prompt_prefix) + len(target_text):
            break

    if not trace and target_text:
        trace.append(TokenScore(0, None, target_text, None, "", None, True))
    return trace
