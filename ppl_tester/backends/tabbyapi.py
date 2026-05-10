from __future__ import annotations

from typing import Any

from ppl_tester.models import TokenScore

from .base import ScoringBackend, finish_scores
from .openai_compat import OpenAICompatBackend


class TabbyAPIBackend(OpenAICompatBackend):
    name = "TabbyAPI"

    @classmethod
    def can_handle(cls, base_url: str, timeout: float = 3.0, api_key: str | None = None) -> bool:
        backend = cls.__new__(cls)
        ScoringBackend.__init__(backend, base_url, api_key=api_key)
        backend.model = None
        try:
            response = backend.get_json("/v1/model", timeout=timeout)
        except Exception:
            try:
                spec = backend.get_json("/openapi.json", timeout=timeout)
            except Exception:
                return False
            info = spec.get("info")
            return isinstance(info, dict) and info.get("title") == "TabbyAPI"
        return any(key in response for key in ("id", "model_name", "name", "model"))

    def encode(self, text: str) -> list[int]:
        response = self.post_json(
            "/v1/token/encode",
            {
                "text": text,
                "add_bos_token": False,
                "encode_special_tokens": True,
                "decode_special_tokens": True,
            },
        )
        tokens = response.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
            raise RuntimeError(f"Unexpected /v1/token/encode response: {response}")
        return tokens

    def decode(self, tokens: list[int]) -> str:
        response = self.post_json(
            "/v1/token/decode",
            {
                "tokens": tokens,
                "add_bos_token": False,
                "encode_special_tokens": True,
                "decode_special_tokens": True,
            },
        )
        text = response.get("text")
        if not isinstance(text, str):
            raise RuntimeError(f"Unexpected /v1/token/decode response: {response}")
        return text

    def count_text_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def completion_payload(self, prompt: str) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 1,
            "top_k": 0,
            "top_p": 1,
            "min_p": 0,
            "repetition_penalty": 1,
            "stream": False,
            "logprobs": 4096,
            "add_bos_token": False,
            "token_healing": False,
        }

    def score_target_text(
        self,
        prompt_prefix: str,
        target_text: str,
    ) -> tuple[float | None, float | None, list[TokenScore], str]:
        prompt_token_count = self.count_text_tokens(prompt_prefix)
        target_token_ids = self.encode(target_text)
        if not target_token_ids:
            return None, None, [], "empty_target"

        pieces = [self.decode([token_id]) for token_id in target_token_ids]
        running_prompt = prompt_prefix
        trace: list[TokenScore] = []
        logprob_sum = 0.0

        for index, token_id in enumerate(target_token_ids):
            piece = pieces[index]
            if index == 0:
                self.set_measured_prompt_processing()
            response, request_error = self._completion_with_retry(running_prompt)
            if response is None:
                trace.append(TokenScore(
                    index=index,
                    token_id=token_id,
                    piece=piece,
                    logprob=None,
                    generated=f"request_error: {request_error or 'unknown error'}",
                    generated_token_id=None,
                    missing=True,
                ))
                running_prompt += piece
                self.set_context_position(prompt_token_count + index + 1)
                self.set_measured_position(index + 1, trace, logprob_sum)
                continue

            generated = _extract_generated_text(response)
            logprob = _extract_piece_logprob(response, piece)
            if logprob is None:
                trace.append(TokenScore(index, token_id, piece, None, generated, None, True))
            else:
                trace.append(TokenScore(index, token_id, piece, logprob, generated, None, False))
                logprob_sum += logprob
            running_prompt += piece
            self.set_context_position(prompt_token_count + index + 1)
            self.set_measured_position(index + 1, trace, logprob_sum)

        ppl, avg_nll, status = finish_scores(trace, logprob_sum)
        return ppl, avg_nll, trace, status

    def _completion_with_retry(self, prompt: str, retries: int = 1) -> tuple[dict[str, Any] | None, str | None]:
        last_error: str | None = None
        for attempt in range(retries + 1):
            try:
                return self.post_json("/v1/completions", self.completion_payload(prompt)), None
            except Exception as exc:
                last_error = str(exc)
                if attempt >= retries:
                    break
        return None, last_error


def _extract_generated_text(response: dict[str, Any]) -> str:
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        text = choices[0].get("text")
        if isinstance(text, str):
            return text
    return ""


def _extract_piece_logprob(response: dict[str, Any], piece: str) -> float | None:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"Unexpected /v1/completions response: {response}")
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, dict):
        raise RuntimeError(f"/v1/completions did not return logprobs: {response}")

    tokens = logprobs.get("tokens")
    token_logprobs = logprobs.get("token_logprobs")
    if (
        isinstance(tokens, list)
        and tokens
        and tokens[0] == piece
        and isinstance(token_logprobs, list)
        and token_logprobs
        and isinstance(token_logprobs[0], (int, float))
    ):
        return float(token_logprobs[0])

    top_logprobs = logprobs.get("top_logprobs")
    if isinstance(top_logprobs, list) and top_logprobs and isinstance(top_logprobs[0], dict):
        value = _lookup_piece(top_logprobs[0], piece)
        if value is not None:
            return value
    return None


def _lookup_piece(top_logprobs: dict[str, Any], piece: str) -> float | None:
    for candidate in {piece, piece.replace(" ", "Ġ"), piece.replace(" ", "▁")}:
        value = top_logprobs.get(candidate)
        if isinstance(value, (int, float)):
            return float(value)
    return None


BACKEND_CLASS = TabbyAPIBackend
