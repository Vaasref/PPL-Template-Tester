from __future__ import annotations

import math
from typing import Any

from ppl_tester.models import TokenScore

from .base import BackendError, ScoringBackend, finish_scores


class LlamaCppBackend(ScoringBackend):
    name = "llama.cpp"

    @classmethod
    def can_handle(cls, base_url: str, timeout: float = 3.0, api_key: str | None = None) -> bool:
        backend = cls(base_url, api_key=api_key)
        try:
            response = backend.post_json(
                "/tokenize",
                {"content": "test", "add_special": False},
                timeout=timeout,
            )
        except Exception:
            return False
        return isinstance(response.get("tokens"), list)

    def tokenize(self, text: str, with_pieces: bool = False) -> tuple[list[int], list[str]]:
        response = self.post_json(
            "/tokenize",
            {"content": text, "add_special": False, "with_pieces": with_pieces},
        )
        raw_tokens = response.get("tokens")
        if not isinstance(raw_tokens, list):
            raise BackendError(f"Unexpected /tokenize response: {response}")

        token_ids: list[int] = []
        pieces: list[str] = []
        for item in raw_tokens:
            if isinstance(item, int):
                token_ids.append(item)
                pieces.append("")
            elif isinstance(item, dict) and isinstance(item.get("id"), int):
                token_ids.append(item["id"])
                pieces.append(_piece_to_text(item.get("piece", "")))
            else:
                raise BackendError(f"Unexpected token entry from /tokenize: {item}")
        return token_ids, pieces

    def count_text_tokens(self, text: str) -> int:
        token_ids, _ = self.tokenize(text)
        return len(token_ids)

    def request_one_token(self, prompt_tokens: list[int], n_probs: int) -> dict[str, Any]:
        return self.post_json(
            "/completion",
            {
                "prompt": prompt_tokens,
                "n_predict": 1,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "n_probs": n_probs,
                "return_tokens": True,
            },
        )

    def request_one_token_with_retry(
        self,
        prompt_tokens: list[int],
        n_probs: int,
        retries: int = 1,
    ) -> tuple[dict[str, Any] | None, str | None]:
        last_error: str | None = None
        for attempt in range(retries + 1):
            try:
                return self.request_one_token(prompt_tokens, n_probs), None
            except Exception as exc:
                last_error = str(exc)
                if attempt >= retries:
                    break
        return None, last_error

    def score_target_text(
        self,
        prompt_prefix: str,
        target_text: str,
    ) -> tuple[float | None, float | None, list[TokenScore], str]:
        n_probs = 4096
        prompt_token_ids, _ = self.tokenize(prompt_prefix)
        target_token_ids, pieces = self.tokenize(target_text, with_pieces=True)

        if not target_token_ids:
            return None, None, [], "empty_target"

        prompt_tokens = list(prompt_token_ids)
        trace: list[TokenScore] = []
        logprob_sum = 0.0

        prompt_token_count = len(prompt_token_ids)
        for index, token_id in enumerate(target_token_ids):
            piece = pieces[index] if index < len(pieces) else ""
            if index == 0:
                self.set_measured_prompt_processing()
            response, request_error = self.request_one_token_with_retry(prompt_tokens, n_probs)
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
                prompt_tokens.append(token_id)
                self.set_context_position(prompt_token_count + index + 1)
                self.set_measured_position(index + 1, trace, logprob_sum)
                continue

            logprob, generated, generated_token_id = _extract_logprob(response, token_id)

            if logprob is None:
                trace.append(TokenScore(index, token_id, piece, None, generated, generated_token_id, True))
            else:
                trace.append(TokenScore(index, token_id, piece, logprob, generated, generated_token_id, False))
                logprob_sum += logprob

            prompt_tokens.append(token_id)
            self.set_context_position(prompt_token_count + index + 1)
            self.set_measured_position(index + 1, trace, logprob_sum)

        ppl, avg_nll, status = finish_scores(trace, logprob_sum)
        return ppl, avg_nll, trace, status


def _piece_to_text(piece: Any) -> str:
    if isinstance(piece, str):
        return piece
    if isinstance(piece, list):
        return bytes(piece).decode("utf-8", errors="replace")
    return ""


def _extract_generated_token_id(response: dict[str, Any]) -> int | None:
    tokens = response.get("tokens")
    if isinstance(tokens, list) and tokens and isinstance(tokens[0], int):
        return tokens[0]
    return None


def _flatten_probability_candidates(response: dict[str, Any]) -> list[dict[str, Any]]:
    blocks = response.get("completion_probabilities")
    if not isinstance(blocks, list) or not blocks or not isinstance(blocks[0], dict):
        return []
    first = blocks[0]
    candidates: list[dict[str, Any]] = []
    for key in ("probs", "top_logprobs", "top_probs"):
        values = first.get(key)
        if isinstance(values, list):
            candidates.extend(item for item in values if isinstance(item, dict))
            for item in values:
                if isinstance(item, dict):
                    for nested_key in ("top_logprobs", "top_probs"):
                        nested = item.get(nested_key)
                        if isinstance(nested, list):
                            candidates.extend(x for x in nested if isinstance(x, dict))
    return candidates


def _logprob_from_candidate(candidate: dict[str, Any]) -> float | None:
    logprob = candidate.get("logprob")
    if isinstance(logprob, (int, float)):
        return float(logprob)
    prob = candidate.get("prob")
    if isinstance(prob, (int, float)) and prob > 0:
        return math.log(float(prob))
    return None


def _extract_logprob(
    response: dict[str, Any],
    target_token_id: int,
) -> tuple[float | None, str, int | None]:
    generated = response.get("content")
    generated_text = generated if isinstance(generated, str) else ""
    generated_token_id = _extract_generated_token_id(response)
    for candidate in _flatten_probability_candidates(response):
        if candidate.get("id") == target_token_id:
            return _logprob_from_candidate(candidate), generated_text, generated_token_id
    return None, generated_text, generated_token_id
