from __future__ import annotations

from typing import Any

from ppl_tester.models import TokenScore

from .base import ScoringBackend
from .base import finish_scores
from .openai_compat import OpenAICompatBackend


class OllamaBackend(OpenAICompatBackend):
    name = "Ollama"

    @classmethod
    def can_handle(cls, base_url: str, timeout: float = 3.0, api_key: str | None = None) -> bool:
        backend = cls.__new__(cls)
        ScoringBackend.__init__(backend, base_url, api_key=api_key)
        backend.model = None
        try:
            response = backend.get_json("/api/version", timeout=timeout)
        except Exception:
            return False
        return isinstance(response.get("version"), str)

    def detect_model(self) -> str:
        response = self.get_json("/v1/models", timeout=5.0)
        models = response.get("data")
        if isinstance(models, list) and models and isinstance(models[0], dict):
            model_id = models[0].get("id")
            if isinstance(model_id, str):
                return model_id
        raise RuntimeError("Ollama: /v1/models did not return a usable model id.")

    def score_target_text(
        self,
        prompt_prefix: str,
        target_text: str,
    ) -> tuple[float | None, float | None, list[TokenScore], str]:
        if self.tokenizer is None:
            raise RuntimeError("Ollama scoring requires the HuggingFace tokenizer configured by --tokenizer.")

        prompt_token_count = self.count_text_tokens(prompt_prefix)
        target_token_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
        if not target_token_ids:
            return None, None, [], "empty_target"

        pieces = [self.tokenizer.decode([token_id]) for token_id in target_token_ids]
        running_prompt = prompt_prefix
        trace: list[TokenScore] = []
        logprob_sum = 0.0

        for index, token_id in enumerate(target_token_ids):
            piece = pieces[index]
            if index == 0:
                self.set_measured_prompt_processing()
            response, request_error = self._generate_with_retry(running_prompt)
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

            generated = response.get("response")
            generated_text = generated if isinstance(generated, str) else ""
            logprob = _extract_piece_logprob(response, piece)
            if logprob is None:
                trace.append(TokenScore(index, token_id, piece, None, generated_text, None, True))
            else:
                trace.append(TokenScore(index, token_id, piece, logprob, generated_text, None, False))
                logprob_sum += logprob
            running_prompt += piece
            self.set_context_position(prompt_token_count + index + 1)
            self.set_measured_position(index + 1, trace, logprob_sum)

        ppl, avg_nll, status = finish_scores(trace, logprob_sum)
        return ppl, avg_nll, trace, status

    def _generate_payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 20,
            "options": {
                "num_predict": 1,
                "temperature": 1,
                "top_k": 0,
                "top_p": 1,
                "min_p": 0,
                "repeat_penalty": 1,
            },
        }

    def _generate_with_retry(self, prompt: str, retries: int = 1) -> tuple[dict[str, Any] | None, str | None]:
        last_error: str | None = None
        for attempt in range(retries + 1):
            try:
                return self.post_json("/api/generate", self._generate_payload(prompt)), None
            except Exception as exc:
                last_error = str(exc)
                if attempt >= retries:
                    break
        return None, last_error


def _extract_piece_logprob(response: dict[str, Any], piece: str) -> float | None:
    logprobs = response.get("logprobs")
    if not isinstance(logprobs, list) or not logprobs or not isinstance(logprobs[0], dict):
        raise RuntimeError(f"Ollama /api/generate did not return logprobs: {response}")

    first = logprobs[0]
    if first.get("token") == piece and isinstance(first.get("logprob"), (int, float)):
        return float(first["logprob"])

    top_logprobs = first.get("top_logprobs")
    if isinstance(top_logprobs, list):
        for item in top_logprobs:
            if isinstance(item, dict) and item.get("token") == piece and isinstance(item.get("logprob"), (int, float)):
                return float(item["logprob"])
    return None


BACKEND_CLASS = OllamaBackend
