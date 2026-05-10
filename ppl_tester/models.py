from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class InnerFormatter(Protocol):
    def render(self, msg: Message) -> str: ...


class OuterFormatter(Protocol):
    def render_batch(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
        is_continuation: bool = False,
    ) -> str: ...

    def render_batch_with_target_markers(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
        target_source_index: int,
        start_marker: str,
        end_marker: str,
        include_target_suffix: bool,
        is_continuation: bool = False,
    ) -> str: ...


@dataclass
class Message:
    source_index: int
    role: str
    name: str | None
    text: str
    inner_formatter: InnerFormatter | None = field(default=None, compare=False)


@dataclass(frozen=True)
class InjectedMessage:
    role: str
    content: str


@dataclass
class Group:
    messages: list[Message]
    inject_before: list[InjectedMessage]
    outer_formatter: OuterFormatter | None = field(default=None, compare=False)
    include_in_ppl: bool = False


@dataclass(frozen=True)
class TokenScore:
    index: int
    token_id: int | None
    piece: str
    logprob: float | None
    generated: str
    generated_token_id: int | None
    missing: bool


@dataclass(frozen=True)
class ScoredSpan:
    prompt_prefix: str
    target_text: str
    block_index: int
    block_count: int


@dataclass(frozen=True)
class ScoringCase:
    prompt_prefix: str
    target_text: str
    suffix_after_target: str
    target_message: Message
    grouped_count: int
    input_message_count: int
    rendered_text: str
    hf_messages: list[dict[str, str]] | None = None
    extra_scored_groups: list[tuple[str, str]] = field(default_factory=list)
    scored_spans: list[ScoredSpan] = field(default_factory=list)
