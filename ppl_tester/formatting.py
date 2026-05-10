from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import Group, InjectedMessage, InnerFormatter, Message


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip(" \t") for line in text.split("\n")).strip()


# ---------------------------------------------------------------------------
# Inner formatter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TemplateSpec:
    """Formats individual messages within a group turn.

    prefix / suffix support {name}, {role}, and {message_id} substitutions.
    separator is inserted between consecutive messages within the same group.
    """
    prefix: str = "{name}: "
    suffix: str = ""
    separator: str = "\n"

    def render(self, msg: Message) -> str:
        subs = {"name": msg.name or "Assistant", "role": msg.role, "message_id": msg.source_index}
        text = normalize_text(msg.text)
        return self.prefix.format(**subs) + text + self.suffix.format(**subs)


# ---------------------------------------------------------------------------
# Outer formatters
# ---------------------------------------------------------------------------

def _resolve_inner(msg: Message, default_inner: InnerFormatter) -> InnerFormatter:
    return msg.inner_formatter if msg.inner_formatter is not None else default_inner


def _subs_for_message(msg: Message) -> dict[str, Any]:
    return {"name": msg.name or "Assistant", "role": msg.role, "message_id": msg.source_index}


def _inner_separator(default_inner: InnerFormatter) -> str:
    return getattr(default_inner, "separator", "\n")


def _render_group_items(
    messages: list[Message],
    default_inner: InnerFormatter,
) -> str:
    sep = _inner_separator(default_inner)
    return sep.join(_resolve_inner(msg, default_inner).render(msg) for msg in messages)


def _render_marked_items(
    messages: list[Message],
    default_inner: InnerFormatter,
    target_source_index: int,
    start_marker: str,
    end_marker: str,
    include_target_suffix: bool,
) -> str:
    """Return joined item content with start/end markers around the target item.

    When include_target_suffix is False the end marker is placed immediately
    after the target item's text. When True the marker stays open until after
    all remaining items, so the scored span includes any following group members.
    """
    sep = _inner_separator(default_inner)
    chunks: list[str] = []
    marker_open = False
    target_seen = False

    for index, msg in enumerate(messages):
        is_target = msg.source_index == target_source_index

        if index > 0:
            if is_target and not marker_open:
                chunks.append(start_marker)
                marker_open = True
            chunks.append(sep)
        elif is_target:
            chunks.append(start_marker)
            marker_open = True

        chunks.append(_resolve_inner(msg, default_inner).render(msg))

        if is_target:
            target_seen = True
            if not include_target_suffix:
                chunks.append(end_marker)
                marker_open = False

    if target_seen and marker_open:
        chunks.append(end_marker)

    return "".join(chunks)


@dataclass(frozen=True)
class CustomOuterFormatter:
    """Wraps each group turn with explicit prefix/suffix strings; no tokenizer needed.

    prefix/suffix wrap the entire group (all messages joined by the inner separator).
    separator is inserted between consecutive turns in the rendered output.
    """
    prefix: str = ""
    suffix: str = ""
    separator: str = ""

    def _subs_for_group(self, group: Group) -> dict[str, Any]:
        return _subs_for_message(group.messages[0])

    def _prefix_for_group(self, group: Group) -> str:
        return self.prefix.format(**self._subs_for_group(group))

    def _suffix_for_group(self, group: Group) -> str:
        return self.suffix.format(**self._subs_for_group(group))

    def _render_group(self, group: Group, default_inner: InnerFormatter) -> str:
        content = _render_group_items(group.messages, default_inner)
        if group.messages:
            return self._prefix_for_group(group) + content + self._suffix_for_group(group)
        return self.prefix + content + self.suffix

    def _render_injected(self, inj: InjectedMessage, group: Group) -> str:
        subs = self._subs_for_group(group) if group.messages else {}
        return self.prefix + inj.content.format(**subs) + self.suffix

    def render_batch(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
        is_continuation: bool = False,
    ) -> str:
        parts: list[str] = []
        for group in groups:
            for inj in group.inject_before:
                parts.append(self._render_injected(inj, group))
            if group.messages:
                parts.append(self._render_group(group, default_inner))
        return self.separator.join(parts)

    def render_batch_with_target_markers(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
        target_source_index: int,
        start_marker: str,
        end_marker: str,
        include_target_suffix: bool,
        is_continuation: bool = False,
    ) -> str:
        parts: list[str] = []
        for group in groups:
            for inj in group.inject_before:
                parts.append(self._render_injected(inj, group))
            if not group.messages:
                continue

            contains_target = any(msg.source_index == target_source_index for msg in group.messages)
            if not contains_target:
                parts.append(self._render_group(group, default_inner))
                continue

            # Start marker precedes prefix when the target is the first item so
            # that prefix is included in the scored span.
            chunks: list[str] = []
            first_is_target = group.messages[0].source_index == target_source_index
            if first_is_target:
                chunks.append(start_marker)

            chunks.append(self._prefix_for_group(group))
            chunks.append(_render_marked_items(
                group.messages,
                default_inner,
                target_source_index,
                start_marker if not first_is_target else "",
                end_marker if not include_target_suffix else "",
                include_target_suffix=False,
            ))
            chunks.append(self._suffix_for_group(group))

            if include_target_suffix:
                chunks.append(end_marker)

            parts.append("".join(chunks))

        return self.separator.join(parts)


@dataclass
class HFOuterFormatter:
    """Renders groups through the HuggingFace tokenizer's Jinja2 chat template."""
    tokenizer: Any
    force_full_turn: bool = False

    def build_hf_messages(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
    ) -> list[dict[str, str]]:
        hf: list[dict[str, str]] = []
        for group in groups:
            subs = _subs_for_message(group.messages[0]) if group.messages else {}
            for inj in group.inject_before:
                hf.append({"role": inj.role, "content": inj.content.format(**subs)})
            if not group.messages:
                continue
            if group.messages[0].role in {"system", "user"}:
                hf.append({
                    "role": group.messages[0].role,
                    "content": normalize_text(group.messages[0].text),
                })
            else:
                hf.append({"role": "assistant", "content": _render_group_items(group.messages, default_inner)})
        return hf

    def _apply_template(self, hf_messages: list[dict[str, str]], is_continuation: bool) -> str:
        if self.force_full_turn:
            return self._render_per_turn(hf_messages, keep_first_bos=not is_continuation)
        result: str = self.tokenizer.apply_chat_template(
            hf_messages, tokenize=False, add_generation_prompt=False
        )
        if is_continuation:
            result = _strip_leading_bos(self.tokenizer, result)
        return result

    def _render_per_turn(self, hf_messages: list[dict[str, str]], keep_first_bos: bool) -> str:
        parts: list[str] = []
        for index, chunk in enumerate(_full_turn_chunks(hf_messages)):
            token_ids = self.tokenizer.apply_chat_template(
                chunk, tokenize=True, add_generation_prompt=False
            )
            text: str = self.tokenizer.decode(token_ids, skip_special_tokens=False)
            if index > 0 or not keep_first_bos:
                text = _strip_leading_bos(self.tokenizer, text)
            parts.append(text)
        return "".join(parts)

    def render_batch(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
        is_continuation: bool = False,
    ) -> str:
        hf_messages = self.build_hf_messages(groups, default_inner)
        if not hf_messages:
            return ""
        return self._apply_template(hf_messages, is_continuation)

    def render_batch_with_target_markers(
        self,
        groups: list[Group],
        default_inner: InnerFormatter,
        target_source_index: int,
        start_marker: str,
        end_marker: str,
        include_target_suffix: bool,
        is_continuation: bool = False,
    ) -> str:
        hf: list[dict[str, str]] = []
        for group in groups:
            subs = _subs_for_message(group.messages[0]) if group.messages else {}
            for inj in group.inject_before:
                hf.append({"role": inj.role, "content": inj.content.format(**subs)})
            if not group.messages:
                continue
            contains_target = any(msg.source_index == target_source_index for msg in group.messages)
            if group.messages[0].role in {"system", "user"}:
                hf.append({
                    "role": group.messages[0].role,
                    "content": normalize_text(group.messages[0].text),
                })
            elif contains_target:
                hf.append({"role": "assistant", "content": _render_marked_items(
                    group.messages, default_inner, target_source_index,
                    start_marker, end_marker, include_target_suffix,
                )})
            else:
                hf.append({"role": "assistant", "content": _render_group_items(group.messages, default_inner)})

        return self._apply_template(hf, is_continuation)


# ---------------------------------------------------------------------------
# Sequence rendering
# ---------------------------------------------------------------------------

def _batch_by_formatter(
    groups: list[Group],
    default_outer: Any,
) -> list[tuple[Any, list[Group]]]:
    batches: list[tuple[Any, list[Group]]] = []
    current_fmt = None
    current_batch: list[Group] = []
    for group in groups:
        fmt = group.outer_formatter if group.outer_formatter is not None else default_outer
        if current_fmt is None:
            current_fmt = fmt
        if fmt is not current_fmt:
            batches.append((current_fmt, current_batch))
            current_fmt = fmt
            current_batch = []
        current_batch.append(group)
    if current_batch:
        batches.append((current_fmt, current_batch))
    return batches


def render_sequence(
    groups: list[Group],
    default_outer: Any,
    default_inner: InnerFormatter,
) -> str:
    parts: list[str] = []
    for i, (fmt, batch) in enumerate(_batch_by_formatter(groups, default_outer)):
        parts.append(fmt.render_batch(batch, default_inner, is_continuation=(i > 0)))
    return "".join(parts)


def render_sequence_with_target_markers(
    groups: list[Group],
    default_outer: Any,
    default_inner: InnerFormatter,
    target_source_index: int,
    start_marker: str,
    end_marker: str,
    include_target_suffix: bool,
) -> str:
    batches = _batch_by_formatter(groups, default_outer)
    parts: list[str] = []
    for i, (fmt, batch) in enumerate(batches):
        is_cont = i > 0
        contains_target = any(
            any(msg.source_index == target_source_index for msg in g.messages)
            for g in batch
        )
        if contains_target:
            parts.append(fmt.render_batch_with_target_markers(
                batch, default_inner,
                target_source_index, start_marker, end_marker, include_target_suffix,
                is_continuation=is_cont,
            ))
        else:
            parts.append(fmt.render_batch(batch, default_inner, is_continuation=is_cont))
    return "".join(parts)


# ---------------------------------------------------------------------------
# BOS helpers
# ---------------------------------------------------------------------------

def _strip_leading_bos(tokenizer: Any, text: str) -> str:
    candidates: list[str] = []
    bos_token = getattr(tokenizer, "bos_token", None)
    if isinstance(bos_token, str) and bos_token:
        candidates.append(bos_token)
    candidates.append("<bos>")
    for bos in candidates:
        if text.startswith(bos):
            return text[len(bos):]
    return text


def _full_turn_chunks(hf_messages: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """Split messages into template-friendly chunks for force_full_turn mode.

    Rendering each message as a one-message conversation breaks templates that
    reject assistant-only conversations. Keeping a preceding user/system turn
    with the assistant preserves alternation while still avoiding one large
    multi-turn render.
    """
    chunks: list[list[dict[str, str]]] = []
    pending: list[dict[str, str]] = []

    for message in hf_messages:
        role = message.get("role")
        if role in {"user", "system"} and pending and pending[-1].get("role") != "system":
            chunks.append(pending)
            pending = []

        pending.append(message)

        if role == "assistant":
            chunks.append(pending)
            pending = []

    if pending:
        chunks.append(pending)

    return chunks
