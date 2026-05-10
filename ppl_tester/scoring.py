from __future__ import annotations

from .backends.base import ScoringBackend
from .experiments import Experiment
from .formatting import HFOuterFormatter, render_sequence_with_target_markers
from .grouping import group_messages
from .models import Group, InnerFormatter, Message, OuterFormatter, ScoredSpan, ScoringCase, TokenScore


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_target_text(
    backend: ScoringBackend,
    prompt_prefix: str,
    target_text: str,
) -> tuple[float | None, float | None, list[TokenScore], str]:
    return backend.score_target_text(prompt_prefix, target_text)


# ---------------------------------------------------------------------------
# Scoring case construction
# ---------------------------------------------------------------------------

def _scored_message_span(
    groups: list[Group],
    group_idx: int,
    target_source_index: int,
    outer: OuterFormatter,
    inner: InnerFormatter,
    experiment_name: str,
) -> tuple[str, str]:
    """Return (prompt_prefix, target_text) for one extra message included in PPL."""
    start_marker = f"<<<IPP_START_{experiment_name}_{target_source_index}>>>"
    end_marker = f"<<<IPP_END_{experiment_name}_{target_source_index}>>>"

    rendered = render_sequence_with_target_markers(
        groups=groups[: group_idx + 1],
        default_outer=outer,
        default_inner=inner,
        target_source_index=target_source_index,
        start_marker=start_marker,
        end_marker=end_marker,
        include_target_suffix=False,
    )

    if rendered.count(start_marker) != 1 or rendered.count(end_marker) != 1:
        raise ValueError(
            f"Could not isolate include_in_ppl span for message {target_source_index} "
            f"in experiment {experiment_name!r}."
        )

    before, rest = rendered.split(start_marker, 1)
    target_text, _ = rest.split(end_marker, 1)
    return before, target_text


def _extra_scored_group_indexes(groups: list[Group]) -> list[int]:
    return [
        index for index, group in enumerate(groups)
        if group.include_in_ppl and group.messages and group.messages[0].role == "assistant"
    ]


def messages_for_experiment(
    messages: list[Message],
    target_message: Message,
    max_input_messages: int | None,
) -> list[Message]:
    history = messages[: target_message.source_index + 1]
    if max_input_messages is None or len(history) <= max_input_messages:
        return history
    return history[-max_input_messages:]


def make_scoring_case(
    messages: list[Message],
    experiment: Experiment,
    default_outer: OuterFormatter,
    target_message: Message,
    include_target_suffix: bool,
) -> ScoringCase:
    experiment_messages = messages_for_experiment(messages, target_message, experiment.max_input_messages)
    groups = group_messages(experiment_messages, experiment.grouping)
    start_marker = f"<<<TARGET_START_{experiment.name}>>>"
    end_marker = f"<<<TARGET_END_{experiment.name}>>>"

    outer = experiment.default_outer if experiment.default_outer is not None else default_outer

    target_group_idx = next(
        i for i, g in enumerate(groups)
        if any(msg.source_index == target_message.source_index for msg in g.messages)
    )
    extra_scored_spans: list[ScoredSpan] = []
    for group_idx in _extra_scored_group_indexes(groups[:target_group_idx]):
        group = groups[group_idx]
        for msg in group.messages:
            prompt, target_text = _scored_message_span(
                groups, group_idx, msg.source_index, outer, experiment.default_inner, experiment.name
            )
            extra_scored_spans.append(ScoredSpan(
                prompt_prefix=prompt,
                target_text=target_text,
                block_index=group_idx + 1,
                block_count=len(groups),
            ))

    rendered = render_sequence_with_target_markers(
        groups=groups,
        default_outer=outer,
        default_inner=experiment.default_inner,
        target_source_index=target_message.source_index,
        start_marker=start_marker,
        end_marker=end_marker,
        include_target_suffix=include_target_suffix,
    )

    if rendered.count(start_marker) != 1 or rendered.count(end_marker) != 1:
        raise ValueError(f"Could not isolate target span for experiment {experiment.name!r}.")

    before, rest = rendered.split(start_marker, 1)
    target, after = rest.split(end_marker, 1)

    hf_messages = None
    if isinstance(outer, HFOuterFormatter):
        hf_messages = outer.build_hf_messages(groups, experiment.default_inner)

    final_span = ScoredSpan(
        prompt_prefix=before,
        target_text=target,
        block_index=target_group_idx + 1,
        block_count=len(groups),
    )

    return ScoringCase(
        prompt_prefix=before,
        target_text=target,
        suffix_after_target=after,
        target_message=target_message,
        grouped_count=len(groups),
        input_message_count=len(experiment_messages),
        rendered_text=rendered,
        hf_messages=hf_messages,
        extra_scored_groups=[(span.prompt_prefix, span.target_text) for span in extra_scored_spans],
        scored_spans=[*extra_scored_spans, final_span],
    )


def find_target_assistant(messages: list[Message]) -> Message:
    assistants = [msg for msg in messages if msg.role == "assistant"]
    if not assistants:
        raise ValueError("No visible assistant message found.")
    return assistants[-1]
