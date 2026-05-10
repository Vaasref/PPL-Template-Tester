from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field

from .models import Group, InjectedMessage, InnerFormatter, Message, OuterFormatter


@dataclass(frozen=True)
class MatchSpec:
    """Criteria for a rule to match a message. Both fields are optional filters."""
    name: str = "*"        # glob pattern against msg.name; "*" matches anything
    role: str | None = None  # exact role string; None matches any role
    index: int | None = None  # ordinal matching block among name/role matches
    from_end: bool = False
    count: int | None = None  # number of matching messages to select from index
    offset: int | None = None  # message offset used with count

    def matches(self, msg: Message) -> bool:
        name_ok = self.name == "*" or fnmatch.fnmatchcase(msg.name or "", self.name)
        role_ok = self.role is None or self.role == msg.role
        return name_ok and role_ok


@dataclass(frozen=True)
class GroupingRule:
    match_spec: MatchSpec = field(default_factory=MatchSpec)
    mode: str = "group"
    before: bool = False
    after: bool = False
    inject_before: list[InjectedMessage] = field(default_factory=list)
    outer_formatter: OuterFormatter | None = field(default=None, compare=False, hash=False)
    inner_formatter: InnerFormatter | None = field(default=None, compare=False, hash=False)
    include_in_ppl: bool = False
    max_messages_per_group: int | None = None

    def matches(self, msg: Message, selected_source_indexes: set[int] | None = None) -> bool:
        if not self.match_spec.matches(msg):
            return False
        if self.match_spec.index is None and self.match_spec.count is None:
            return True
        return (
            selected_source_indexes is not None and msg.source_index in selected_source_indexes
        )


@dataclass(frozen=True)
class GroupingConfig:
    rules: list[GroupingRule]

    def rule_for(
        self,
        msg: Message,
        selected_source_indexes_by_rule: dict[int, set[int]] | None = None,
    ) -> GroupingRule:
        matched = GroupingRule()
        for index, rule in enumerate(self.rules):
            selected = None if selected_source_indexes_by_rule is None else selected_source_indexes_by_rule.get(index)
            if rule.matches(msg, selected):
                matched = rule
        return matched


def _selected_source_indexes_by_rule(
    messages: list[Message],
    rules: list[GroupingRule],
) -> dict[int, set[int]]:
    selected_by_rule: dict[int, set[int]] = {}
    for rule_index, rule in enumerate(rules):
        if rule.match_spec.index is None and rule.match_spec.count is None:
            continue

        if rule.match_spec.count is not None:
            candidates = [
                msg.source_index for msg in messages
                if msg.role == "assistant" and rule.match_spec.matches(msg)
            ]
            offset = rule.match_spec.offset or 0
            if rule.match_spec.from_end:
                end = max(0, len(candidates) - offset)
                start = max(0, end - rule.match_spec.count)
            else:
                start = min(len(candidates), offset)
                end = min(len(candidates), start + rule.match_spec.count)
            selected_by_rule[rule_index] = set(candidates[start:end])
            continue

        blocks: list[list[int]] = []
        current: list[int] = []
        for msg in messages:
            if msg.role == "assistant" and rule.match_spec.matches(msg):
                current.append(msg.source_index)
            elif current:
                blocks.append(current)
                current = []
        if current:
            blocks.append(current)

        selected_index = len(blocks) - 1 - rule.match_spec.index if rule.match_spec.from_end else rule.match_spec.index
        if 0 <= selected_index < len(blocks):
            selected_by_rule[rule_index] = set(blocks[selected_index])
        else:
            selected_by_rule[rule_index] = set()
    return selected_by_rule


def group_messages(messages: list[Message], config: GroupingConfig) -> list[Group]:
    grouped: list[Group] = []
    current: list[Message] = []
    current_injections: list[InjectedMessage] = []
    current_outer: OuterFormatter | None = None
    current_include_in_ppl: bool = False
    current_max_messages: int | None = None
    selected_source_indexes_by_rule = _selected_source_indexes_by_rule(messages, config.rules)

    def flush() -> None:
        nonlocal current, current_injections, current_outer, current_include_in_ppl
        nonlocal current_max_messages
        if current:
            grouped.append(Group(
                messages=current,
                inject_before=current_injections,
                outer_formatter=current_outer,
                include_in_ppl=current_include_in_ppl,
            ))
            current = []
            current_injections = []
            current_outer = None
            current_include_in_ppl = False
            current_max_messages = None

    for msg in messages:
        if msg.role != "assistant":
            flush()
            grouped.append(Group(messages=[msg], inject_before=[]))
            continue

        rule = config.rule_for(msg, selected_source_indexes_by_rule)

        if rule.mode == "break":
            before = rule.before or not (rule.before or rule.after)
            after = rule.after or not (rule.before or rule.after)
        elif rule.mode == "group":
            before = False
            after = False
        else:
            raise ValueError(f"Unknown grouping rule mode: {rule.mode!r}")

        if before:
            flush()

        effective_max = rule.max_messages_per_group
        if effective_max is None:
            effective_max = current_max_messages
        if current and effective_max and len(current) >= effective_max:
            flush()

        if current and rule.inject_before:
            flush()

        if rule.inject_before:
            current_injections.extend(rule.inject_before)

        if rule.outer_formatter is not None and current_outer is None:
            current_outer = rule.outer_formatter

        if rule.inner_formatter is not None:
            msg.inner_formatter = rule.inner_formatter

        if rule.include_in_ppl:
            current_include_in_ppl = True

        current_max_messages = effective_max

        current.append(msg)

        if after:
            flush()
            continue

        if current_max_messages and len(current) >= current_max_messages:
            flush()

    flush()
    return grouped
