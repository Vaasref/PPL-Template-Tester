from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:
    raise SystemExit("Missing dependency: PyYAML. Install with: python -m pip install pyyaml") from exc

from .formatting import CustomOuterFormatter, TemplateSpec
from .grouping import GroupingConfig, GroupingRule, MatchSpec
from .models import InjectedMessage, InnerFormatter, OuterFormatter


@dataclass
class Experiment:
    name: str
    default_inner: InnerFormatter
    grouping: GroupingConfig
    # None means use the HFOuterFormatter built from the CLI tokenizer
    default_outer: OuterFormatter | None = field(default=None, compare=False)
    force_full_turn: bool = False
    max_input_messages: int | None = None


def load_experiments(path: Path) -> list[Experiment]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("experiments"), list):
        raise ValueError("YAML must contain an experiments list.")

    raw_default = data.get("default", {})
    if not isinstance(raw_default, dict):
        raise ValueError("default must be a mapping.")

    raw_default_rules = raw_default.get("rules", [])
    if not isinstance(raw_default_rules, list):
        raise ValueError("default.rules must be a list.")
    default_rules = [_parse_grouping_rule(r, "<default.rules>") for r in raw_default_rules]

    default_inner: TemplateSpec | None = None
    if "inner" in raw_default:
        raw_di = raw_default["inner"]
        if not isinstance(raw_di, dict):
            raise ValueError("default.inner must be a mapping.")
        default_inner = _parse_inner(raw_di, "<default.inner>")

    default_outer: OuterFormatter | None = None
    default_force_full_turn: bool = False
    default_max_input_messages = _parse_optional_positive_int(
        raw_default.get("max_input_messages"),
        "max_input_messages",
        "<default>",
    )
    if "outer" in raw_default:
        raw_do = raw_default["outer"]
        if not isinstance(raw_do, dict):
            raise ValueError("default.outer must be a mapping.")
        default_outer, default_force_full_turn = _parse_outer(raw_do, "<default.outer>")

    experiments = [
        _parse_experiment(
            item,
            default_rules,
            default_inner,
            default_outer,
            default_force_full_turn,
            default_max_input_messages,
        )
        for item in data["experiments"]
    ]
    _validate_unique_names(experiments)
    return experiments


def _validate_unique_names(experiments: list[Experiment]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for experiment in experiments:
        if experiment.name in seen:
            duplicates.add(experiment.name)
        seen.add(experiment.name)
    if duplicates:
        names = ", ".join(sorted(repr(name) for name in duplicates))
        raise ValueError(f"Experiment names must be unique; duplicates: {names}")


def _merge_rules(defaults: list[GroupingRule], experiment: list[GroupingRule]) -> list[GroupingRule]:
    exp_specs = {r.match_spec for r in experiment}
    return [r for r in defaults if r.match_spec not in exp_specs] + experiment


def _parse_experiment(
    raw: Any,
    default_rules: list[GroupingRule],
    default_inner: TemplateSpec | None,
    default_outer: OuterFormatter | None,
    default_force_full_turn: bool,
    default_max_input_messages: int | None,
) -> Experiment:
    if not isinstance(raw, dict):
        raise ValueError("Each experiment must be a mapping.")

    name = _require_str(raw, "name")

    raw_inner = raw.get("inner")
    if raw_inner is not None:
        if not isinstance(raw_inner, dict):
            raise ValueError(f"Experiment {name!r}: inner must be a mapping.")
        inner = _parse_inner(raw_inner, name)
    else:
        inner = default_inner if default_inner is not None else TemplateSpec()

    if "outer" in raw:
        outer, force_full_turn = _parse_outer(raw["outer"], name)
    else:
        outer, force_full_turn = default_outer, default_force_full_turn

    max_input_messages = _parse_optional_positive_int(
        raw.get("max_input_messages", default_max_input_messages),
        "max_input_messages",
        name,
    )

    raw_rules = raw.get("rules", [])
    if not isinstance(raw_rules, list):
        raise ValueError(f"Experiment {name!r}: rules must be a list.")
    experiment_rules = [_parse_grouping_rule(r, name) for r in raw_rules]

    if default_rules:
        rules = _merge_rules(default_rules, experiment_rules)
    elif experiment_rules:
        rules = experiment_rules
    else:
        rules = [GroupingRule()]

    return Experiment(
        name=name,
        default_inner=inner,
        grouping=GroupingConfig(rules=rules),
        default_outer=outer,
        force_full_turn=force_full_turn,
        max_input_messages=max_input_messages,
    )


def _parse_inner(raw: dict[str, Any], context: str) -> TemplateSpec:
    known = {"prefix", "suffix", "separator"}
    extra = set(raw) - known
    if extra:
        raise ValueError(f"{context}: unknown inner keys: {extra}")
    return TemplateSpec(
        prefix=str(raw.get("prefix", "{name}: ")),
        suffix=str(raw.get("suffix", "")),
        separator=str(raw.get("separator", "\n")),
    )


def _parse_outer(raw: Any, context: str) -> tuple[OuterFormatter | None, bool]:
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: outer must be a mapping.")
    fmt_type = str(raw.get("type", "hf")).lower()
    if fmt_type == "custom":
        return CustomOuterFormatter(
            prefix=str(raw.get("prefix", "")),
            suffix=str(raw.get("suffix", "")),
            separator=str(raw.get("separator", "")),
        ), False
    if fmt_type == "hf":
        return None, bool(raw.get("force_full_turn", False))
    raise ValueError(f"{context}: outer type must be 'hf' or 'custom'.")


def _parse_match_spec(raw_match: Any, context: str) -> MatchSpec:
    if isinstance(raw_match, str):
        return MatchSpec(name=raw_match)
    if isinstance(raw_match, dict):
        known = {"name", "role", "index", "offset", "from", "count"}
        extra = set(raw_match) - known
        if extra:
            raise ValueError(f"{context}: unknown match keys: {extra}")

        index = raw_match.get("index")
        if index is not None and (not isinstance(index, int) or index < 0):
            raise ValueError(f"{context}: match.index must be a non-negative int.")

        offset = raw_match.get("offset")
        if offset is not None and (not isinstance(offset, int) or offset < 0):
            raise ValueError(f"{context}: match.offset must be a non-negative int.")
        if offset is not None and index is not None:
            raise ValueError(f"{context}: use either match.index or match.offset, not both.")

        count = raw_match.get("count")
        if count is not None and (not isinstance(count, int) or count <= 0):
            raise ValueError(f"{context}: match.count must be a positive int.")
        if offset is not None and count is None:
            raise ValueError(f"{context}: match.offset requires match.count.")

        origin = str(raw_match.get("from", "start")).lower()
        if origin not in {"start", "end"}:
            raise ValueError(f"{context}: match.from must be 'start' or 'end'.")

        return MatchSpec(
            name=str(raw_match.get("name", "*")),
            role=str(raw_match["role"]) if "role" in raw_match else None,
            index=index,
            from_end=((index is not None or offset is not None or count is not None) and origin == "end"),
            count=count,
            offset=offset,
        )
    raise ValueError(f"{context}: match must be a string or a mapping.")


def _parse_grouping_rule(raw: Any, context: str) -> GroupingRule:
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: each rule must be a mapping.")

    mode = str(raw.get("mode", "group")).lower()
    if mode not in {"group", "break"}:
        raise ValueError(f"{context}: rule mode must be 'group' or 'break'.")

    inner_formatter: TemplateSpec | None = None
    if "inner" in raw:
        raw_inner = raw["inner"]
        if not isinstance(raw_inner, dict):
            raise ValueError(f"{context}: rule inner must be a mapping.")
        inner_formatter = _parse_inner(raw_inner, context)

    outer_formatter: OuterFormatter | None = None
    if "outer" in raw:
        raw_outer = raw["outer"]
        if not isinstance(raw_outer, dict):
            raise ValueError(f"{context}: rule outer must be a mapping.")
        fmt_type = str(raw_outer.get("type", "custom")).lower()
        if fmt_type != "custom":
            raise ValueError(f"{context}: per-rule outer must be type 'custom' (hf requires a tokenizer).")
        outer_formatter = CustomOuterFormatter(
            prefix=str(raw_outer.get("prefix", "")),
            suffix=str(raw_outer.get("suffix", "")),
            separator=str(raw_outer.get("separator", "")),
        )

    max_messages = _parse_optional_positive_int(
        raw.get("max_messages_per_group"),
        "max_messages_per_group",
        context,
    )

    return GroupingRule(
        match_spec=_parse_match_spec(raw.get("match", "*"), context),
        mode=mode,
        before=bool(raw.get("before", False)),
        after=bool(raw.get("after", False)),
        inject_before=_parse_injected_messages(raw.get("inject_before", []), context),
        inner_formatter=inner_formatter,
        outer_formatter=outer_formatter,
        include_in_ppl=bool(raw.get("include_in_ppl", False)),
        max_messages_per_group=max_messages,
    )


def _parse_optional_positive_int(value: Any, key: str, context: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context}: {key} must be a positive int.")
    return value


def _parse_injected_messages(raw: Any, context: str) -> list[InjectedMessage]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{context}: inject_before must be a list.")
    injected: list[InjectedMessage] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{context}: injected messages must be mappings.")
        injected.append(InjectedMessage(
            role=_require_str(item, "role"),
            content=_require_str(item, "content"),
        ))
    return injected


def _require_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing or invalid string key: {key!r}")
    return value
