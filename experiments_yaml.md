# Experiment YAML Reference

The experiment file is a YAML document with two top-level keys.
Only `experiments` is required.

```yaml
default:      ...   # shared inner, outer, and rules for all experiments
experiments:  ...   # required — list of experiment definitions
```

---

## Formatting model

Every assistant group is rendered in two nested layers:

```
outer.prefix + inner.prefix + <text> + inner.suffix
             + inner.separator
             + inner.prefix + <text> + inner.suffix
             + inner.separator
             + ...
             + inner.prefix + <text> + inner.suffix + outer.suffix
```

- **Inner** formats each individual message: wraps the message text with its
  own `prefix` and `suffix`, using `separator` to join consecutive messages
  within the same group. The separator is placed *between* messages — never
  after the last one.
- **Outer** wraps the entire assembled group content once, with its own
  `prefix` and `suffix`.

When a group contains a single message the two layers simply nest:
`outer.prefix + inner.prefix + <text> + inner.suffix + outer.suffix`.

For the `hf` outer type, the tokenizer's Jinja2 chat template takes the place
of the outer prefix/suffix. The inner-formatted content is passed as the turn
content and the template adds role headers, BOS/EOS tokens, etc.

---

## Substitution tags

`prefix` and `suffix` strings — for both `inner` and `outer` (custom type) —
support `{tag}` substitutions. For `outer`, the tags resolve to the **first**
message of the group.

| Tag | Value |
|---|---|
| `{name}` | Speaker name from the source data, or `"Assistant"` if absent |
| `{role}` | Message role: `"user"` or `"assistant"` |
| `{message_id}` | Integer position of the message in the original conversation |

Example — `prefix: "<{name}|{role}|{message_id}>\n"` on a message from Alice
at position 4 renders as `<Alice|assistant|4>\n`.

---

## `default`

An optional mapping that sets shared `inner`, `outer`, `rules`, and
`max_input_messages` for all experiments. Each sub-key is optional and follows
the same schema as the corresponding experiment-level key.

```yaml
default:
  inner:
    prefix: "{name}: "
    suffix: ""
    separator: "\n"
  outer:
    type: hf
    force_full_turn: false
  max_input_messages: 200
  rules:
    - match: "*"
      mode: group
```

### `default.inner`

Inner formatter used by any experiment that does not define its own `inner`.
Same fields as [`inner`](#inner) inside an experiment.

### `default.outer`

Outer formatter used by any experiment that does not define its own `outer`.
Same fields as [`outer`](#outer) inside an experiment (`type: hf` or
`type: custom`).

### `default.rules`

Rules prepended to every experiment's rule list before that experiment's own
rules are appended. Same fields as [`rules`](#rules) entries, including `inner`
and `outer` on individual rules.

When an experiment defines a rule with the same `match` pattern as a default
rule, the **experiment's rule replaces the default** for that pattern. Defaults
with unmatched patterns are kept in their original position.

---

### `max_input_messages`

Optional positive integer. Truncates the rendered conversation to the last N
visible messages up to and including the target assistant message. Omit it to
use the full visible history.

This can be set under `default:` and overridden per experiment:

```yaml
default:
  max_input_messages: 200

experiments:
  - name: short_context
    max_input_messages: 40
```

---

## `experiments`

A list of experiment definitions. Each produces one PPL score in the output.

```yaml
experiments:
  - name: my_experiment
    inner: ...
    outer: ...
    rules: []
```

### `name`

**Required.** String identifier used in output filenames and the results CSV.
Must be non-empty and unique within the file.

---

### `inner`

Controls how each individual message is rendered to text within a group.
Omit to inherit `default.inner`; if no default is set the built-in default
(`prefix: "{name}: "`, `separator: "\n"`) is used.

| Key | Type | Default | Description |
|---|---|---|---|
| `prefix` | string | `"{name}: "` | Prepended to each message's text. Supports `{name}`, `{role}`, `{message_id}`. |
| `suffix` | string | `""` | Appended to each message's text. Same substitutions apply. |
| `separator` | string | `"\n"` | Inserted between consecutive messages in the same group. Not added after the last message. |

```yaml
inner:
  prefix: "<{name}>\n"
  suffix: "\n</{name}>"
  separator: "\n"
```

---

### `outer`

Controls how a fully assembled group is wrapped into a conversation turn.
Omit to inherit `default.outer`; if no default is set the HF chat template
is used.

Two types are available at the experiment and `default` scope:

#### `type: hf` (default when `outer` is omitted)

Passes the inner-formatted group content to the HuggingFace tokenizer's
Jinja2 chat template. The tokenizer is supplied via the `--tokenizer` CLI
argument.

| Key | Type | Default | Description |
|---|---|---|---|
| `type` | string | `"hf"` | Can be omitted when `outer` is present. |
| `force_full_turn` | bool | `false` | Render each HF message individually and concatenate, stripping duplicate BOS tokens. Use when the template does not handle multi-message assistant turns correctly. |

```yaml
outer:
  type: hf
  force_full_turn: false
```

#### `type: custom`

Wraps the group content with explicit prefix/suffix strings. No tokenizer is
involved; the result is plain string concatenation.

| Key | Type | Default | Description |
|---|---|---|---|
| `type` | string | | Must be `"custom"`. |
| `prefix` | string | `""` | Prepended to the assembled group content. Supports `{name}`, `{role}`, `{message_id}` of the first message in the group. |
| `suffix` | string | `""` | Appended to the assembled group content. Same substitutions apply. |
| `separator` | string | `""` | Inserted between consecutive rendered turns in the output batch. |

```yaml
outer:
  type: custom
  prefix: "<|im_start|>assistant\n"
  suffix: "<|im_end|>"
  separator: ""
```

> **Per-rule outer** must use `type: custom`. `type: hf` requires the
> tokenizer and is only available at the experiment and `default` scope.
> The `type` key defaults to `"custom"` inside a rule and can be omitted.

---

### `rules`

A list of rules controlling how assistant messages are grouped into turns.
Rules are evaluated in order for each message; the **last matching rule
wins**. Put general rules first and specific rules last.

When `default.rules` and per-experiment `rules` are both present they are
merged: any default rule whose `match` pattern also appears in the
experiment's rules is dropped; the experiment's rules are appended after the
surviving defaults.

If no rules are defined at any level, a single implicit
`{ match: "*", mode: group }` rule is used.

#### Rule fields

| Key | Type | Default | Description |
|---|---|---|---|
| `match` | string or mapping | `"*"` | Who this rule applies to. See [`match`](#match) below. |
| `mode` | string | `"group"` | `"group"` — append the message to the current open group. `"break"` — split around this message (see `before` / `after`). |
| `before` | bool | `false`* | *(break only)* Flush the current group before this message. |
| `after` | bool | `false`* | *(break only)* Flush the current group after this message. |
| `max_messages_per_group` | positive integer | — | Flush the current assistant group once it reaches this many messages. |
| `include_in_ppl` | bool | `false` | Score matching pre-target messages as part of the PPL measurement. See [`include_in_ppl`](#include_in_ppl-1). |
| `inner` | mapping | — | Per-rule inner formatter overriding the experiment default for matched messages. Same fields as experiment-level [`inner`](#inner). |
| `outer` | mapping | — | Per-rule outer formatter for the turn containing matched messages. Must be `type: custom` (default; `type` may be omitted). Same fields as [`type: custom`](#type-custom). |
| `inject_before` | list | `[]` | Synthetic turns inserted immediately before the group containing the matched message. See [`inject_before`](#inject_before). |

#### `match`

Two forms are accepted:

**String shorthand** — matches against the speaker name only. `*` is a
catch-all; any other value is a case-sensitive glob pattern (`fnmatchcase`).

```yaml
match: "*"          # any speaker
match: "Alice"      # exact name
match: "Narra*"     # glob prefix
```

**Mapping form** — both fields are optional; omitting a field means "any value
for that field".

```yaml
match:
  name: "Alice"       # glob pattern against speaker name (default: "*")
  role: assistant     # exact role string (default: any role)
  index: 0            # optional block ordinal among matched blocks
  offset: 0           # optional message offset used with count
  from: start         # optional; "start" or "end"
  count: 10           # optional number of matching messages to select
```

A rule with only `role` set matches every message of that role regardless of
name. A rule with only `name` set matches that name regardless of role.

`index` limits the entire rule to one contiguous block matched by `name` and
`role`. It is counted among matching blocks, not by absolute source message
position. This lets `index: 0` select the first Narration block even if that
block starts at message 10, and because it selects the rule itself, the selected
block can use different `inner`, `outer`, grouping, or PPL settings.

```yaml
match:
  name: Narration
  index: 0
  from: end   # selects the last Narration block
```

`count` selects a range of individual matching assistant messages instead of a
single matching block. `offset` is optional and defaults to `0`. With
`from: end`, `offset` skips that many matching messages from the end and
`count` is how many messages to take before that offset. This is useful for
scoring the last N messages from one speaker:

```yaml
match:
  name: Narration
  from: end
  count: 10   # selects the last 10 Narration messages
```

To skip the latest matching message and score the 10 before it:

```yaml
match:
  name: Narration
  from: end
  offset: 1
  count: 10
```

Two rules are considered to conflict (for `default.rules` override purposes)
only when their full match specs are identical: `name`, `role`, `index`,
`offset`, `from`, and `count`.

#### `mode: break` — flush timing

When neither `before` nor `after` is specified both default to `true`,
isolating the matched message in its own turn.

`*` If one of `before` / `after` is explicitly set, the omitted field behaves
as `false`. If both are omitted, both behave as `true`.

| `before` | `after` | Effect |
|---|---|---|
| (neither set) | (neither set) | Both default to `true` — matched message is isolated in its own turn |
| `true` | `false` | Flush before; matched message opens a new group that may keep accumulating |
| `false` | `true` | Matched message closes the current group; next message starts fresh |
| `true` | `true` | Matched message is isolated in its own turn (explicit form of the default) |

#### `max_messages_per_group`

Use this on the rule that defines the group shape. It limits the number of
assistant messages that can accumulate in the current group before the group
is flushed into its own turn.

```yaml
rules:
  - match: "*"
    mode: group
    max_messages_per_group: 12
```

#### `include_in_ppl`

By default PPL is measured only on the last assistant message (the scoring
target). When `include_in_ppl: true` is set on a rule, assistant messages in
matching groups that appear **before** the target are also scored. Each message
is isolated as its own scoring span, so later messages in the same group are
not accidentally included in the first message's target span. All logprobs are
accumulated and a single combined PPL is reported.

#### Per-rule `inner`

Overrides the experiment default inner formatter for every message matched by
this rule. Other messages in the same group keep their own inner formatter
(from another rule or the experiment default). The per-rule inner is assigned
to the matched message when the group is built, so it persists for that
message regardless of later rules.

#### Per-rule `outer`

Sets the outer formatter for the turn containing matched messages. Must be
`type: custom`; `type: hf` is not available at rule scope. Only the first
non-null outer formatter encountered while accumulating a group is used —
once set it cannot be changed by a later rule within the same group.

#### `inject_before`

Inserts synthetic turns into the rendered conversation immediately before the
group that contains the matched message. Each entry has two required keys:

| Key | Description |
|---|---|
| `role` | Passed as-is to the HF chat template (e.g. `"system"`, `"user"`, `"assistant"`). Any string is accepted; role-validation errors come from the template itself. |
| `content` | Non-empty string — the turn content. |

```yaml
inject_before:
  - role: system
    content: "The next assistant turn contains a narration passage."
```

---

## Precedence

The first level that provides a value wins:

```
rule  >  experiment  >  default  >  built-in
```

| Setting | Rule | Experiment | `default` | Built-in |
|---|---|---|---|---|
| `inner` | ✓ per matched message | ✓ `inner:` | ✓ `default.inner:` | `prefix: "{name}: "`, `separator: "\n"` |
| `outer` | ✓ `custom` only | ✓ `hf` or `custom` | ✓ `default.outer:` | HF chat template |
| `rules` | — | ✓ merged with defaults | ✓ `default.rules:` | `[{ match: "*", mode: group }]` |

---

## Full example

```yaml
default:
  inner:
    prefix: "{name}: "
    separator: "\n"
  outer:
    type: hf
    force_full_turn: false
  rules:
    - match: "*"
      mode: group
    - match: "Narration"
      mode: break
      before: true
      after: true
      inner:
        prefix: ""
        suffix: ""
      outer:
        prefix: "[Narration]\n"
        suffix: "\n[/Narration]"
      inject_before:
        - role: system
          content: "The following is a narration passage."

experiments:
  # Inherits all defaults — no overrides
  - name: baseline

  # Override inner for all messages in this experiment
  - name: tagged_speakers
    inner:
      prefix: "<{name}>\n"
      suffix: "\n</{name}>"

  # Replace the default Narration:break rule with Narration:group,
  # and score all Narration groups in the PPL alongside the target
  - name: narration_grouped_in_ppl
    rules:
      - match: "Narration"
        mode: group
        include_in_ppl: true

  # Bypass the HF template entirely for assistant turns
  - name: manual_chatml
    outer:
      type: custom
      prefix: "<|im_start|>assistant\n"
      suffix: "<|im_end|>\n"
    rules:
      - match: "*"
        mode: break
        max_messages_per_group: 1

  # Per-speaker formatting with custom XML tags and PPL scoring
  - name: alice_scored
    rules:
      - match: "Alice"
        mode: break
        include_in_ppl: true
        inner:
          prefix: ">> {name}: "
          suffix: " <<"
        outer:
          prefix: "<alice>\n"
          suffix: "\n</alice>"
        inject_before:
          - role: system
            content: "Alice speaks next."
```
