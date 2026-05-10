#!/usr/bin/env python3
from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:
    raise SystemExit("Missing dependency: PyYAML. Install with: python -m pip install pyyaml") from exc

try:
    from PyQt6.QtCore import QProcess, QProcessEnvironment, Qt
    from PyQt6.QtGui import QAction, QTextCursor
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QPlainTextEdit,
        QSizePolicy,
        QSpinBox,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit("Missing dependency: PyQt6. Install with: python -m pip install pyqt6") from exc

from ppl_tester.experiments import load_experiments
from ppl_tester.inputs import known_input_formats, load_input


def blank_document() -> dict[str, Any]:
    return {
        "default": {
            "outer": {"type": "hf", "force_full_turn": False},
            "rules": [{"match": "*", "mode": "group"}],
        },
        "experiments": [{"name": "new_experiment"}],
    }


class EscapedStringDumper(yaml.SafeDumper):
    pass


def _represent_string(dumper: yaml.SafeDumper, value: str) -> yaml.nodes.ScalarNode:
    style = '"' if any(ch in value for ch in "\n\r\t") else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


EscapedStringDumper.add_representer(str, _represent_string)


def dump_yaml(data: dict[str, Any]) -> str:
    return yaml.dump(data, Dumper=EscapedStringDumper, sort_keys=False, allow_unicode=True, width=1000)


def escape_text(text: Any) -> str:
    return str(text).replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def unescape_text(text: str) -> str:
    result: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char != "\\" or index + 1 >= len(text):
            result.append(char)
            index += 1
            continue
        nxt = text[index + 1]
        if nxt == "n":
            result.append("\n")
        elif nxt == "r":
            result.append("\r")
        elif nxt == "t":
            result.append("\t")
        elif nxt == "\\":
            result.append("\\")
        else:
            result.append("\\")
            result.append(nxt)
        index += 2
    return "".join(result)


def clean_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in mapping.items() if value not in (None, "", [], {})}


def ensure_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


class InnerBox(QGroupBox):
    def __init__(self, title: str, optional: bool = True) -> None:
        super().__init__(title)
        self.setCheckable(optional)
        if optional:
            self.setChecked(False)
        self.prefix = QLineEdit()
        self.suffix = QLineEdit()
        self.separator = QLineEdit()
        for edit in (self.prefix, self.suffix, self.separator):
            edit.textChanged.connect(self._changed)

        form = QFormLayout()
        form.addRow("Prefix", self.prefix)
        form.addRow("Suffix", self.suffix)
        form.addRow("Separator", self.separator)
        self.setLayout(form)
        if optional:
            self.toggled.connect(self._update_collapsed)
            self._update_collapsed(False)

    def _changed(self) -> None:
        if self.isCheckable() and not self.isChecked():
            self.setChecked(True)

    def _update_collapsed(self, checked: bool) -> None:
        if not self.isCheckable():
            checked = True
        for widget in (self.prefix, self.suffix, self.separator):
            label = self.layout().labelForField(widget)
            if label is not None:
                label.setVisible(checked)
            widget.setVisible(checked)

    def set_data(self, data: dict[str, Any] | None) -> None:
        checked = bool(data)
        for edit in (self.prefix, self.suffix, self.separator):
            edit.blockSignals(True)
        data = data or {}
        self.prefix.setText(escape_text(data.get("prefix", "")))
        self.suffix.setText(escape_text(data.get("suffix", "")))
        self.separator.setText(escape_text(data.get("separator", "")))
        for edit in (self.prefix, self.suffix, self.separator):
            edit.blockSignals(False)
        if self.isCheckable():
            self.setChecked(checked)
            self._update_collapsed(checked)

    def data(self) -> dict[str, Any] | None:
        if self.isCheckable() and not self.isChecked():
            return None
        return {
            "prefix": unescape_text(self.prefix.text()),
            "suffix": unescape_text(self.suffix.text()),
            "separator": unescape_text(self.separator.text()),
        }


class OuterBox(QGroupBox):
    def __init__(self, title: str, optional: bool = True, allow_hf: bool = True) -> None:
        super().__init__(title)
        self.allow_hf = allow_hf
        self.setCheckable(optional)
        if optional:
            self.setChecked(False)

        self.type_combo = QComboBox()
        if allow_hf:
            self.type_combo.addItems(["hf", "custom"])
        else:
            self.type_combo.addItems(["custom"])
        self.force_full_turn = QCheckBox("Force full HF turn")
        self.prefix = QLineEdit()
        self.suffix = QLineEdit()
        self.separator = QLineEdit()
        for edit in (self.prefix, self.suffix, self.separator):
            edit.textChanged.connect(self._changed)
        self.type_combo.currentTextChanged.connect(self._update_visibility)
        self.type_combo.currentTextChanged.connect(lambda _: self._changed())
        self.force_full_turn.stateChanged.connect(lambda _: self._changed())

        form = QFormLayout()
        form.addRow("Type", self.type_combo)
        form.addRow("", self.force_full_turn)
        form.addRow("Prefix", self.prefix)
        form.addRow("Suffix", self.suffix)
        form.addRow("Separator", self.separator)
        self.setLayout(form)
        if optional:
            self.toggled.connect(lambda _: self._update_visibility())
        self._update_visibility()

    def _changed(self) -> None:
        if self.isCheckable() and not self.isChecked():
            self.setChecked(True)

    def _update_visibility(self) -> None:
        checked = True if not self.isCheckable() else self.isChecked()
        is_hf = self.type_combo.currentText() == "hf"
        self.layout().labelForField(self.type_combo).setVisible(checked)
        self.type_combo.setVisible(checked)
        self.force_full_turn.setVisible(checked and self.allow_hf and is_hf)
        for label_index, widget in enumerate((self.prefix, self.suffix, self.separator), start=2):
            self.layout().labelForField(widget).setVisible(checked and not is_hf)
            widget.setVisible(checked and not is_hf)

    def set_data(self, data: dict[str, Any] | None) -> None:
        checked = bool(data)
        for widget in (self.type_combo, self.force_full_turn, self.prefix, self.suffix, self.separator):
            widget.blockSignals(True)
        data = data or {}
        fmt_type = str(data.get("type", "hf" if self.allow_hf else "custom")).lower()
        if fmt_type != "custom" and not self.allow_hf:
            fmt_type = "custom"
        self.type_combo.setCurrentText(fmt_type)
        self.force_full_turn.setChecked(bool(data.get("force_full_turn", False)))
        self.prefix.setText(escape_text(data.get("prefix", "")))
        self.suffix.setText(escape_text(data.get("suffix", "")))
        self.separator.setText(escape_text(data.get("separator", "")))
        for widget in (self.type_combo, self.force_full_turn, self.prefix, self.suffix, self.separator):
            widget.blockSignals(False)
        if self.isCheckable():
            self.setChecked(checked)
        self._update_visibility()

    def data(self) -> dict[str, Any] | None:
        if self.isCheckable() and not self.isChecked():
            return None
        fmt_type = self.type_combo.currentText()
        if fmt_type == "hf":
            data = {"type": "hf"}
            if self.force_full_turn.isChecked():
                data["force_full_turn"] = True
            return data
        return {
            "type": "custom",
            "prefix": unescape_text(self.prefix.text()),
            "suffix": unescape_text(self.suffix.text()),
            "separator": unescape_text(self.separator.text()),
        }


class RuleEditor(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.rules: list[dict[str, Any]] = []
        self.loading = False
        self.current_index = -1

        self.list_widget = QListWidget()
        self.list_widget.setFixedHeight(86)
        self.list_widget.currentRowChanged.connect(self._current_changed)

        add_btn = QPushButton("Add")
        dup_btn = QPushButton("Duplicate")
        del_btn = QPushButton("Delete")
        up_btn = QToolButton()
        up_btn.setText("Up")
        down_btn = QToolButton()
        down_btn.setText("Down")
        add_btn.clicked.connect(self.add_rule)
        dup_btn.clicked.connect(self.duplicate_rule)
        del_btn.clicked.connect(self.delete_rule)
        up_btn.clicked.connect(lambda: self.move_rule(-1))
        down_btn.clicked.connect(lambda: self.move_rule(1))

        button_row = QHBoxLayout()
        for button in (add_btn, dup_btn, del_btn, up_btn, down_btn):
            button_row.addWidget(button)

        selector = QGroupBox("Rules")
        selector.setMaximumHeight(138)
        selector_layout = QHBoxLayout(selector)
        selector_layout.addWidget(self.list_widget, 1)
        selector_layout.addLayout(button_row)

        self.match_name = QLineEdit()
        self.match_role = QLineEdit()
        self.match_index_enabled = QCheckBox("Limit to matching block")
        self.match_index = QSpinBox()
        self.match_index.setRange(0, 100000)
        self.match_from = QComboBox()
        self.match_from.addItems(["start", "end"])
        self.mode = QComboBox()
        self.mode.addItems(["group", "break"])
        self.before = QCheckBox("Flush before")
        self.after = QCheckBox("Flush after")
        self.include_in_ppl = QCheckBox("Include in PPL")
        self.max_enabled = QCheckBox("Max messages per group")
        self.max_messages = QSpinBox()
        self.max_messages.setRange(1, 100000)

        self.inner = InnerBox("Rule Inner Override")
        self.outer = OuterBox("Rule Outer Override", optional=True, allow_hf=False)
        self._connect_formatter_changes(self.inner)
        self._connect_formatter_changes(self.outer)

        self.inject_table = QTableWidget(0, 2)
        self.inject_table.setMaximumHeight(180)
        self.inject_table.setHorizontalHeaderLabels(["role", "content"])
        self.inject_table.horizontalHeader().setStretchLastSection(True)
        add_inject = QPushButton("Add injected turn")
        remove_inject = QPushButton("Remove injected turn")
        add_inject.clicked.connect(self.add_injected)
        remove_inject.clicked.connect(self.remove_injected)
        inject_buttons = QHBoxLayout()
        inject_buttons.addWidget(add_inject)
        inject_buttons.addWidget(remove_inject)

        for widget in (
            self.match_name,
            self.match_role,
            self.match_index_enabled,
            self.match_index,
            self.match_from,
            self.mode,
            self.before,
            self.after,
            self.include_in_ppl,
            self.max_enabled,
            self.max_messages,
        ):
            if isinstance(widget, QLineEdit):
                widget.textChanged.connect(self.sync_current_from_form)
            elif isinstance(widget, QComboBox):
                widget.currentTextChanged.connect(self.sync_current_from_form)
            elif isinstance(widget, QSpinBox):
                widget.valueChanged.connect(self.sync_current_from_form)
            else:
                widget.stateChanged.connect(self.sync_current_from_form)
        self.inject_table.itemChanged.connect(self.sync_current_from_form)

        match_form = QFormLayout()
        match_form.addRow("Name glob", self.match_name)
        match_form.addRow("Role", self.match_role)
        match_form.addRow("", self.match_index_enabled)
        match_form.addRow("Block index", self.match_index)
        match_form.addRow("From", self.match_from)
        match_group = QGroupBox("Match")
        match_group.setLayout(match_form)

        behavior_form = QFormLayout()
        behavior_form.addRow("Mode", self.mode)
        behavior_form.addRow("", self.before)
        behavior_form.addRow("", self.after)
        behavior_form.addRow("", self.include_in_ppl)
        behavior_form.addRow("", self.max_enabled)
        behavior_form.addRow("Max", self.max_messages)
        behavior_group = QGroupBox("Behavior")
        behavior_group.setLayout(behavior_form)

        inject_group = QGroupBox("Inject Before")
        inject_layout = QVBoxLayout(inject_group)
        inject_layout.addWidget(self.inject_table)
        inject_layout.addLayout(inject_buttons)

        core_tab = QWidget()
        core_layout = QHBoxLayout(core_tab)
        core_layout.addWidget(match_group)
        core_layout.addWidget(behavior_group)
        core_layout.addStretch()

        formatting_tab = QWidget()
        formatting_layout = QHBoxLayout(formatting_tab)
        formatting_layout.addWidget(self.inner)
        formatting_layout.addWidget(self.outer)

        inject_tab = QWidget()
        inject_tab_layout = QVBoxLayout(inject_tab)
        inject_tab_layout.addWidget(inject_group)

        rule_tabs = QTabWidget()
        rule_tabs.addTab(core_tab, "Core")
        rule_tabs.addTab(formatting_tab, "Formatting")
        rule_tabs.addTab(inject_tab, "Inject")

        self.editor_panel = QWidget()
        right_layout = QVBoxLayout(self.editor_panel)
        right_layout.addWidget(rule_tabs)

        layout = QVBoxLayout(self)
        layout.addWidget(selector)
        layout.addWidget(self.editor_panel, 1)

    def set_rules(self, rules: list[Any] | None) -> None:
        self.loading = True
        self.current_index = -1
        self.rules = [copy.deepcopy(rule) for rule in ensure_list(rules) if isinstance(rule, dict)]
        self.list_widget.blockSignals(True)
        self.refresh_list()
        next_row = 0 if self.rules else -1
        self.list_widget.setCurrentRow(next_row)
        self.list_widget.blockSignals(False)
        self.loading = False
        self.current_index = next_row
        self.load_rule(next_row)

    def _connect_formatter_changes(self, box: QGroupBox) -> None:
        box.toggled.connect(lambda _: self.sync_current_from_form())
        for line in box.findChildren(QLineEdit):
            line.textChanged.connect(self.sync_current_from_form)
        for combo in box.findChildren(QComboBox):
            combo.currentTextChanged.connect(self.sync_current_from_form)
        for checkbox in box.findChildren(QCheckBox):
            checkbox.stateChanged.connect(self.sync_current_from_form)

    def data(self) -> list[dict[str, Any]]:
        self.sync_current_from_form()
        return [copy.deepcopy(rule) for rule in self.rules]

    def add_rule(self) -> None:
        self.sync_current_from_form()
        self.rules.append({"match": "*", "mode": "group"})
        self.refresh_list()
        self.list_widget.setCurrentRow(len(self.rules) - 1)

    def duplicate_rule(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        self.sync_current_from_form()
        self.rules.insert(row + 1, copy.deepcopy(self.rules[row]))
        self.refresh_list()
        self.list_widget.setCurrentRow(row + 1)

    def delete_rule(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        del self.rules[row]
        self.refresh_list()
        self.list_widget.setCurrentRow(min(row, len(self.rules) - 1))

    def move_rule(self, direction: int) -> None:
        row = self.list_widget.currentRow()
        new_row = row + direction
        if row < 0 or new_row < 0 or new_row >= len(self.rules):
            return
        self.sync_current_from_form()
        self.rules[row], self.rules[new_row] = self.rules[new_row], self.rules[row]
        self.refresh_list()
        self.list_widget.setCurrentRow(new_row)

    def refresh_list(self) -> None:
        self.list_widget.clear()
        for index, rule in enumerate(self.rules, start=1):
            self.list_widget.addItem(QListWidgetItem(f"{index}. {self.rule_label(rule)}"))

    def rule_label(self, rule: dict[str, Any]) -> str:
        match = rule.get("match", "*")
        if isinstance(match, dict):
            name = match.get("name", "*")
            role = match.get("role")
            ordinal = ""
            if "index" in match:
                ordinal = f" [{match.get('from', 'start')} {match['index']}]"
            match_text = f"{name}{':' + role if role else ''}{ordinal}"
        else:
            match_text = str(match)
        return f"{match_text} -> {rule.get('mode', 'group')}"

    def _current_changed(self, row: int) -> None:
        if self.current_index >= 0 and self.current_index < len(self.rules):
            self.sync_current_from_form()
        self.current_index = row
        self.load_rule(row)

    def load_rule(self, row: int) -> None:
        self.loading = True
        enabled = 0 <= row < len(self.rules)
        self.editor_panel.setEnabled(enabled)
        if not enabled:
            self.loading = False
            return

        rule = self.rules[row]
        match = rule.get("match", "*")
        if isinstance(match, dict):
            self.match_name.setText(str(match.get("name", "*")))
            self.match_role.setText(str(match.get("role", "")))
            has_index = "index" in match
            self.match_index_enabled.setChecked(has_index)
            self.match_index.setValue(int(match.get("index", 0) or 0))
            self.match_from.setCurrentText(str(match.get("from", "start")))
        else:
            self.match_name.setText(str(match))
            self.match_role.setText("")
            self.match_index_enabled.setChecked(False)
            self.match_index.setValue(0)
            self.match_from.setCurrentText("start")

        self.mode.setCurrentText(str(rule.get("mode", "group")))
        self.before.setChecked(bool(rule.get("before", False)))
        self.after.setChecked(bool(rule.get("after", False)))
        self.include_in_ppl.setChecked(bool(rule.get("include_in_ppl", False)))
        self.max_enabled.setChecked("max_messages_per_group" in rule)
        self.max_messages.setValue(int(rule.get("max_messages_per_group", 1) or 1))
        self.inner.set_data(rule.get("inner") if isinstance(rule.get("inner"), dict) else None)
        self.outer.set_data(rule.get("outer") if isinstance(rule.get("outer"), dict) else None)
        self.set_injected(rule.get("inject_before"))
        self.loading = False
        self._update_index_widgets()

    def sync_current_from_form(self) -> None:
        if self.loading or self.current_index < 0 or self.current_index >= len(self.rules):
            return
        self._update_index_widgets()
        rule: dict[str, Any] = {}
        match_name = self.match_name.text().strip() or "*"
        match_role = self.match_role.text().strip()
        if match_role or self.match_index_enabled.isChecked():
            match: dict[str, Any] = {"name": match_name}
            if match_role:
                match["role"] = match_role
            if self.match_index_enabled.isChecked():
                match["index"] = self.match_index.value()
                match["from"] = self.match_from.currentText()
            rule["match"] = match
        else:
            rule["match"] = match_name
        rule["mode"] = self.mode.currentText()
        if self.before.isChecked():
            rule["before"] = True
        if self.after.isChecked():
            rule["after"] = True
        if self.include_in_ppl.isChecked():
            rule["include_in_ppl"] = True
        if self.max_enabled.isChecked():
            rule["max_messages_per_group"] = self.max_messages.value()
        inner = self.inner.data()
        if inner is not None:
            rule["inner"] = inner
        outer = self.outer.data()
        if outer is not None:
            rule["outer"] = outer
        injected = self.injected_data()
        if injected:
            rule["inject_before"] = injected
        self.rules[self.current_index] = rule
        item = self.list_widget.item(self.current_index)
        if item is not None:
            item.setText(f"{self.current_index + 1}. {self.rule_label(rule)}")

    def _update_index_widgets(self) -> None:
        enabled = self.match_index_enabled.isChecked()
        self.match_index.setEnabled(enabled)
        self.match_from.setEnabled(enabled)

    def set_injected(self, data: Any) -> None:
        self.inject_table.blockSignals(True)
        self.inject_table.setRowCount(0)
        for item in ensure_list(data):
            if not isinstance(item, dict):
                continue
            row = self.inject_table.rowCount()
            self.inject_table.insertRow(row)
            self.inject_table.setItem(row, 0, QTableWidgetItem(str(item.get("role", ""))))
            self.inject_table.setItem(row, 1, QTableWidgetItem(escape_text(item.get("content", ""))))
        self.inject_table.blockSignals(False)

    def injected_data(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for row in range(self.inject_table.rowCount()):
            role_item = self.inject_table.item(row, 0)
            content_item = self.inject_table.item(row, 1)
            role = role_item.text().strip() if role_item else ""
            content = unescape_text(content_item.text()) if content_item else ""
            if role and content:
                items.append({"role": role, "content": content})
        return items

    def add_injected(self) -> None:
        row = self.inject_table.rowCount()
        self.inject_table.insertRow(row)
        self.inject_table.setItem(row, 0, QTableWidgetItem("system"))
        self.inject_table.setItem(row, 1, QTableWidgetItem(""))
        self.sync_current_from_form()

    def remove_injected(self) -> None:
        row = self.inject_table.currentRow()
        if row >= 0:
            self.inject_table.removeRow(row)
            self.sync_current_from_form()


class DefaultsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.inner = InnerBox("Default Inner")
        self.outer = OuterBox("Default Outer")
        self.rules = RuleEditor()
        self.max_input_enabled = QCheckBox("Limit input messages")
        self.max_input_messages = QSpinBox()
        self.max_input_messages.setRange(1, 100000)
        self.max_input_enabled.stateChanged.connect(self._update_max_input)
        self._update_max_input()

        tabs = QTabWidget()
        fmt = QWidget()
        fmt_layout = QVBoxLayout(fmt)
        format_boxes = QWidget()
        format_boxes_layout = QHBoxLayout(format_boxes)
        format_boxes_layout.setContentsMargins(0, 0, 0, 0)
        format_boxes_layout.addWidget(self.inner)
        format_boxes_layout.addWidget(self.outer)
        limits_form = QFormLayout()
        limits_form.addRow("", self.max_input_enabled)
        limits_form.addRow("Max input messages", self.max_input_messages)
        limits_group = QGroupBox("Input")
        limits_group.setLayout(limits_form)
        limits_row = QWidget()
        limits_row_layout = QHBoxLayout(limits_row)
        limits_row_layout.setContentsMargins(0, 0, 0, 0)
        limits_row_layout.addWidget(limits_group)
        limits_row_layout.addStretch()
        fmt_layout.addWidget(format_boxes)
        fmt_layout.addWidget(limits_row)
        fmt_layout.addStretch()
        tabs.addTab(fmt, "Formatting")
        tabs.addTab(self.rules, "Rules")
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)

    def _update_max_input(self) -> None:
        self.max_input_messages.setEnabled(self.max_input_enabled.isChecked())

    def set_data(self, data: dict[str, Any] | None) -> None:
        data = data or {}
        self.inner.set_data(data.get("inner") if isinstance(data.get("inner"), dict) else None)
        self.outer.set_data(data.get("outer") if isinstance(data.get("outer"), dict) else None)
        self.max_input_enabled.setChecked("max_input_messages" in data)
        self.max_input_messages.setValue(int(data.get("max_input_messages", 1) or 1))
        self._update_max_input()
        self.rules.set_rules(data.get("rules"))

    def data(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        inner = self.inner.data()
        outer = self.outer.data()
        rules = self.rules.data()
        if inner is not None:
            data["inner"] = inner
        if outer is not None:
            data["outer"] = outer
        if self.max_input_enabled.isChecked():
            data["max_input_messages"] = self.max_input_messages.value()
        if rules:
            data["rules"] = rules
        return data


class ExperimentsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.experiments: list[dict[str, Any]] = []
        self.current_index = -1
        self.loading = False

        self.list_widget = QListWidget()
        self.list_widget.setFixedHeight(86)
        self.list_widget.currentRowChanged.connect(self._current_changed)
        add_btn = QPushButton("Add")
        dup_btn = QPushButton("Duplicate")
        del_btn = QPushButton("Delete")
        up_btn = QToolButton()
        up_btn.setText("Up")
        down_btn = QToolButton()
        down_btn.setText("Down")
        add_btn.clicked.connect(self.add_experiment)
        dup_btn.clicked.connect(self.duplicate_experiment)
        del_btn.clicked.connect(self.delete_experiment)
        up_btn.clicked.connect(lambda: self.move_experiment(-1))
        down_btn.clicked.connect(lambda: self.move_experiment(1))
        button_row = QHBoxLayout()
        for button in (add_btn, dup_btn, del_btn, up_btn, down_btn):
            button_row.addWidget(button)

        selector = QGroupBox("Experiments")
        selector.setMaximumHeight(138)
        selector_layout = QHBoxLayout(selector)
        selector_layout.addWidget(self.list_widget, 1)
        selector_layout.addLayout(button_row)

        self.name = QLineEdit()
        self.name.textChanged.connect(self.sync_current_from_form)
        self.max_input_enabled = QCheckBox("Limit input messages")
        self.max_input_messages = QSpinBox()
        self.max_input_messages.setRange(1, 100000)
        self.max_input_enabled.stateChanged.connect(self.sync_current_from_form)
        self.max_input_enabled.stateChanged.connect(self._update_max_input)
        self.max_input_messages.valueChanged.connect(self.sync_current_from_form)
        self.inner = InnerBox("Experiment Inner")
        self.outer = OuterBox("Experiment Outer")
        self.rules = RuleEditor()
        self._connect_formatter_changes(self.inner)
        self._connect_formatter_changes(self.outer)

        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("", self.max_input_enabled)
        form.addRow("Max input messages", self.max_input_messages)
        name_group = QGroupBox("Experiment")
        name_group.setLayout(form)

        tabs = QTabWidget()
        fmt = QWidget()
        fmt_layout = QVBoxLayout(fmt)
        fmt_layout.addWidget(name_group)
        format_boxes = QWidget()
        format_boxes_layout = QHBoxLayout(format_boxes)
        format_boxes_layout.setContentsMargins(0, 0, 0, 0)
        format_boxes_layout.addWidget(self.inner)
        format_boxes_layout.addWidget(self.outer)
        fmt_layout.addWidget(format_boxes)
        fmt_layout.addStretch()
        tabs.addTab(fmt, "Formatting")
        tabs.addTab(self.rules, "Rules")

        layout = QVBoxLayout(self)
        layout.addWidget(selector)
        layout.addWidget(tabs, 1)

    def set_data(self, experiments: list[Any] | None) -> None:
        self.loading = True
        self.current_index = -1
        self.experiments = [
            copy.deepcopy(item) for item in ensure_list(experiments) if isinstance(item, dict)
        ]
        self.list_widget.blockSignals(True)
        self.refresh_list()
        next_row = 0 if self.experiments else -1
        self.list_widget.setCurrentRow(next_row)
        self.list_widget.blockSignals(False)
        self.loading = False
        self.current_index = next_row
        self.load_experiment(next_row)

    def _connect_formatter_changes(self, box: QGroupBox) -> None:
        box.toggled.connect(lambda _: self.sync_current_from_form())
        for line in box.findChildren(QLineEdit):
            line.textChanged.connect(self.sync_current_from_form)
        for combo in box.findChildren(QComboBox):
            combo.currentTextChanged.connect(self.sync_current_from_form)
        for checkbox in box.findChildren(QCheckBox):
            checkbox.stateChanged.connect(self.sync_current_from_form)

    def data(self) -> list[dict[str, Any]]:
        self.sync_current_from_form()
        return [copy.deepcopy(exp) for exp in self.experiments]

    def add_experiment(self) -> None:
        self.sync_current_from_form()
        self.experiments.append({"name": self.unique_name("experiment")})
        self.refresh_list()
        self.list_widget.setCurrentRow(len(self.experiments) - 1)

    def duplicate_experiment(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        self.sync_current_from_form()
        exp = copy.deepcopy(self.experiments[row])
        exp["name"] = self.unique_name(str(exp.get("name", "experiment")) + "_copy")
        self.experiments.insert(row + 1, exp)
        self.refresh_list()
        self.list_widget.setCurrentRow(row + 1)

    def delete_experiment(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        del self.experiments[row]
        self.refresh_list()
        self.list_widget.setCurrentRow(min(row, len(self.experiments) - 1))

    def move_experiment(self, direction: int) -> None:
        row = self.list_widget.currentRow()
        new_row = row + direction
        if row < 0 or new_row < 0 or new_row >= len(self.experiments):
            return
        self.sync_current_from_form()
        self.experiments[row], self.experiments[new_row] = self.experiments[new_row], self.experiments[row]
        self.refresh_list()
        self.list_widget.setCurrentRow(new_row)

    def unique_name(self, base: str) -> str:
        names = {str(exp.get("name", "")) for exp in self.experiments}
        candidate = base
        counter = 2
        while candidate in names:
            candidate = f"{base}_{counter}"
            counter += 1
        return candidate

    def refresh_list(self) -> None:
        self.list_widget.clear()
        for exp in self.experiments:
            self.list_widget.addItem(QListWidgetItem(str(exp.get("name", "<unnamed>"))))

    def _current_changed(self, row: int) -> None:
        if self.current_index >= 0 and self.current_index < len(self.experiments):
            self.sync_current_from_form()
        self.current_index = row
        self.load_experiment(row)

    def load_experiment(self, row: int) -> None:
        self.loading = True
        enabled = 0 <= row < len(self.experiments)
        for widget in (self.name, self.max_input_enabled, self.max_input_messages, self.inner, self.outer, self.rules):
            widget.setEnabled(enabled)
        if not enabled:
            self.loading = False
            return
        exp = self.experiments[row]
        self.name.setText(str(exp.get("name", "")))
        self.max_input_enabled.setChecked("max_input_messages" in exp)
        self.max_input_messages.setValue(int(exp.get("max_input_messages", 1) or 1))
        self.inner.set_data(exp.get("inner") if isinstance(exp.get("inner"), dict) else None)
        self.outer.set_data(exp.get("outer") if isinstance(exp.get("outer"), dict) else None)
        self.rules.set_rules(exp.get("rules"))
        self.loading = False
        self._update_max_input()

    def sync_current_from_form(self) -> None:
        if self.loading or self.current_index < 0 or self.current_index >= len(self.experiments):
            return
        exp: dict[str, Any] = {"name": self.name.text().strip()}
        inner = self.inner.data()
        outer = self.outer.data()
        rules = self.rules.data()
        if inner is not None:
            exp["inner"] = inner
        if outer is not None:
            exp["outer"] = outer
        if self.max_input_enabled.isChecked():
            exp["max_input_messages"] = self.max_input_messages.value()
        if rules:
            exp["rules"] = rules
        self.experiments[self.current_index] = exp
        item = self.list_widget.item(self.current_index)
        if item is not None:
            item.setText(exp["name"] or "<unnamed>")

    def _update_max_input(self) -> None:
        self.max_input_messages.setEnabled(
            self.max_input_enabled.isEnabled() and self.max_input_enabled.isChecked()
        )


class RunPage(QWidget):
    def __init__(self, editor: "MainWindow") -> None:
        super().__init__()
        self.editor = editor
        self.process: QProcess | None = None
        self.temp_experiment_path: Path | None = None
        self.log_lines: list[str] = [""]
        self.log_row = 0
        self.log_col = 0

        self.input_path = QLineEdit()
        self.input_port = QSpinBox()
        self.input_port.setRange(0, 65535)
        self.input_port.setSpecialValueText("File input")
        self.input_format = QComboBox()
        self.input_format.addItem("Auto-detect", None)
        for format_name in known_input_formats():
            self.input_format.addItem(format_name, format_name)
        self.input_detected = QLabel("")
        self.tokenizer = QLineEdit()
        self.server = QLineEdit("http://127.0.0.1:8080")
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.out_dir = QLineEdit()
        self.experiments_path = QLineEdit()
        self.experiments_path.setReadOnly(True)
        self.score_target_suffix = QCheckBox("Score target suffix")

        form = QFormLayout()
        form.addRow("Input", self._path_row(self.input_path, "File", self.choose_input))
        form.addRow("Input format", self.input_format)
        form.addRow("Detected format", self.input_detected)
        form.addRow("Input port", self.input_port)
        form.addRow("Tokenizer", self._path_row(self.tokenizer, "Folder", self.choose_tokenizer))
        form.addRow("API server", self.server)
        form.addRow("API key", self.api_key)
        form.addRow("Output folder", self._path_row(self.out_dir, "Folder", self.choose_output))
        form.addRow("Experiment YAML", self._path_row(self.experiments_path, "File", self.choose_experiments))
        form.addRow("", self.score_target_suffix)

        run_group = QGroupBox("Launch")
        run_group.setLayout(form)

        self.run_btn = QPushButton("Run experiments")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.run_experiments)
        self.stop_btn.clicked.connect(self.stop_experiments)

        button_row = QHBoxLayout()
        button_row.addWidget(self.run_btn)
        button_row.addWidget(self.stop_btn)
        button_row.addStretch()

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.addWidget(run_group)
        layout.addLayout(button_row)
        layout.addWidget(self.log, 1)

    def refresh_experiments_path(self) -> None:
        if self.editor.path is not None:
            self.experiments_path.setText(str(self.editor.path))
        elif not self.experiments_path.text().strip():
            self.experiments_path.setText("<current unsaved document>")

    def _path_row(self, edit: QLineEdit, button_text: str, callback: Any) -> QWidget:
        button = QPushButton(button_text)
        button.clicked.connect(callback)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        return row

    def choose_input(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select input file",
            str(Path.cwd()),
            "Chat files (*.jsonl *.json);;All files (*)",
        )
        if filename:
            self.input_path.setText(filename)
            self._autodetect_input(filename)

    def _autodetect_input(self, filename: str) -> None:
        try:
            loaded = load_input(filename)
        except Exception as exc:
            self.input_detected.setText(f"Could not detect: {exc}")
            return
        self.input_detected.setText(f"{loaded.format_name} ({len(loaded.messages)} messages)")
        index = self.input_format.findData(loaded.format_name)
        if index >= 0:
            self.input_format.setCurrentIndex(index)

    def choose_tokenizer(self) -> None:
        dirname = QFileDialog.getExistingDirectory(self, "Select tokenizer folder", str(Path.cwd()))
        if dirname:
            self.tokenizer.setText(dirname)

    def choose_output(self) -> None:
        dirname = QFileDialog.getExistingDirectory(self, "Select output folder", str(Path.cwd()))
        if dirname:
            self.out_dir.setText(dirname)

    def choose_experiments(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select experiment YAML", str(Path.cwd()), "YAML files (*.yaml *.yml);;All files (*)"
        )
        if filename:
            self.experiments_path.setText(filename)

    def run_experiments(self) -> None:
        if self.process is not None:
            return

        input_path = self.input_path.text().strip()
        input_port = self.input_port.value()
        input_format = self.input_format.currentData()
        tokenizer = self.tokenizer.text().strip()
        server = self.server.text().strip()
        api_key = self.api_key.text().strip()
        out_dir = self.out_dir.text().strip()
        missing = [
            label
            for label, value in (
                ("input", input_path or input_port),
                ("tokenizer", tokenizer),
                ("server", server),
                ("output folder", out_dir),
            )
            if not value
        ]
        if missing:
            QMessageBox.warning(self, "Missing launch settings", "Set: " + ", ".join(missing))
            return
        if input_path and input_port:
            QMessageBox.warning(self, "Input conflict", "Use either an input file or an input port, not both.")
            return

        experiments_path = self._prepare_experiments_file()
        if experiments_path is None:
            return

        args = [
            "-u",
            "-m",
            "ppl_tester",
            "--tokenizer",
            tokenizer,
            "--server",
            server,
            "--out-dir",
            out_dir,
            "--experiments",
            str(experiments_path),
        ]
        if input_port:
            args.extend(["--input-port", str(input_port)])
        else:
            args.extend(["--input", input_path])
            if input_format:
                args.extend(["--input-format", str(input_format)])
        if self.score_target_suffix.isChecked():
            args.append("--score-target-suffix")
        if api_key:
            args.extend(["--api-key", api_key])

        self._clear_log()
        display_args = ["***" if index > 0 and args[index - 1] == "--api-key" else value for index, value in enumerate(args)]
        self._append_log("$ " + " ".join([sys.executable, *display_args]))
        self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(Path(__file__).resolve().parents[1]))
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._finished)
        self.process.start(sys.executable, args)
        if not self.process.waitForStarted(3000):
            QMessageBox.critical(self, "Could not start run", self.process.errorString())
            self.process.deleteLater()
            self.process = None
            self._remove_temp_file()
            return
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.editor.status.setText("Experiments running")

    def _prepare_experiments_file(self) -> Path | None:
        selected = self.experiments_path.text().strip()
        if self.editor.path is not None and selected in {"", str(self.editor.path)}:
            try:
                self.editor.validate_current_document(show_success=False)
            except Exception as exc:
                QMessageBox.warning(self, "Validation failed", str(exc))
                self.editor.status.setText("Validation failed")
                return None
            self.editor.save_file()
            return self.editor.path
        if selected and selected != "<current unsaved document>":
            path = Path(selected)
            try:
                load_experiments(path)
            except Exception as exc:
                QMessageBox.warning(self, "Validation failed", str(exc))
                self.editor.status.setText("Validation failed")
                return None
            return path

        try:
            self.editor.validate_current_document(show_success=False)
        except Exception as exc:
            QMessageBox.warning(self, "Validation failed", str(exc))
            self.editor.status.setText("Validation failed")
            return None
        try:
            fd, temp_name = tempfile.mkstemp(prefix="ppl_experiments_", suffix=".yaml")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(dump_yaml(self.editor.current_document()))
        except Exception as exc:
            QMessageBox.critical(self, "Could not prepare YAML", str(exc))
            return None
        self.temp_experiment_path = Path(temp_name)
        self.experiments_path.setText("<current unsaved document>")
        return self.temp_experiment_path

    def stop_experiments(self) -> None:
        if self.process is not None:
            self._append_log("\nStopping...")
            self.process.terminate()
            if not self.process.waitForFinished(3000):
                self.process.kill()

    def _read_stdout(self) -> None:
        if self.process is not None:
            self._append_log(bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace"))

    def _read_stderr(self) -> None:
        if self.process is not None:
            self._append_log(bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace"))

    def _finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        self._append_log(f"\nProcess finished with exit code {exit_code}.")
        self.editor.status.setText("Run finished" if exit_code == 0 else "Run failed")
        if self.process is not None:
            self.process.deleteLater()
        self.process = None
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._remove_temp_file()

    def _append_log(self, text: str) -> None:
        self._feed_terminal_text(text)
        self.log.setPlainText("\n".join(self.log_lines))
        self.log.moveCursor(QTextCursor.MoveOperation.End)

    def _clear_log(self) -> None:
        self.log_lines = [""]
        self.log_row = 0
        self.log_col = 0
        self.log.clear()

    def _feed_terminal_text(self, text: str) -> None:
        index = 0
        while index < len(text):
            char = text[index]
            if char == "\x1b":
                index = self._handle_ansi(text, index)
                continue
            if char == "\r":
                self.log_col = 0
                index += 1
                continue
            if char == "\n":
                self.log_row += 1
                self.log_col = 0
                self._ensure_log_row()
                index += 1
                continue
            if char == "\b":
                self.log_col = max(0, self.log_col - 1)
                index += 1
                continue
            self._write_log_char(char)
            index += 1

    def _handle_ansi(self, text: str, start: int) -> int:
        if start + 1 >= len(text) or text[start + 1] != "[":
            return start + 1
        end = start + 2
        while end < len(text) and not ("@" <= text[end] <= "~"):
            end += 1
        if end >= len(text):
            return len(text)

        params = text[start + 2:end]
        command = text[end]
        amount = self._ansi_amount(params)
        if command == "A":
            self.log_row = max(0, self.log_row - amount)
            self.log_col = min(self.log_col, len(self.log_lines[self.log_row]))
        elif command == "B":
            self.log_row += amount
            self._ensure_log_row()
            self.log_col = min(self.log_col, len(self.log_lines[self.log_row]))
        elif command == "G":
            self.log_col = max(0, amount - 1)
        elif command == "K":
            self._erase_log_line(params)
        return end + 1

    def _ansi_amount(self, params: str) -> int:
        first = params.split(";", 1)[0].strip("?")
        if not first:
            return 1
        try:
            return max(1, int(first))
        except ValueError:
            return 1

    def _erase_log_line(self, params: str) -> None:
        mode = params or "0"
        line = self.log_lines[self.log_row]
        if mode == "1":
            self.log_lines[self.log_row] = " " * min(self.log_col, len(line)) + line[self.log_col:]
        elif mode == "2":
            self.log_lines[self.log_row] = ""
            self.log_col = 0
        else:
            self.log_lines[self.log_row] = line[:self.log_col]

    def _write_log_char(self, char: str) -> None:
        self._ensure_log_row()
        line = self.log_lines[self.log_row]
        if self.log_col > len(line):
            line += " " * (self.log_col - len(line))
        if self.log_col == len(line):
            line += char
        else:
            line = line[:self.log_col] + char + line[self.log_col + 1:]
        self.log_lines[self.log_row] = line
        self.log_col += 1

    def _ensure_log_row(self) -> None:
        while self.log_row >= len(self.log_lines):
            self.log_lines.append("")

    def _remove_temp_file(self) -> None:
        if self.temp_experiment_path is not None:
            self.temp_experiment_path.unlink(missing_ok=True)
            self.temp_experiment_path = None


class MainWindow(QMainWindow):
    def __init__(self, path: Path | None = None) -> None:
        super().__init__()
        self.path: Path | None = None
        self.setWindowTitle("PPL Experiment YAML Editor")
        self.resize(1100, 680)

        self.defaults_page = DefaultsPage()
        self.experiments_page = ExperimentsPage()
        self.yaml_preview = QPlainTextEdit()
        self.yaml_preview.setReadOnly(True)
        self.run_page = RunPage(self)
        self.status = QLabel()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.defaults_page, "Defaults")
        self.tabs.addTab(self.experiments_page, "Experiments")
        self.tabs.addTab(self.run_page, "Run")
        self.tabs.addTab(self.yaml_preview, "YAML Preview")
        self.tabs.currentChanged.connect(self.refresh_preview)
        self.setCentralWidget(self.tabs)
        self.statusBar().addPermanentWidget(self.status)

        self._build_menus()
        if path is not None:
            self.load_file(path)
        else:
            self.set_document(blank_document())

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        new_action = QAction("&New", self)
        open_action = QAction("&Open...", self)
        save_action = QAction("&Save", self)
        save_as_action = QAction("Save &As...", self)
        validate_action = QAction("&Validate", self)
        quit_action = QAction("&Quit", self)
        new_action.triggered.connect(self.new_document)
        open_action.triggered.connect(self.open_file)
        save_action.triggered.connect(self.save_file)
        save_as_action.triggered.connect(self.save_file_as)
        validate_action.triggered.connect(self.validate_document)
        quit_action.triggered.connect(self.close)
        for action in (new_action, open_action, save_action, save_as_action, validate_action, quit_action):
            file_menu.addAction(action)

    def new_document(self) -> None:
        self.path = None
        self.set_document(blank_document())
        self.setWindowTitle("PPL Experiment YAML Editor")
        self.run_page.refresh_experiments_path()
        self.status.setText("New document")

    def current_document(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        default = self.defaults_page.data()
        experiments = self.experiments_page.data()
        if default:
            data["default"] = default
        data["experiments"] = experiments
        return data

    def set_document(self, data: dict[str, Any]) -> None:
        self.defaults_page.set_data(data.get("default") if isinstance(data.get("default"), dict) else {})
        self.experiments_page.set_data(data.get("experiments"))
        self.refresh_preview()
        self.run_page.refresh_experiments_path()

    def refresh_preview(self) -> None:
        self.yaml_preview.setPlainText(dump_yaml(self.current_document()))

    def open_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open experiment YAML", str(Path.cwd()), "YAML files (*.yaml *.yml);;All files (*)"
        )
        if filename:
            self.load_file(Path(filename))

    def load_file(self, path: Path) -> None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("YAML root must be a mapping.")
        except Exception as exc:
            QMessageBox.critical(self, "Could not open file", str(exc))
            return
        self.path = path
        self.set_document(data)
        self.setWindowTitle(f"PPL Experiment YAML Editor - {path}")
        self.run_page.refresh_experiments_path()
        self.status.setText(f"Loaded {path.name}")

    def save_file(self) -> None:
        if self.path is None:
            self.save_file_as()
            return
        try:
            self.path.write_text(dump_yaml(self.current_document()), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Could not save file", str(exc))
            return
        self.run_page.refresh_experiments_path()
        self.status.setText(f"Saved {self.path.name}")

    def save_file_as(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save experiment YAML", str(self.path or Path.cwd() / "experiments.yaml"),
            "YAML files (*.yaml *.yml);;All files (*)",
        )
        if filename:
            self.path = Path(filename)
            self.save_file()
            self.setWindowTitle(f"PPL Experiment YAML Editor - {self.path}")

    def validate_document(self) -> None:
        try:
            experiments = self.validate_current_document(show_success=True)
        except Exception as exc:
            QMessageBox.warning(self, "Validation failed", str(exc))
            self.status.setText("Validation failed")
            return
        QMessageBox.information(self, "Validation passed", f"Loaded {len(experiments)} experiments.")
        self.status.setText("Validation passed")

    def validate_current_document(self, show_success: bool = False) -> list[Any]:
        data = self.current_document()
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as fh:
            temp_path = Path(fh.name)
            fh.write(dump_yaml(data))
        try:
            experiments = load_experiments(temp_path)
        finally:
            temp_path.unlink(missing_ok=True)
        if show_success:
            self.status.setText("Validation passed")
        return experiments


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv
    if any(arg in {"-h", "--help"} for arg in argv[1:]):
        print("usage: python -m ppl_tester.gui [experiments.yaml]")
        print()
        print("Open the PPL experiment YAML editor and launcher.")
        return 0
    app = QApplication(argv)
    app.setApplicationName("PPL Experiment YAML Editor")
    app.setStyleSheet("""
        QMainWindow, QWidget { font-size: 10.5pt; }
        QGroupBox { font-weight: 600; margin-top: 10px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
        QPushButton, QToolButton { padding: 5px 10px; }
        QListWidget { min-width: 220px; }
        QPlainTextEdit, QLineEdit { font-family: monospace; }
    """)
    path = Path(argv[1]) if len(argv) > 1 else None
    window = MainWindow(path)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
