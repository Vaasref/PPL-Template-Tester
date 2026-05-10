from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .models import TokenScore


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_token_trace_csv(path: Path, trace: list[TokenScore]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "index", "token_id", "piece_json", "logprob", "prob",
            "generated_json", "generated_token_id", "missing",
        ])
        writer.writeheader()
        for item in trace:
            writer.writerow({
                "index": item.index,
                "token_id": item.token_id if item.token_id is not None else "",
                "piece_json": json.dumps(item.piece, ensure_ascii=False),
                "logprob": item.logprob if item.logprob is not None else "",
                "prob": "" if item.logprob is None else math.exp(item.logprob),
                "generated_json": json.dumps(item.generated, ensure_ascii=False),
                "generated_token_id": item.generated_token_id if item.generated_token_id is not None else "",
                "missing": item.missing,
            })


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_filename(name: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
    cleaned = "".join(ch if ch in allowed else "_" for ch in name).strip("_")
    return cleaned or "candidate"
