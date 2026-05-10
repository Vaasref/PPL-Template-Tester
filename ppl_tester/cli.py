from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .backends import discover_backend
from .backends.base import ScoringBackend
from .experiments import Experiment, load_experiments
from .formatting import HFOuterFormatter
from .grouping import group_messages
from .inputs import known_input_formats, load_input, parse_openai_chat_payload
from .inputs.base import InputLoadResult
from .models import Message, ScoredSpan, ScoringCase, TokenScore
from .output import safe_filename, write_results_csv, write_text, write_token_trace_csv
from .scoring import find_target_assistant, make_scoring_case, messages_for_experiment, score_target_text

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - dependency should be present in normal installs
    tqdm = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Per-experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    experiment: Experiment,
    messages: list[Message],
    target_message: Message,
    hf_outer: HFOuterFormatter,
    backend: ScoringBackend,
    out_dir: Path,
    score_target_suffix: bool,
) -> dict[str, Any]:
    name_safe = safe_filename(experiment.name)
    debug_dir = out_dir / "debug"
    trace_dir = out_dir / "token_traces"
    row: dict[str, Any] = {"candidate": experiment.name, "status": "pending"}

    try:
        case = make_scoring_case(
            messages=messages,
            experiment=experiment,
            default_outer=hf_outer,
            target_message=target_message,
            include_target_suffix=score_target_suffix,
        )

        _write_debug_files(case, name_safe, debug_dir)
        row.update(_case_metadata(case, target_message, experiment))

        all_traces: list[TokenScore] = []
        total_logprob_sum = 0.0
        total_scored = 0
        total_missing = 0
        status = "ok"

        spans = case.scored_spans
        if not spans:
            spans = [ScoredSpan(case.prompt_prefix, case.target_text, case.grouped_count, case.grouped_count)]
        context_total = max(
            backend.count_text_tokens(span.prompt_prefix) + backend.count_text_tokens(span.target_text)
            for span in spans
        )
        context_bar = _progress_bar(
            total=context_total,
            desc=f"Context {max(1, spans[0].block_index - 1)}/{spans[0].block_count}",
            position=1,
            unit="tok",
            leave=False,
        )
        try:
            for span in spans:
                measured_total = backend.count_text_tokens(span.target_text)
                prompt_block_index = max(1, span.block_index - 1)
                _set_progress_desc(context_bar, f"Context {prompt_block_index}/{span.block_count}")
                measured_bar = _progress_bar(
                    total=measured_total,
                    desc="Measured",
                    position=2,
                    unit="tok",
                    leave=False,
                )
                backend.set_progress_bars(
                    context_bar,
                    measured_bar,
                    context_after_prompt_desc=f"Context {span.block_index}/{span.block_count}",
                )
                try:
                    _, span_nll, span_trace, span_status = score_target_text(
                        backend, span.prompt_prefix, span.target_text
                    )
                finally:
                    backend.set_progress_bars(context_bar, None)
                    _close_progress_bar(measured_bar)
                all_traces.extend(span_trace)
                if span_nll is not None:
                    sc = sum(1 for t in span_trace if t.logprob is not None)
                    total_logprob_sum += -span_nll * sc
                    total_scored += sc
                total_missing += sum(1 for t in span_trace if t.missing)
                if span_status == "ok_with_missing_skipped" and status == "ok":
                    status = span_status
                elif span_status not in ("ok", "ok_with_missing_skipped"):
                    status = span_status
        finally:
            backend.set_progress_bars(None, None)
            _close_progress_bar(context_bar)

        if total_scored == 0:
            ppl, avg_nll, status = None, None, "no_scored_tokens"
        else:
            avg_nll = -total_logprob_sum / total_scored
            ppl = math.exp(avg_nll) if avg_nll < 700 else math.inf

        trace_path = trace_dir / f"{name_safe}.csv"
        write_token_trace_csv(trace_path, all_traces)

        row.update({
            "status": status,
            "ppl": ppl if ppl is not None else "",
            "avg_nll": avg_nll if avg_nll is not None else "",
            "target_tokens": len(all_traces),
            "target_tokens_scored": total_scored,
            "missing_logprobs": total_missing,
            "trace_path": str(trace_path),
        })

        if ppl is None:
            print(f"{experiment.name}: {status} after {len(all_traces)} tokens")
        else:
            print(f"{experiment.name}: ppl={ppl:.4f} tokens={len(all_traces)} missing={total_missing}")

    except Exception as exc:
        row["status"] = "error"
        row["error"] = str(exc)
        _write_error_debug_files(
            experiment=experiment,
            messages=messages,
            target_message=target_message,
            hf_outer=hf_outer,
            name_safe=name_safe,
            debug_dir=debug_dir,
            error=exc,
        )
        print(f"{experiment.name}: error: {exc}")

    return row


def _write_debug_files(case: ScoringCase, name_safe: str, debug_dir: Path) -> None:
    write_text(debug_dir / f"{name_safe}.prompt.txt", case.prompt_prefix)
    write_text(debug_dir / f"{name_safe}.target.txt", case.target_text)
    write_text(debug_dir / f"{name_safe}.suffix.txt", case.suffix_after_target)
    write_text(debug_dir / f"{name_safe}.rendered.txt", case.rendered_text)
    if case.hf_messages is not None:
        write_text(
            debug_dir / f"{name_safe}.hf_messages.json",
            json.dumps(case.hf_messages, ensure_ascii=False, indent=2),
        )


def _write_error_debug_files(
    experiment: Experiment,
    messages: list[Message],
    target_message: Message,
    hf_outer: HFOuterFormatter,
    name_safe: str,
    debug_dir: Path,
    error: Exception,
) -> None:
    write_text(
        debug_dir / f"{name_safe}.error.txt",
        "".join(traceback.format_exception(type(error), error, error.__traceback__)),
    )

    try:
        experiment_messages = messages_for_experiment(
            messages,
            target_message,
            experiment.max_input_messages,
        )
        groups = group_messages(experiment_messages, experiment.grouping)
    except Exception as group_error:
        write_text(
            debug_dir / f"{name_safe}.grouping_error.txt",
            "".join(traceback.format_exception(type(group_error), group_error, group_error.__traceback__)),
        )
        return

    groups_json = [
        {
            "index": index,
            "inject_before": [
                {"role": inj.role, "content": inj.content}
                for inj in group.inject_before
            ],
            "include_in_ppl": group.include_in_ppl,
            "messages": [
                {
                    "source_index": msg.source_index,
                    "role": msg.role,
                    "name": msg.name,
                    "text": msg.text,
                }
                for msg in group.messages
            ],
        }
        for index, group in enumerate(groups)
    ]
    write_text(
        debug_dir / f"{name_safe}.groups.json",
        json.dumps(groups_json, ensure_ascii=False, indent=2),
    )

    outer = experiment.default_outer if experiment.default_outer is not None else hf_outer
    if isinstance(outer, HFOuterFormatter):
        try:
            hf_messages = outer.build_hf_messages(groups, experiment.default_inner)
        except Exception as hf_error:
            write_text(
                debug_dir / f"{name_safe}.hf_messages_error.txt",
                "".join(traceback.format_exception(type(hf_error), hf_error, hf_error.__traceback__)),
            )
        else:
            write_text(
                debug_dir / f"{name_safe}.hf_messages.json",
                json.dumps(hf_messages, ensure_ascii=False, indent=2),
            )


def _case_metadata(case: ScoringCase, target_message: Message, experiment: Experiment) -> dict[str, Any]:
    return {
        "target_name": target_message.name or "",
        "target_source_index": target_message.source_index,
        "input_messages": case.input_message_count,
        "grouped_count": case.grouped_count,
        "prompt_chars": len(case.prompt_prefix),
        "target_chars": len(case.target_text),
        "max_input_messages": experiment.max_input_messages or "",
    }


def _validate_unique_output_names(experiments: list[Experiment]) -> None:
    seen: dict[str, str] = {}
    collisions: list[str] = []
    for experiment in experiments:
        output_name = safe_filename(experiment.name)
        previous = seen.get(output_name)
        if previous is not None:
            collisions.append(f"{previous!r} and {experiment.name!r} both map to {output_name!r}")
        else:
            seen[output_name] = experiment.name
    if collisions:
        raise ValueError("Experiment names must produce unique output filenames: " + "; ".join(collisions))


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------

def run_experiments_for_messages(
    messages: list[Message],
    experiments: list[Experiment],
    tokenizer: Any,
    backend: ScoringBackend,
    out_dir: Path,
    score_target_suffix: bool,
) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError("No usable visible messages found in input.")

    target_message = find_target_assistant(messages)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded visible messages: {len(messages)}")
    print(f"Experiments: {len(experiments)}")
    print(f"Target assistant message: index={target_message.source_index}, name={target_message.name}")
    print(f"Backend: {backend.name} at {backend.base_url}")

    results: list[dict[str, Any]] = []
    experiment_iter = _progress(
        experiments,
        total=len(experiments),
        desc="Experiments",
        position=0,
        unit="exp",
        leave=True,
    )
    for experiment in experiment_iter:
        hf_outer = HFOuterFormatter(
            tokenizer=tokenizer,
            force_full_turn=experiment.force_full_turn,
        )
        results.append(run_experiment(
            experiment=experiment,
            messages=messages,
            target_message=target_message,
            hf_outer=hf_outer,
            backend=backend,
            out_dir=out_dir,
            score_target_suffix=score_target_suffix,
        ))

    results_path = out_dir / "results.csv"
    write_results_csv(results_path, results)
    print(f"\nResults written to: {results_path}")
    _print_best_candidates(results)
    return results


def _print_best_candidates(results: list[dict[str, Any]]) -> None:
    ranked = [r for r in results if isinstance(r.get("ppl"), float) and math.isfinite(r["ppl"])]
    ranked.sort(key=lambda r: r["ppl"])
    if ranked:
        print("\nBest candidates:")
        for row in ranked[:10]:
            print(f"  {row['ppl']:10.4f}  {row['candidate']}")


def _print_input_summary(result: InputLoadResult) -> None:
    print(f"Input format: {result.format_name}")
    for key, value in result.stats.items():
        print(f"Input {key}: {value}")


def _progress(
    iterable: Any,
    *,
    total: int | None,
    desc: str,
    position: int,
    unit: str,
    leave: bool,
) -> Any:
    if tqdm is None:
        return iterable
    return tqdm(
        iterable,
        total=total,
        desc=desc,
        position=position,
        unit=unit,
        leave=leave,
        dynamic_ncols=True,
    )


def _progress_bar(
    *,
    total: int | None,
    desc: str,
    position: int,
    unit: str,
    leave: bool,
    bar_format: str | None = None,
) -> Any | None:
    if tqdm is None:
        return None
    kwargs: dict[str, Any] = {}
    if bar_format is not None:
        kwargs["bar_format"] = bar_format
    return tqdm(
        total=total,
        desc=desc,
        position=position,
        unit=unit,
        leave=leave,
        miniters=1,
        mininterval=0,
        dynamic_ncols=True,
        **kwargs,
    )


def _close_progress_bar(progress: Any | None) -> None:
    close = getattr(progress, "close", None)
    if close is not None:
        close()


def _set_progress_desc(progress: Any | None, desc: str) -> None:
    if progress is None:
        return
    progress.set_description_str(desc, refresh=False)
    progress.refresh()


# ---------------------------------------------------------------------------
# HTTP receiver
# ---------------------------------------------------------------------------

def serve_openai_chat_input(
    input_port: int,
    experiments: list[Experiment],
    tokenizer: Any,
    backend: ScoringBackend,
    out_dir: Path,
    score_target_suffix: bool,
) -> None:
    host = "127.0.0.1"
    base_path = "/v1/chat/completions"

    class Handler(BaseHTTPRequestHandler):
        server_version = "PPLTesterInputHTTP/0.1"

        def do_GET(self) -> None:
            if self.path.rstrip("/") in {base_path.rstrip("/"), "/health"}:
                self._send_json({"status": "ok", "input": "openai-chat-completions"})
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(HTTPStatus.LENGTH_REQUIRED, "Invalid Content-Length")
                return
            if length <= 0:
                self.send_error(HTTPStatus.BAD_REQUEST, "Empty request body")
                return

            try:
                body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(body)
                loaded = parse_openai_chat_payload(payload, source=self.path)
                request_dir = out_dir / _request_output_name()
                results = run_experiments_for_messages(
                    messages=loaded.messages,
                    experiments=experiments,
                    tokenizer=tokenizer,
                    backend=backend,
                    out_dir=request_dir,
                    score_target_suffix=score_target_suffix,
                )
            except json.JSONDecodeError as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
                return
            except Exception as exc:
                self._send_json(
                    {"status": "error", "error": str(exc)},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return

            self._send_json({
                "status": "ok",
                "input_format": loaded.format_name,
                "input_stats": loaded.stats,
                "message_count": len(loaded.messages),
                "results_path": str(request_dir / "results.csv"),
                "results": results,
            })

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} - {fmt % args}")

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, input_port), Handler)
    print(f"OpenAI chat-completions input receiver listening at http://{host}:{input_port}{base_path}")
    print("POST a JSON body with a messages array. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReceiver stopped.")
    finally:
        server.server_close()


def _request_output_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"request_{stamp}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score template variants with a local logprobs backend.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input",
        help="Input file. Files are auto-detected unless --input-format is set.",
    )
    input_group.add_argument(
        "--input-port",
        type=_port_arg,
        help="Start an OpenAI chat-completions JSON receiver on 127.0.0.1 at this port.",
    )
    parser.add_argument(
        "--input-format",
        choices=known_input_formats(),
        help="Optional file input parser override.",
    )
    parser.add_argument("--tokenizer", required=True, help="HF tokenizer path or repo id.")
    parser.add_argument(
        "--server",
        dest="server",
        required=True,
        help="Backend base URL. Supports auto-detected llama.cpp, Ollama, and TabbyAPI servers.",
    )
    parser.add_argument("--api-key", help="Optional backend API key. Can also use PPL_TESTER_API_KEY.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--experiments", required=True, type=Path)
    parser.add_argument("--score-target-suffix", action="store_true")
    args = parser.parse_args(argv)
    if args.input_format and args.input is None:
        parser.error("--input-format can only be used with --input")
    return args


def _port_arg(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    args = parse_args(argv)

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: transformers. Install with: python -m pip install transformers") from exc

    experiments = load_experiments(args.experiments)
    _validate_unique_output_names(experiments)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    if tokenizer.chat_template is None:
        raise SystemExit("The HF tokenizer has no chat_template.")

    backend = discover_backend(args.server, api_key=args.api_key)
    backend.set_tokenizer(tokenizer)

    if args.input_port is not None:
        serve_openai_chat_input(
            input_port=args.input_port,
            experiments=experiments,
            tokenizer=tokenizer,
            backend=backend,
            out_dir=args.out_dir,
            score_target_suffix=args.score_target_suffix,
        )
        return 0

    if args.input is None:
        raise SystemExit("Either --input or --input-port is required.")
    loaded = load_input(args.input, input_format=args.input_format)
    _print_input_summary(loaded)
    run_experiments_for_messages(
        messages=loaded.messages,
        experiments=experiments,
        tokenizer=tokenizer,
        backend=backend,
        out_dir=args.out_dir,
        score_target_suffix=args.score_target_suffix,
    )

    return 0
