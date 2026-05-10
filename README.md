# PPL Template Tester

PPL Template Tester compares prompt and chat-template variants against a local
logprobs backend. It reads chat examples from a modular input source, renders
each experiment from a YAML file, scores the target assistant reply, and writes
CSV results plus debug artifacts.

The experiment YAML format is documented in [experiments_yaml.md](experiments_yaml.md).

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

PyQt6 is included for the packaged YAML editor and launcher.

## Run From The CLI

Start a compatible backend with logprobs support, then run:

```bash
python -m ppl_tester \
  --tokenizer ./models/MyTokenizerOrHFRepo \
  --input ./chat_export.jsonl \
  --server http://127.0.0.1:8080 \
  --out-dir ./ppl_out/run_001 \
  --experiments ./experiments.yaml
```

Input files are auto-detected. Built-in inputs are:

- SillyTavern JSONL exports (`sillytavern-jsonl`)
- OpenAI API chat-completions JSON with a `messages` array
  (`openai-chat-completions`)

You can force a parser with `--input-format sillytavern-jsonl` or
`--input-format openai-chat-completions`. `--input` and `--input-port` are
mutually exclusive.

To receive OpenAI chat-completions JSON over HTTP, use `--input-port` instead
of `--input`. The command starts a small receiver on `127.0.0.1` at that port;
each POST body sent to `/v1/chat/completions` is parsed as chat-completions JSON
and scored into a timestamped output folder:

```bash
python -m ppl_tester \
  --tokenizer ./models/MyTokenizerOrHFRepo \
  --input-port 9099 \
  --server http://127.0.0.1:8080 \
  --out-dir ./ppl_out/incoming \
  --experiments ./experiments.yaml
```

For authenticated backends such as TabbyAPI, pass `--api-key ...` or set
`PPL_TESTER_API_KEY`.

Outputs are written to the selected output directory:

- `results.csv`: one row per experiment
- `debug/`: rendered prompts, targets, suffixes, and error traces
- `token_traces/`: per-token logprob traces

Runs show nested tqdm bars for experiments, actual context-token position, and
measured target-message tokens. The context bar stays at `0` while the backend
is prompt-processing, then jumps across unmeasured prompt tokens when that
request returns and advances with measured target tokens. The measured-token
bar stays at `0/N` during prompt processing, then advances through the scored
target tokens with running PPL in the postfix.

The backend is auto-detected from the URL. llama.cpp uses its native
`/tokenize` and `/completion` endpoints. Ollama uses native `/api/generate`.
TabbyAPI uses its token endpoints plus OpenAI-compatible `/v1/completions`.

TabbyAPI requests use the currently loaded model; the tool does not request a
model switch.

Ollama limits `top_logprobs` to 20, so target tokens outside the returned
candidate set are marked missing and skipped in the aggregate score.

To add another backend, drop a new module in `ppl_tester/backends/` that exposes
`BACKEND_CLASS`. The discovery code will pick it up automatically.

To add another input format, drop a new module in `ppl_tester/inputs/` that
exposes `INPUT_CLASS`. The discovery code will pick it up automatically.

## GUI Editor And Launcher

```bash
python -m ppl_tester.gui ./experiments.yaml
```

Use the editor tabs to create or adjust experiments. The **Run** tab can launch
the current YAML by selecting:

- input file or HTTP receiver port
- optional input format override
- tokenizer folder or HuggingFace repo id
- API server URL
- optional API key
- output folder

The GUI validates the YAML before launching and streams the CLI output into the
log pane.

## Repository Notes

`example_experiment.yaml` is a small starting point. Local model folders,
virtual environments, caches, and generated PPL outputs are ignored by git.
