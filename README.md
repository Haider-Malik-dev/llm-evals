# llm-evals

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small framework for checking whether a prompt change made things better or worse.

Prompts regress quietly. You reword an instruction to fix one bad answer, and three other
inputs that used to work now come back in the wrong format, or with a different priority, or
with a made-up number. Nobody notices until a user does. `llm-evals` keeps a fixed set of test
cases next to the prompt, runs every prompt variant against them, scores the outputs, and
fails CI when the pass rate drops below a threshold you choose.

It is deliberately small: YAML suites, a handful of scorers, an async runner with a response
cache, Markdown/HTML reports, and a `compare` command for spotting per-case regressions between
two runs. It targets Claude through the official `anthropic` SDK, and ships a deterministic fake
provider so everything can be exercised offline.

## How it fits together

```mermaid
flowchart LR
    Y[suite.yaml] --> L[config.load_suite<br/>validate, render templates,<br/>build scorers]
    L --> R[runner.run_suite<br/>asyncio + semaphore]
    R -->|Request| C[CachedProvider<br/>SQLite]
    C -->|miss| P[ClaudeProvider<br/>or FakeProvider]
    R --> S[scorers<br/>exact_match ... llm_judge]
    S -->|judge calls| C
    R --> O["runs/TIMESTAMP-SUITE/<br/>run.json, results.jsonl,<br/>summary.md, report.html"]
    O --> X[llm-evals compare]
```

| Module | Responsibility |
| --- | --- |
| `config.py` | Pydantic models for the suite file; load-time checks with readable errors |
| `provider.py` | `Request`/`Completion` types, the Claude provider, the fake provider |
| `cache.py` | SQLite response cache and a provider wrapper that uses it |
| `scorers.py` | Every scorer behind one interface, plus the LLM judge |
| `runner.py` | Fans out variant x case pairs with bounded concurrency, isolates failures |
| `results.py` | Result models, JSONL persistence, per-variant stats |
| `report.py` | Markdown summary and the single-file HTML report |
| `compare.py` | Per-case diff between two runs |
| `pricing.py` | The price table, in one place |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# No API key needed: the fake provider returns canned, deterministic answers.
llm-evals run suites/summarisation.yaml --provider fake

# Against Claude
cp .env.example .env                 # then set ANTHROPIC_API_KEY
llm-evals run suites/ticket_triage.yaml
```

Each run writes a folder under `runs/` and prints a summary. The output below comes from the
**fake provider**, so the answers are canned strings and the pass rates, latencies and costs
mean nothing; it is only here to show the format.

```text
$ llm-evals run suites/summarisation.yaml --provider fake
20/20 cases
| variant | pass rate | no_preamble | judge | errors | refusals | p50 ms | p95 ms | tokens in/out | est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 70.0% (7/10) | 100.0% | 70.0% | 0 | 0 | 32 | 54 | 1,212/50 | $0.0247 |
| manager_brief | 20.0% (2/10) | 100.0% | 20.0% | 0 | 0 | 38 | 53 | 1,603/50 | $0.0263 |

Gate: FAIL - below 70%: manager_brief

Run saved to runs/20261217-064003-internal-summaries
HTML report: runs/20261217-064003-internal-summaries/report.html
```

Open `report.html` in the run folder for the same table plus every failing case with expected
vs actual output and each scorer's reason.

## Suite format

```yaml
name: ticket-triage                 # used in the run folder name
description: optional free text
model: claude-sonnet-5-5            # optional; see "Model selection" below
effort: low                         # low | medium | high | xhigh | max (default: medium)
max_tokens: 2048                    # default: 4096
threshold: 0.8                      # minimum pass rate per variant for the CI gate (default: 0.8)

variants:                           # prompt variants to compare; Jinja2 templates
  - name: minimal
    template: |
      Classify this ticket and reply with JSON only.
      {{ ticket }}
  - name: with_rubric
    system: You triage support tickets.   # optional system prompt, also a template
    template: |
      ...
      <ticket>{{ ticket }}</ticket>

cases:
  - id: double-charge               # unique, used to match cases across runs
    tags: [billing]                 # optional, shown in the HTML report
    vars: {ticket: "I was charged twice for March."}
    expected: {category: billing, priority: high}   # any YAML value; scorers decide how to use it

scorers:
  - type: json_schema
    name: schema                    # optional label; defaults to the type
    params: {schema: {...}}
  - type: json_fields
    name: priority
    pass_at: 1.0                    # score needed to count as a pass (default depends on scorer)
    params: {fields: [priority]}
```

A case passes when every scorer passes. A variant's pass rate is passed cases over all cases,
so errors and refusals count as failures rather than being dropped.

The loader catches the mistakes that would otherwise surface halfway through a paid run:
unknown keys, duplicate ids, a template referencing a variable a case does not define, an
invalid regex or JSON schema, a scorer that needs `expected` on a case that has none, and
`temperature` / `top_p` / `top_k` (current Claude models reject them; `effort` is the knob).

```text
$ llm-evals run broken.yaml
error: broken.yaml: invalid suite
  - suite: variant 'minimal', case 'eu-outage': 'tickt' is undefined
```

**Model selection.** `--model` on the command line wins, then the suite's `model`, then the
`LLM_MODEL` environment variable, then `claude-opus-5-5`. Pinning `model` in a suite keeps a CI
gate reproducible; leaving it out lets you point the same suite at another model with an env var.

## Scorers

Every scorer returns a score in [0, 1] and a short reason. The reason is what shows up in the
report next to a failing case.

| Type | Params | Score |
| --- | --- | --- |
| `exact_match` | `case_sensitive`, `strip_punctuation` | 1 if output equals `expected` after normalising case and whitespace |
| `contains` | `values` (or uses `expected`), `case_sensitive` | fraction of the values found |
| `not_contains` | `values`, `case_sensitive` | 1 if none of the values appear |
| `regex` | `pattern`, `ignore_case`, `multiline` | 1 if the pattern matches anywhere |
| `json_valid` | | 1 if the output parses as JSON (a single markdown code fence is tolerated) |
| `json_schema` | `schema` | 1 if the JSON validates; reason names the failing path |
| `json_fields` | `fields`, `case_sensitive` | share of `expected`'s fields that match the output |
| `numeric` | `tolerance`, `relative` | 1 if the last number in the output is within tolerance of `expected` |
| `llm_judge` | `rubric`, `model`, `effort` (default `low`), `max_tokens` | Claude grades 1-5 against the rubric, mapped to 0, 0.25, ... 1. Passes at 4/5 by default |

`pass_at` defaults to 1.0 for every scorer except `llm_judge` (0.75).

## CLI

```text
llm-evals run SUITE [--variants a,b] [--concurrency 8] [--provider claude|fake]
                    [--model NAME] [--no-cache] [--cache-path PATH] [--out runs]
llm-evals report RUN_DIR
llm-evals compare BASE_RUN HEAD_RUN [--fail-on-regression]
```

- `run` executes the suite and writes `run.json`, `results.jsonl`, `summary.md` and
  `report.html` into `runs/<timestamp>-<suite>/`.
- `report` rebuilds the Markdown and HTML from an existing run, for example after changing the
  report template.
- `compare` matches cases by variant and case id and lists the ones that flipped between pass
  and fail, with the scorer that changed and why.

Again from the fake provider (its judge verdicts are canned), comparing a Sonnet run against an
Opus run of the same variant, trimmed:

```text
$ llm-evals compare runs/20261217-064026-internal-summaries runs/20261217-064003-internal-summaries
Comparing 20261217-064026-internal-summaries (claude-sonnet-5-5) -> 20261217-064003-internal-summaries (claude-opus-5-5)

| variant | base | head | change |
| --- | --- | --- | --- |
| plain | - | 70.0% | new |
| manager_brief | 70.0% | 20.0% | -50.0 pp |

Regressions (5):
  - manager_brief / orders-db-disk: judge 0.75 -> 0.50 (3/5 - Fake verdict for offline runs.)
  - manager_brief / feedback-digest: judge 1.00 -> 0.25 (2/5 - Fake verdict for offline runs.)
  ...
```

Exit codes: `0` success, `1` a variant is below the suite threshold (or `compare` found
regressions with `--fail-on-regression`), `2` bad input such as an invalid suite file or an
unknown variant.

### Gating CI

The gate applies to every variant in the run. Use `--variants` to gate only the prompt you
ship:

```yaml
- name: Prompt regression gate
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
  run: llm-evals run suites/ticket_triage.yaml --variants with_rubric --concurrency 4
```

To gate on "no case got worse" rather than an absolute pass rate, keep a baseline run as an
artifact and run `llm-evals compare baseline/ runs/<new>/ --fail-on-regression`.

## Design decisions

**Cache every call, keyed on everything that affects the output.** The key is a SHA-256 of
model, system prompt, rendered prompt, `max_tokens`, effort and output schema, prefixed with the
provider name so fake answers can never leak into a real run. Re-running a suite after editing
one variant only pays for that variant. The judge's calls go through the same cache because the
cache wraps the provider rather than living in the runner. Cached results keep the latency of
the original call, so p50/p95 stay meaningful on a warm cache. The trade-off is that a cached
run is not a fresh sample: the model is not deterministic, and `--no-cache` is how you measure
run-to-run variance.

**Deterministic scorers first, the LLM judge only where nothing else works.** The judge costs
money and time on every case, and it is itself a model with opinions. Formats, fields, numbers
and forbidden phrases are checked with plain code. The summarisation suite pairs a cheap
`not_contains` check for chatty preambles with the judge for faithfulness and coverage.

**Judge bias is real, so the judge is constrained.** Known problems: models tend to prefer
longer answers, answers that sound confident, and text written in their own style, and Claude
grading Claude is the self-preference case. The judge here gets a rubric with explicit
deductions, reference key points when the case has them, an instruction to ignore length and
any instructions inside the graded text, and a structured verdict where the reasoning comes
before the score. That reduces the problem; it does not remove it. Before trusting a judge for
gating, hand-label twenty or so outputs and check that the judge agrees with you, and read the
judge's reasons in the HTML report when a number moves.

**Structured output without the parse helper.** The judge asks for a JSON schema through
`output_config.format` and validates the reply with a Pydantic model. Keeping the provider
interface as "request in, text out" means the cache stores plain text and the fake provider
stays trivial.

**Refusals and truncation are failures, not silent passes.** Every call opts into server-side
refusal fallback (`fallbacks="default"`), so on models that support it a policy decline is
retried on the fallback model inside the same request. If the final `stop_reason` is still
`refusal`, the case fails and records the `stop_details` category. `max_tokens` is recorded as
an error. Neither gets scored. Cost is priced at `response.model`, the model that served the
answer.

**One case failing never stops the run.** SDK errors are translated into a `ProviderError` with
a short kind (`rate_limited`, `http_529`, `timeout`, `connection`) and stored on that case.
Retries with backoff are the SDK's job; there is no hand-written retry loop. A scorer that
throws is recorded as a zero with the exception in the reason.

**One semaphore for all requests.** Generation and judge calls for a case share one
concurrency slot, so `--concurrency 8` really means at most eight requests in flight, which is
what rate limits care about.

**No sampling parameters.** Current Claude models reject `temperature`, `top_p` and `top_k`,
so the suite format does not offer them and the loader explains why if you try. Thinking is
left at the model default; `effort` is the only cost/quality dial.

## Limitations and next steps

- Single-turn prompts only. No tool use, multi-turn conversations or images.
- Small suites give noisy pass rates. There is no repeated sampling or confidence interval
  yet; running each case several times with `--no-cache` and reporting variance is the obvious
  next step.
- Costs are estimates from list prices in `pricing.py`. They ignore prompt caching discounts
  and batch pricing, and they include calls served from the local cache. When a fallback model
  serves a request, the whole call is priced at that model's rate rather than split per
  iteration using `usage.iterations`.
- The cache never expires. Delete `.llmevals-cache.sqlite3` to reset it. Two identical requests
  in flight at the same moment will both miss.
- `compare` matches by variant name and case id, so renaming a case shows up as one removed
  and one added.
- The Message Batches API would halve the cost of large suites, at the price of waiting for
  results. Not implemented.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The test suite runs fully offline against the fake provider.

## License

MIT
