# llm-evals

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small framework for checking whether a prompt change made things better or worse.

Prompts regress quietly. You reword an instruction to fix one bad answer, and three other
inputs that used to work now come back in the wrong format, or with a different priority, or
with a made-up number. Nobody notices until a user does. `llm-evals` keeps a fixed set of test
cases next to the prompt, runs every prompt variant against them, scores the outputs, and
fails CI when the pass rate drops below a threshold you choose.

It is deliberately small: YAML suites, a handful of scorers, an async runner with a response
cache, Markdown/HTML reports, a `compare` command and a `--baseline` gate for catching per-case
regressions between two runs, and a job summary for GitHub Actions. It targets Claude through the
official `anthropic` SDK, and ships a deterministic fake provider so everything can be exercised
offline.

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
    O --> X[llm-evals compare<br/>or run --baseline]
    O --> G[GITHUB_STEP_SUMMARY<br/>in Actions]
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
| `compare.py` | Per-case diff between two runs, and the baseline gate's verdict |
| `github.py` | Markdown job summary written to `GITHUB_STEP_SUMMARY` |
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

Run saved to runs\20261223-213443-internal-summaries
HTML report: runs\20261223-213443-internal-summaries\report.html
```

(Paths print with backslashes because this was run on Windows.)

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
    tags: [billing]                 # optional, for `run --tags` and shown in the HTML report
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

Dates don't need quotes: `2026-03-04` is read as text in `vars` and `expected`, so it compares
equal to the same date in a model's reply. So is a value that YAML would turn into another
number: a time (`12:30` would be 750), a code with leading zeros (`01234` would be 668) or a phone
number (`+15550100` would lose its plus). The same goes for `yes`, `no`, `on` and `off`. Only
`true` and `false` are booleans, so use those for a variable that a template tests with `{% if %}`.

A case passes when every scorer passes. A variant's pass rate is passed cases over all cases,
so errors and refusals count as failures rather than being dropped.

Templates run in Jinja's sandbox: loops, conditions and filters work, but a template can't reach
Python's internals. A suite file that tries is refused when it loads.

The loader catches the mistakes that would otherwise surface halfway through a paid run: unknown
keys, a key given twice, duplicate ids, a template referencing a variable a case does not
define, a scorer option of the wrong type, an invalid regex or JSON schema, a scorer that needs
`expected` on a case that has none or can't use the one it has, a check that every reply would
pass (such as `contains` with an empty list), and `temperature` / `top_p` / `top_k` (current
Claude models reject them; `effort` is the knob).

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
| `regex` | `pattern`, `ignore_case`, `multiline`, `dotall`, `fullmatch`, `negate`, `group`, `case_sensitive` | 1 if the pattern matches anywhere; see below for the options |
| `json_valid` | `allow_fence` | 1 if the output parses as JSON (a single markdown code fence is tolerated) |
| `json_schema` | `schema`, `check_formats`, `allow_fence` | 1 if the JSON validates, `format` keywords included; reason names the failing path |
| `json_fields` | `fields`, `case_sensitive`, `allow_fence` | share of `expected`'s fields that match the output; text is compared without case, inside lists and objects too |
| `numeric` | `tolerance`, `relative`, `pattern` | 1 if the last number in the output (or in the last match of `pattern`) is within tolerance of `expected` |
| `llm_judge` | `rubric`, `model`, `effort` (default `low`), `max_tokens` | Claude grades 1-5 against the rubric, mapped to 0, 0.25, ... 1. Passes at 4/5 by default |

`pass_at` defaults to 1.0 for every scorer except `llm_judge` (0.75).

**Text.** `exact_match`, `contains`, `not_contains`, `json_fields` and a `regex` group compare
words, not typography. A line break counts as a space, so `as an AI language model` is found
when the reply wraps in the middle of it. `can't` also matches a curly apostrophe, and an accent
matches whether it is part of the letter or a character of its own. What you write on purpose
still counts: a value with a line break, a tab, a double space or a space at either end is
looked up as it is (`"\n"` in `not_contains` checks for a one-line reply), and so is a value
with curly quotes in it. `strip_punctuation` covers the punctuation of every script, such as
`…`, `”`, `؟` and `。`.

**Regex options.** `fullmatch: true` requires the whole output, minus surrounding whitespace, to
match, which is how you check that a classifier replied with the label and nothing else.
`dotall: true` lets `.` cross newlines. `negate: true` turns the scorer into a check for
something that must not appear, such as an unfilled placeholder (`'(?i)\[insert [^]]*\]'`).
`group` compares one capture with the case's `expected` (case-insensitive unless
`case_sensitive: true`), so a reply that reasons first and ends with `Category: billing` can
still be graded on the label:

```yaml
- type: regex
  name: category
  params: {pattern: 'Category:\s*(\w+)', group: 1}
```

**Numbers.** `numeric` reads `1,234.5`, `-0.25`, `.5` and `1.5e3`, and takes the typographic
minus (U+2212) for a minus sign. A minus sign straight after
a letter or digit is a hyphen, so `COVID-19` is 19 and `5-7` ends in 7; digits attached to a
letter (`Q4`) are not a number; commas only count as thousands separators. `expected` can be a
number or a string holding exactly one number (`"$3.50"`). A gap equal to `tolerance` passes;
with `relative: true` the tolerance is a share of `expected` (`0.05` for 5%). When a model may add text after its
answer, `pattern: 'Answer:\s*(\S+)'` takes the number from the last match (its first group if
it has one) instead of the last number in the output. A failure reason shows the gap, for
example `got 36.25, expected 36.2 (off by 0.05, tolerance 0.01)`.

**Formats.** The `jsonschema` library treats `format` as an annotation and only checks it when
given a format checker, so on its own `format: email` checks nothing. `json_schema` passes one
by default; `check_formats: false` turns that off. Only formats with a checker available are
enforced: `email`, `date`, `ipv4`, `ipv6`, `uuid` and `regex` work out of the box, while
`date-time`, `time`, `uri` and `hostname` need the packages from `jsonschema[format-nongpl]`
and are skipped without them.

**Code fences.** The JSON scorers accept a reply wrapped in a single markdown code fence. Set
`allow_fence: false` when your application passes the reply straight to `json.loads`.

## CLI

```text
llm-evals run SUITE [--variants a,b] [--cases id,id] [--tags tag,tag]
                    [--repeat N] [--concurrency 8] [--provider claude|fake]
                    [--model NAME] [--no-cache] [--cache-path PATH] [--out runs]
                    [--baseline RUN_DIR]
llm-evals report RUN_DIR
llm-evals compare BASE_RUN HEAD_RUN [--fail-on-regression]
```

- `run` executes the suite and writes `run.json`, `results.jsonl`, `summary.md` and
  `report.html` into `runs/<timestamp>-<suite>/`. With `--baseline RUN_DIR` it also compares
  the new run with that earlier run and fails if any case that passed there fails now (see
  "Gating CI" below).
- `run --cases` and `run --tags` run part of a suite, for example the one case you are fixing:
  `llm-evals run suites/ticket_triage.yaml --variants with_rubric --cases sso-changed`. With both,
  a case has to match both. The threshold then applies to the selected cases only.
- `run --repeat N` asks every case N times and lists the ones that don't always go the same way
  (see "Is it the prompt or the dice?" below).
- `report` rebuilds the Markdown and HTML from an existing run, for example after changing the
  report template.
- `compare` matches cases by variant and case id and lists the ones that flipped between pass
  and fail, with the scorer that changed and why.

Again from the fake provider (its judge verdicts are canned), comparing a Sonnet run against an
Opus run of the same variant, trimmed:

```text
$ llm-evals compare runs/20261223-213459-internal-summaries runs/20261223-213443-internal-summaries
Comparing 20261223-213459-internal-summaries (claude-sonnet-5-5) -> 20261223-213443-internal-summaries (claude-opus-5-5)

| variant | base | head | change |
| --- | --- | --- | --- |
| plain | - | 70.0% | new |
| manager_brief | 70.0% | 20.0% | -50.0 pp |

Regressions (5):
  - manager_brief / orders-db-disk: judge 0.75 -> 0.50 (3/5 - Fake verdict for offline runs.)
  - manager_brief / feedback-digest: judge 1.00 -> 0.25 (2/5 - Fake verdict for offline runs.)
  ...
```

Exit codes: `0` success, `1` a variant is below the suite threshold, a case regressed against
`--baseline`, or `compare` found regressions with `--fail-on-regression`, `2` bad input such as
an invalid suite file, an unknown variant, a baseline that is not a run folder or is damaged, or
an `--out` folder that can't be written to. These are all found before the first request. `130`
means the run was stopped with Ctrl+C: nothing is saved as a run, but the answers so far are in the
cache, and the same command goes on from there.

### Is it the prompt or the dice?

A model doesn't give the same answer every time, so one run can't tell a case that broke from a
case that fails now and then. `--repeat 5` asks each case five times. The pass rate then counts
every try, and the summary and both reports name the cases that went both ways. From the fake
provider, whose judge verdicts are canned and change with every try:

```text
$ llm-evals run suites/summarisation.yaml --provider fake --repeat 5 --variants plain
50/50 tries
| variant | pass rate | no_preamble | judge | errors | refusals | p50 ms | p95 ms | tokens in/out | est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 60.0% (30/50) | 100.0% | 60.0% | 0 | 0 | 37 | 55 | 6,060/248 | $0.1236 |

Gate: FAIL - below 70%: plain
Unstable: 9 of 10 cases passed on some tries and failed on others
  - plain / orders-db-disk: passed 4 of 5
  - plain / app-release: passed 2 of 5
  ...
```

It costs N times as much. Each try has its own place in the cache, so going from `--repeat 3` to
`--repeat 5` pays for two more tries, and a plain run afterwards is free. The judge is only asked
again when the answer it grades is a different one.

`compare` and `--baseline` count a repeated case as passed when more than half of its tries
passed, and show both counts: `plain / bridge-closure (passed 0 of 1, was 3 of 5)`. Using
`--repeat` for the baseline and for the run in CI keeps one unlucky answer from failing the build.

### Gating CI

There are two gates. The threshold gate always applies: every variant in the run must reach the
suite's `threshold`. The baseline gate applies when `--baseline RUN_DIR` is given: no case that
passed in that run may fail now. Use `--variants` to gate only the prompt you ship:

```yaml
- name: Prompt regression gate
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
  run: >-
    llm-evals run suites/ticket_triage.yaml --variants with_rubric --concurrency 4
    --baseline baselines/ticket-triage
- name: Keep the run folder
  if: always()
  uses: actions/upload-artifact@v4
  with:
    name: eval-run
    path: runs/
```

A baseline is an ordinary run folder, and `--baseline` only reads its `run.json` and
`results.jsonl`. `runs/` is git-ignored, so copy a known-good run somewhere tracked (above,
`baselines/ticket-triage/`) and replace it on purpose when the prompt gets better.

Cases are matched by variant name and case id. A case that was already failing in the baseline,
or that is new in this run, never trips the baseline gate; baseline cases missing from this run
(for example because of `--variants`) are counted and reported but do not fail it. The baseline
is loaded before the first request is sent, so a wrong path, or a baseline that shares no
(variant, case id) pairs with this run, exits with `2` without spending anything. A baseline
from a differently named suite prints a warning. From the fake provider, gating the Opus run
above against the Sonnet run:

```text
$ llm-evals run suites/summarisation.yaml --provider fake --baseline runs/20261223-213459-internal-summaries
...
Gate: FAIL - below 70%: manager_brief
Baseline: FAIL - 5 case(s) that passed in 20261223-213459-internal-summaries now fail:
  - manager_brief / orders-db-disk: judge 0.75 -> 0.50 (3/5 - Fake verdict for offline runs.)
  - manager_brief / feedback-digest: judge 1.00 -> 0.25 (2/5 - Fake verdict for offline runs.)
  ...
```

`llm-evals compare BASE HEAD --fail-on-regression` runs the same check on two runs that already
exist.

### Job summary in GitHub Actions

GitHub sets `GITHUB_STEP_SUMMARY` to a file path in every step, and renders whatever Markdown a
step appends to it on the workflow run's summary page, grouped under the job's name. When the
variable is set, `run` appends:

- a heading with the suite name, then the run id, model, provider, case count and cache hits
- the same per-variant table the terminal shows, and the threshold gate line
- with `--repeat`, how many cases were unstable
- with `--baseline`, the baseline verdict and a table of the cases that regressed
- a collapsed "Failing cases" section listing every failing case with the failing scorers'
  reasons, or the error or refusal category

Each table stops at 25 rows, and model output and judge reasons are cut to one line with any
HTML escaped. Expected and actual outputs are left out; they are in `report.html`, which is why
the workflow above uploads the run folder. Outside Actions the variable is unset and nothing is
written. If the file cannot be written, `run` prints a warning and keeps its exit code. The
summary for the baseline example above starts like this:

```markdown
## llm-evals: internal-summaries

Run `20261223-213726-internal-summaries` | model `claude-opus-5-5` | provider `fake` | 20 cases in 0.0s (20 from cache)

| variant | pass rate | no_preamble | judge | errors | refusals | p50 ms | p95 ms | tokens in/out | est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 70.0% (7/10) | 100.0% | 70.0% | 0 | 0 | 32 | 54 | 1,212/50 | $0.0247 |
| manager_brief | 20.0% (2/10) | 100.0% | 20.0% | 0 | 0 | 38 | 53 | 1,603/50 | $0.0263 |

Gate: FAIL - below 70%: manager_brief

Baseline: FAIL - 5 case(s) that passed in 20261223-213459-internal-summaries now fail:

| variant | case | reason |
| --- | --- | --- |
| manager_brief | orders-db-disk | judge 0.50: 3/5 - Fake verdict for offline runs. |
...
```

## Design decisions

**Cache every call, keyed on everything that affects the output.** The key is a SHA-256 of
model, system prompt, rendered prompt, `max_tokens`, effort, output schema and, from the second
try of `--repeat` on, the number of the try. It is prefixed with the provider name so fake
answers can never leak into a real run. Re-running a suite after editing
one variant only pays for that variant. The judge's calls go through the same cache because the
cache wraps the provider rather than living in the runner. Cached results keep the latency of
the original call, so p50/p95 stay meaningful on a warm cache. The trade-off is that a cached
run is not a fresh sample: the model is not deterministic. `--repeat` asks for more samples, and
`--no-cache` always asks again.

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

**The baseline gate compares outcomes, not scores.** A case trips it only by going from pass
to fail. A judge score that drops from 5/5 to 4/5 while still passing is not a regression, and a
case that was failing and still fails is the threshold gate's business. That keeps the gate
about behaviour a user would notice. It also means the gate trusts the pass/fail stored in the
baseline run: old outputs are not re-scored with the current scorers.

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
- Small suites give noisy pass rates. `--repeat` shows which cases are unstable, but there is no
  confidence interval, and more tries of the same ten cases don't say how the prompt does on an
  eleventh. The same noise affects `--baseline`: without `--repeat`, a case near its pass mark
  can flip on a fresh sample and is reported like a real regression. In CI the response cache
  usually starts empty, so every case is a fresh sample.
- Costs are estimates from list prices in `pricing.py`. They ignore prompt caching discounts
  and batch pricing, and they include calls served from the local cache. If any call in a
  variant used a model that isn't in the price table, the variant's cost shows as `n/a` rather
  than a partial sum. When a fallback model serves a request, the whole call is priced at that
  model's rate rather than split per iteration using `usage.iterations`.
- The cache never expires. Delete `.llmevals-cache.sqlite3` to reset it. Two identical requests
  in flight at the same moment will both miss. When an answer can't be written to it, because
  another run holds the file or the disk is full, the case is still scored and a warning says how
  many answers the next run has to pay for again.
- `compare` and `--baseline` match by variant name and case id, so renaming a case shows up as
  one removed and one added, and the renamed case is not gated until the baseline is refreshed.
- The baseline gate uses the pass/fail recorded when the baseline ran. After changing a scorer
  or `pass_at`, refresh the baseline; otherwise the gate compares against decisions the current
  scorers would not make.
- `numeric` does not understand percentages (`45%` is read as 45), decimal commas (`3,5`) or
  numbers written as words.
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
