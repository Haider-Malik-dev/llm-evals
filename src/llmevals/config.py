import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jinja2 import StrictUndefined, Template, TemplateError
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from llmevals.provider import Effort, default_model
from llmevals.scorers import build_scorer

# Current Claude models return a 400 for these, so fail at load time with a hint instead of
# letting every case in the run error out.
UNSUPPORTED_PARAMS = ("temperature", "top_p", "top_k")

# Prompts are plain text, not HTML, so no autoescaping. StrictUndefined turns a misspelt
# variable into an error instead of an empty string in the prompt. The sandbox keeps a template
# to text: in a plain Environment it can reach Python's os module and run commands, and suites
# are rendered as soon as they load, which in CI is often a file from someone's pull request.
_jinja = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)


class _SuiteLoader(yaml.SafeLoader):
    """Refuses a key that is given twice, and keeps some unquoted values as the text they look like.

    Plain YAML takes the last of two equal keys without a word, so a second `cases:` or `expected:`
    would hide the first.

    YAML would turn 2026-03-04 into a date object, which never equals the string in a model's
    reply and can't be written to the JSON reports. PyYAML also follows YAML 1.1, where yes, no,
    on and off are booleans, so `expected: yes` could never match a model that answers "yes".
    There 12:30 is 750 (a number in base 60), 01234 is 668 (in base 8), and +92 loses its plus,
    which breaks times, postcodes, order numbers and phone numbers, in the prompt too.
    """

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)
        lines: dict[str, int] = {}
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode) and key.value != "<<":
                line = key.start_mark.line + 1
                if key.value in lines:
                    where = f"on lines {lines[key.value]} and {line}"
                    raise yaml.composer.ComposerError(
                        problem=f"'{key.value}' is given twice, {where}"
                    )
                lines[key.value] = line
        return node


_BOOL_TAG = "tag:yaml.org,2002:bool"
_INT_TAG = "tag:yaml.org,2002:int"
_FLOAT_TAG = "tag:yaml.org,2002:float"
_SuiteLoader.yaml_implicit_resolvers = {
    first_char: [
        (tag, regex)
        for tag, regex in resolvers
        if tag not in (_BOOL_TAG, _INT_TAG, _FLOAT_TAG, "tag:yaml.org,2002:timestamp")
    ]
    for first_char, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_SuiteLoader.add_implicit_resolver(
    _BOOL_TAG, re.compile("^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_SuiteLoader.add_implicit_resolver(
    _INT_TAG,
    re.compile("^-?(?:0|[1-9][0-9_]*|0b[01_]+|0x[0-9a-fA-F_]+)$"),
    list("-0123456789"),
)
_SuiteLoader.add_implicit_resolver(
    _FLOAT_TAG,
    re.compile(
        r"^(?:(?:-?(?:0|[1-9][0-9_]*)\.[0-9_]*|\.[0-9][0-9_]*)(?:[eE][-+][0-9]+)?"
        r"|-?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-.0123456789"),
)


class SuiteError(Exception):
    """A suite file could not be loaded. The message is written for the person running the CLI."""


@lru_cache(maxsize=256)
def _compile(source: str) -> Template:
    return _jinja.from_string(source)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Variant(_Strict):
    name: str
    template: str
    system: str | None = None

    @field_validator("template", "system")
    @classmethod
    def _must_compile(cls, source: str | None) -> str | None:
        if source is not None:
            try:
                _compile(source)
            except TemplateError as exc:
                raise ValueError(f"template syntax error: {exc}") from exc
        return source

    def render(self, variables: dict[str, Any]) -> tuple[str | None, str]:
        system = _compile(self.system).render(variables) if self.system else None
        return system, _compile(self.template).render(variables)


class Case(_Strict):
    id: str
    vars: dict[str, Any] = Field(default_factory=dict)
    expected: Any = None
    tags: list[str] = Field(default_factory=list)


class ScorerSpec(_Strict):
    type: str
    name: str | None = None
    pass_at: float | None = Field(default=None, ge=0, le=1)
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.name or self.type


class Suite(_Strict):
    name: str
    description: str = ""
    model: str | None = None
    effort: Effort = "medium"
    max_tokens: int = Field(default=4096, gt=0)
    threshold: float = Field(default=0.8, ge=0, le=1)
    variants: list[Variant] = Field(min_length=1)
    cases: list[Case] = Field(min_length=1)
    scorers: list[ScorerSpec] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _reject_sampling_params(cls, data: Any) -> Any:
        if isinstance(data, dict):
            present = [key for key in UNSUPPORTED_PARAMS if key in data]
            if present:
                raise ValueError(
                    f"{', '.join(present)} cannot be set on current Claude models; "
                    "use 'effort' to trade quality for speed and cost"
                )
        return data

    @model_validator(mode="after")
    def _cross_checks(self) -> "Suite":
        for what, names in (
            ("variant name", [v.name for v in self.variants]),
            ("case id", [c.id for c in self.cases]),
            ("scorer name", [s.label for s in self.scorers]),
        ):
            dupes = sorted(n for n, count in Counter(names).items() if count > 1)
            if dupes:
                raise ValueError(f"duplicate {what}(s): {', '.join(dupes)}")

        # Render everything once so a typo in a template variable surfaces now, not mid-run.
        for variant in self.variants:
            for case in self.cases:
                try:
                    variant.render(case.vars)
                except TemplateError as exc:
                    raise ValueError(f"variant '{variant.name}', case '{case.id}': {exc}") from exc

        for spec in self.scorers:
            scorer = build_scorer(spec.type, spec.params)
            if scorer.requires_expected:
                missing = [c.id for c in self.cases if c.expected is None]
                if missing:
                    raise ValueError(
                        f"scorer '{spec.label}' needs 'expected' on every case; "
                        f"missing on: {', '.join(missing)}"
                    )
            for case in self.cases:
                problem = scorer.expected_problem(case.expected)
                if problem:
                    raise ValueError(f"scorer '{spec.label}', case '{case.id}': {problem}")
        return self

    def resolve_model(self, override: str | None = None) -> str:
        return override or self.model or default_model()


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    try:
        # _SuiteLoader is a SafeLoader, so this builds plain data only.
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_SuiteLoader)
    except OSError as exc:
        raise SuiteError(f"cannot read {path}: {exc.strerror}") from exc
    except UnicodeDecodeError as exc:
        raise SuiteError(f"{path} is not UTF-8 text; save it as UTF-8 and try again") from exc
    except yaml.YAMLError as exc:
        raise SuiteError(f"{path}: invalid YAML\n{exc}") from exc
    if not isinstance(data, dict):
        raise SuiteError(f"{path}: expected a mapping at the top level")

    try:
        return Suite.model_validate(data)
    except ValidationError as exc:
        lines = [f"{path}: invalid suite"]
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "suite"
            message = error["msg"].removeprefix("Value error, ")
            lines.append(f"  - {location}: {message}")
        raise SuiteError("\n".join(lines)) from None
