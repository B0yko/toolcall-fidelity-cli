"""The frozen prompt set: tools, prompts, expected calls, and the request each prompt becomes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker, SchemaError
from referencing.exceptions import Unresolvable

from .normalize import StrictJSONError, strict_loads

PROMPT_FILES = ("meta.json", "toolbox.json", "prompts.jsonl")
DEFAULT_SET = "v1"


class PromptSetError(ValueError):
    """The prompt set on disk is malformed or inconsistent."""


@dataclass(frozen=True)
class Prompt:
    id: str
    category: str
    tools: tuple[str, ...]
    messages: tuple[dict[str, Any], ...]
    expected_calls: tuple[dict[str, Any], ...]
    loose_keys: tuple[str, ...]
    probe: str


@dataclass(frozen=True)
class PromptSet:
    name: str
    version: str
    sha256: str
    system_prompt: str
    tools: dict[str, dict[str, Any]]
    prompts: tuple[Prompt, ...]
    categories: dict[str, str] = field(default_factory=dict)

    def by_id(self) -> dict[str, Prompt]:
        return {p.id: p for p in self.prompts}

    def tool_schema(self, name: str) -> dict[str, Any] | None:
        tool = self.tools.get(name)
        if tool is None:
            return None
        params: dict[str, Any] = tool["function"]["parameters"]
        return params

    def request_messages(self, prompt: Prompt) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self.system_prompt}, *prompt.messages]

    def request_tools(self, prompt: Prompt) -> list[dict[str, Any]]:
        return [self.tools[name] for name in prompt.tools]


def builtin_dir(name: str = DEFAULT_SET) -> Path:
    """Directory of a prompt set shipped inside the package."""
    root = resources.files("toolcall_fidelity").joinpath("data", "prompts", name)
    return Path(str(root))


def set_sha256(directory: Path) -> str:
    """Hash of the three prompt-set files in a fixed order; it names the frozen set in a run."""
    digest = hashlib.sha256()
    for fname in PROMPT_FILES:
        digest.update(fname.encode())
        digest.update(b"\0")
        digest.update((directory / fname).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


_TEXT = {"type": "string", "pattern": r"\S"}
_NAMES = {"type": "array", "items": _TEXT, "uniqueItems": True}
_META = Draft202012Validator(
    {
        "type": "object",
        "required": ["name", "version", "system_prompt"],
        "properties": {
            "name": _TEXT,
            "version": _TEXT,
            "system_prompt": {"type": "string"},
            "categories": {"type": "object", "additionalProperties": {"type": "string"}},
        },
    }
)
_TOOLBOX = Draft202012Validator(
    {
        "type": "object",
        "required": ["tools"],
        "properties": {
            "tools": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["function", "type"],
                    "properties": {
                        "type": {"const": "function"},
                        "function": {
                            "type": "object",
                            "required": ["name", "parameters"],
                            "properties": {"name": _TEXT, "parameters": {"type": "object"}},
                        },
                    },
                },
            }
        },
    }
)
_PROMPT = Draft202012Validator(
    {
        "type": "object",
        "required": ["id", "category", "tools", "messages"],
        "properties": {
            "id": _TEXT,
            "category": _TEXT,
            "tools": {**_NAMES, "minItems": 1},
            "probe": {"type": "string"},
            "messages": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["role"],
                    "properties": {"role": {"enum": ["user", "assistant", "tool"]}},
                },
            },
            "expect": {
                "type": "object",
                "properties": {
                    "loose_keys": _NAMES,
                    "calls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["name", "arguments"],
                            "properties": {"name": _TEXT, "arguments": {"type": "object"}},
                        },
                    },
                },
            },
        },
    }
)


def _object(text: str, where: str, validator: Draft202012Validator) -> dict[str, Any]:
    try:
        data = strict_loads(text, replay=True)
    except StrictJSONError as err:
        raise PromptSetError(f"{where}: {err}") from err
    error = next(validator.iter_errors(data), None)
    if error is not None:
        field = "/".join(map(str, error.absolute_path)) or "(root)"
        raise PromptSetError(f"{where}: {field} failed {error.validator} validation")
    assert isinstance(data, dict)
    return data


def _check_references(value: Any) -> None:
    # Network and file references would make the frozen set depend on external state.
    if isinstance(value, dict):
        for key, child in value.items():
            if (
                key in {"$ref", "$dynamicRef"}
                and isinstance(child, str)
                and not child.startswith("#")
            ):
                raise PromptSetError("toolbox.json: external schema references are not supported")
            _check_references(child)
    elif isinstance(value, list):
        for child in value:
            _check_references(child)


def load(directory: Path | None = None) -> PromptSet:
    """Load and validate a prompt set directory (default: the built-in v1)."""
    directory = directory or builtin_dir()
    for fname in PROMPT_FILES:
        if not (directory / fname).is_file():
            raise PromptSetError(f"{directory}: missing {fname}")
    meta = _object((directory / "meta.json").read_text("utf-8"), "meta.json", _META)
    toolbox = _object((directory / "toolbox.json").read_text("utf-8"), "toolbox.json", _TOOLBOX)
    tools: dict[str, dict[str, Any]] = {}
    for tool in toolbox["tools"]:
        name = tool["function"]["name"]
        if name in tools:
            raise PromptSetError(f"duplicate tool {name!r}")
        parameters = tool["function"]["parameters"]
        _check_references(parameters)
        try:
            Draft202012Validator.check_schema(parameters)
        except (SchemaError, RecursionError) as err:
            raise PromptSetError(f"toolbox.json: invalid parameter schema for {name!r}") from err
        tools[name] = tool
    prompts: list[Prompt] = []
    seen: set[str] = set()
    lines = (directory / "prompts.jsonl").read_text(encoding="utf-8").split("\n")
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        raw = _object(line, f"prompts.jsonl:{lineno}", _PROMPT)
        pid = raw["id"]
        if pid in seen:
            raise PromptSetError(f"prompts.jsonl:{lineno}: duplicate id {pid!r}")
        seen.add(pid)
        missing = [t for t in raw["tools"] if t not in tools]
        if missing:
            raise PromptSetError(f"{pid}: unknown tools {missing}")
        expect = raw.get("expect", {})
        prompts.append(
            Prompt(
                id=pid,
                category=raw["category"],
                tools=tuple(raw["tools"]),
                messages=tuple(raw["messages"]),
                expected_calls=tuple(expect.get("calls", [])),
                loose_keys=tuple(expect.get("loose_keys", [])),
                probe=raw.get("probe", ""),
            )
        )
    if not prompts:
        raise PromptSetError("prompts.jsonl: no prompts found")
    pset = PromptSet(
        name=meta["name"],
        version=meta["version"],
        sha256=set_sha256(directory),
        system_prompt=meta["system_prompt"],
        tools=tools,
        prompts=tuple(prompts),
        categories=dict(meta.get("categories", {})),
    )
    problems = validate(pset)
    if problems:
        raise PromptSetError("; ".join(problems[:5]))
    return pset


def validate(pset: PromptSet) -> list[str]:
    """Consistency problems of a loaded set: expected calls must be offered and schema-valid."""
    problems: list[str] = []
    for prompt in pset.prompts:
        if any(m.get("role") == "system" for m in prompt.messages):
            problems.append(f"{prompt.id}: messages must not contain a system message")
        for call in prompt.expected_calls:
            name = call["name"]
            if name not in prompt.tools:
                problems.append(f"{prompt.id}: expected tool {name!r} is not offered")
                continue
            schema = pset.tool_schema(name) or {}
            validator = Draft202012Validator(schema, format_checker=FormatChecker())
            try:
                for err in validator.iter_errors(call["arguments"]):
                    problems.append(
                        f"{prompt.id}: expected {name} arguments invalid: {err.message}"
                    )
            except (Unresolvable, RecursionError) as err:
                raise PromptSetError(f"{prompt.id}: invalid schema reference for {name}") from err
    return problems


def summary_lines(pset: PromptSet) -> list[str]:
    counts: dict[str, int] = {}
    for p in pset.prompts:
        counts[p.category] = counts.get(p.category, 0) + 1
    lines = [
        f"{pset.name} {pset.version}  sha256 {pset.sha256[:16]}",
        f"{len(pset.prompts)} prompts, {len(pset.tools)} tools",
    ]
    width = max(len(c) for c in counts) if counts else 0
    for cat in sorted(counts):
        lines.append(f"  {cat:<{width}}  {counts[cat]:>3}  {pset.categories.get(cat, '')}".rstrip())
    return lines
