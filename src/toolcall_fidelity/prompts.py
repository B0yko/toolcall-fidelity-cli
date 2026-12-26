"""The frozen prompt set: tools, prompts, expected calls, and the request each prompt becomes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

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


def load(directory: Path | None = None) -> PromptSet:
    """Load and validate a prompt set directory (default: the built-in v1)."""
    directory = directory or builtin_dir()
    for fname in PROMPT_FILES:
        if not (directory / fname).is_file():
            raise PromptSetError(f"{directory}: missing {fname}")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    toolbox = json.loads((directory / "toolbox.json").read_text(encoding="utf-8"))
    tools: dict[str, dict[str, Any]] = {}
    for tool in toolbox["tools"]:
        name = tool["function"]["name"]
        if name in tools:
            raise PromptSetError(f"duplicate tool {name!r}")
        Draft202012Validator.check_schema(tool["function"]["parameters"])
        tools[name] = tool
    prompts: list[Prompt] = []
    seen: set[str] = set()
    lines = (directory / "prompts.jsonl").read_text(encoding="utf-8").split("\n")
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        raw = json.loads(line)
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
            for err in validator.iter_errors(call["arguments"]):
                problems.append(f"{prompt.id}: expected {name} arguments invalid: {err.message}")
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
