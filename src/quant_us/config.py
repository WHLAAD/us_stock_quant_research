from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - depends on local runtime packages.
    yaml = None


def _parse_scalar(raw: str) -> Any:
    value = raw.strip().strip('"').strip("'")
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "none", "~"}:
        return None
    try:
        if any(char in value for char in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _simple_yaml_load(text: str) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    current_section: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("-"):
            continue
        if not line.startswith(" "):
            key, separator, value = line.partition(":")
            if not separator:
                continue
            key = key.strip()
            if value.strip():
                raw[key] = _parse_scalar(value)
                current_section = None
            else:
                raw[key] = {}
                current_section = key
            continue
        if current_section and ":" in line:
            key, value = line.strip().split(":", 1)
            if value.strip():
                section = raw.setdefault(current_section, {})
                if isinstance(section, dict):
                    section[key.strip()] = _parse_scalar(value)
    return raw


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        text = Path(path).read_text(encoding="utf-8")
        raw = yaml.safe_load(text) if yaml is not None else _simple_yaml_load(text)
        raw = raw or {}
        return cls(raw=raw)

    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"Config section '{name}' must be a mapping.")
        return value
