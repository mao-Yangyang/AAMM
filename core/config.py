from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict


def load_config(config_file: str) -> Dict[str, Any]:
    """Load a YAML config, falling back to a small parser when PyYAML is absent."""

    path = Path(config_file)
    try:
        import yaml  # type: ignore

        with path.open("r", encoding="utf-8") as f:
            return yaml.load(f, Loader=yaml.FullLoader)
    except ModuleNotFoundError:
        return _load_simple_yaml(path)


def _load_simple_yaml(path: Path) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack = [(-1, root)]

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip()
            if not line.strip() or line.lstrip().startswith("#"):
                continue

            line = _strip_comment(line)
            if not line.strip():
                continue

            indent = len(line) - len(line.lstrip(" "))
            stripped = line.strip()
            key, sep, value = stripped.partition(":")
            if sep == "":
                raise ValueError(f"Unsupported config line in {path}: {raw_line.rstrip()}")

            while indent <= stack[-1][0]:
                stack.pop()

            parent = stack[-1][1]
            key = key.strip()
            value = value.strip()
            if value == "":
                child: Dict[str, Any] = {}
                parent[key] = child
                stack.append((indent, child))
            else:
                parent[key] = _parse_scalar(value)

    return root


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            return line[:index].rstrip()
    return line


def _parse_scalar(value: str) -> Any:
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"none", "null"}:
        return None

    if value.startswith("[") and value.endswith("]"):
        return ast.literal_eval(value)
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return ast.literal_eval(value)

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value

