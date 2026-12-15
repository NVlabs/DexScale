"""Small, explicit overlays for a replacement learner's training settings."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def load_overrides(path: str, allowed: frozenset[str]) -> dict[str, Any]:
    """Read a YAML mapping and reject every path the learner has not declared."""
    with Path(path).open(encoding="utf-8") as stream:
        overrides = yaml.safe_load(stream)
    if not isinstance(overrides, dict):
        raise ValueError("learner_config must contain a YAML mapping of training overrides")

    def validate(fields: Mapping, prefix: str = "") -> None:
        for key, value in fields.items():
            if not isinstance(key, str):
                raise ValueError("learner_config keys must be strings")
            name = f"{prefix}.{key}" if prefix else key
            if name in allowed:
                continue
            if (isinstance(value, Mapping) and value
                    and any(path.startswith(name + ".") for path in allowed)):
                validate(value, name)
            else:
                raise ValueError(f"learner_config cannot change {name!r}; this learner permits only "
                                 f"these training fields: {sorted(allowed)}")

    validate(overrides)
    return overrides


def merge_overrides(config: Mapping, overrides: Mapping) -> dict:
    """Copy edited mapping branches; leave injected runtime objects untouched."""
    result = dict(config)
    for key, value in overrides.items():
        previous = result.get(key)
        result[key] = (merge_overrides(previous, value)
                       if isinstance(previous, Mapping) and isinstance(value, Mapping)
                       else value)
    return result


def overrides_digest(overrides: Mapping) -> str:
    """Compare validated overlay contents across nodes before stopping learners."""
    return hashlib.sha256(json.dumps(overrides, sort_keys=True, allow_nan=False).encode()).hexdigest()


def connection_config(config: Mapping, training_fields: frozenset[str], prefix: str = "") -> dict:
    """Keep all declarations except the learner's explicit training-only fields."""
    result = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key
        if name not in training_fields:
            result[key] = (connection_config(value, training_fields, name)
                           if isinstance(value, Mapping) else value)
    return result
