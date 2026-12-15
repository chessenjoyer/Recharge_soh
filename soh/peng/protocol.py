"""Preserve experiment settings and validation choices across resumed runs."""

import json


def locked(path, record):
    """Write a JSON record atomically; reject an incompatible existing record."""
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Protocol changed: use a fresh output directory ({path})")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
