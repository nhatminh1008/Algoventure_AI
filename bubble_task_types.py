"""Versioned, response-independent question IDs for the supported Bubble domain.

The learner model remains standard simpleKT. This module defines which pre-action
boards represent the same question type; it does not compute predictions.
"""
from __future__ import annotations

import hashlib
import json

QUESTION_ENCODING = "bubble-task-type-v1"
SUPPORTED_LENGTHS = (5, 7, 8)


def task_descriptor(before: dict) -> tuple[int, str, str, str]:
    if not isinstance(before, dict) or not isinstance(before.get("items"), list):
        raise ValueError("A Bubble board needs an item list")
    items = before["items"]
    n = len(items)
    if n not in SUPPORTED_LENGTHS:
        raise ValueError("Unsupported Bubble board length")
    values = []
    for item in items:
        if not isinstance(item, dict) or type(item.get("value")) is not int or not -99 <= item["value"] <= 99:
            raise ValueError("Bubble values must be integers in -99..99")
        values.append(item["value"])
    if len(set(values)) != n:
        raise ValueError("Duplicate values are outside the trained Bubble domain")
    pair, end, pass_number = (before.get(key) for key in ("pair", "end", "pass"))
    if (any(type(value) is not int for value in (pair, end, pass_number))
            or not 0 <= pair < end < n or not 1 <= pass_number < n):
        raise ValueError("Invalid Bubble position")
    if values[pair] <= values[pair + 1]:
        raise ValueError("The current pair is not a learner swap opportunity")
    inversions = sum(values[i] > values[j] for i in range(n) for j in range(i + 1, n))
    return (n, "initial" if pass_number == 1 else "later",
            "left" if 2 * pair <= end else "right",
            "low" if 4 * inversions <= n * (n - 1) else "high")


def question_id(before: dict) -> str:
    canonical = json.dumps(task_descriptor(before), separators=(",", ":"), ensure_ascii=True)
    return QUESTION_ENCODING + ":" + hashlib.sha256(canonical.encode("ascii")).hexdigest()
