"""Robust model-output parsers for RFbench reward functions."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np


def strip_markdown_fence(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"^```(?:json|python|text|svg|xml)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = strip_markdown_fence(text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(text[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def parse_binary_grid(text: str) -> np.ndarray | None:
    text = strip_markdown_fence(text)
    rows = []
    for raw in text.splitlines():
        line = re.sub(r"[^01]", "", raw)
        if line:
            rows.append(line)
    if len(rows) != 16 or any(len(r) != 16 for r in rows):
        return None
    return np.asarray([[1 if ch == "1" else 0 for ch in row] for row in rows], dtype=np.uint8)


def parse_response_type(text: str) -> str | None:
    obj = extract_json_object(text)
    if obj and "response_type" in obj:
        return str(obj["response_type"]).strip()
    return None


def parse_category_features(text: str) -> dict[str, Any] | None:
    obj = extract_json_object(text)
    if not obj or "category" not in obj:
        return None
    features = obj.get("detected_features", {})
    if not isinstance(features, dict):
        features = {}
    return {"category": str(obj["category"]).strip(), "detected_features": features}


def parse_task5_output(text: str) -> dict[str, Any] | None:
    obj = extract_json_object(text)
    if not obj:
        return None
    needs = str(obj.get("needs_improvement", "")).strip().lower()
    if needs not in {"yes", "no"}:
        return None
    improved = obj.get("improved_design", [])
    if isinstance(improved, str):
        improved_design = [line.strip() for line in improved.splitlines() if line.strip()]
    elif isinstance(improved, list):
        improved_design = [str(x).strip() for x in improved if str(x).strip()]
    else:
        improved_design = []
    return {
        "needs_improvement": needs,
        "improved_design": improved_design,
        "reasoning": str(obj.get("reasoning", "")),
    }


def parse_sparam_segment(text: str) -> dict[str, Any] | None:
    obj = extract_json_object(text)
    if not obj:
        return None
    if "frequency_ghz" not in obj:
        return None
    if "s_real" not in obj or "s_imag" not in obj:
        return None
    return obj

