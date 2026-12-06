"""Conservative concrete subprogram bounds from llvm-dwarfdump --show-form.

Only contiguous low_pc/high_pc definitions are supported. Inline DIEs, abstract
origins, accelerator names and neighboring symbols never establish native ends.
"""
from __future__ import annotations

import re


_DIE = re.compile(r"^0x[0-9a-fA-F]+:\s+(DW_TAG_\w+|NULL)\b", re.MULTILINE)
_ATTRIBUTE = re.compile(r"^\s+DW_AT_(\w+)\s+\[(DW_FORM_\w+)\]\s*\((.*)", re.MULTILINE)
_NUMBER = re.compile(r"(0x[0-9a-fA-F]+|[0-9]+)\)\s*$")


def concrete_subprogram_ranges(text: str, executable_ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Reject unsupported/ambiguous native ranges; never infer missing bounds."""
    ranges = []
    previous = None

    def consume(tag: str, body: str) -> None:
        if tag != "DW_TAG_subprogram":
            return
        attributes = {}
        for match in _ATTRIBUTE.finditer(body):
            name, form, value = match.groups()
            if name in attributes:
                raise ValueError("Duplicate DWARF subprogram attribute")
            attributes[name] = (form, value)
        if "ranges" in attributes:
            raise ValueError("Noncontiguous DWARF subprogram ranges are unsupported")
        if "low_pc" not in attributes and "high_pc" not in attributes:
            return  # Declaration or abstract/inlined-only origin, not native code.
        if "declaration" in attributes:
            raise ValueError("DWARF declaration cannot prove concrete native bounds")
        if "low_pc" not in attributes or "high_pc" not in attributes:
            raise ValueError("Incomplete DWARF concrete subprogram bounds")
        low_form, low_text = attributes["low_pc"]
        high_form, high_text = attributes["high_pc"]
        low_match, high_match = _NUMBER.fullmatch(low_text), _NUMBER.fullmatch(high_text)
        if low_form != "DW_FORM_addr" or not low_match or not high_match:
            raise ValueError("Unsupported DWARF concrete address encoding")
        low = int(low_match.group(1), 0 if low_match.group(1).startswith("0x") else 10)
        high = int(high_match.group(1), 0 if high_match.group(1).startswith("0x") else 10)
        if high_form in ("DW_FORM_data1", "DW_FORM_data2", "DW_FORM_data4", "DW_FORM_data8", "DW_FORM_udata"):
            high += low
        elif high_form != "DW_FORM_addr":
            raise ValueError("Unsupported DWARF high_pc encoding")
        if low >= high or not any(start <= low < high <= end for start, end in executable_ranges):
            raise ValueError("DWARF subprogram bounds are empty or outside executable sections")
        ranges.append((low, high))

    for match in _DIE.finditer(text):
        if previous is not None:
            consume(previous.group(1), text[previous.end():match.start()])
        previous = match
    if previous is not None:
        consume(previous.group(1), text[previous.end():])
    ranges.sort()
    for left, right in zip(ranges, ranges[1:]):
        if right[0] < left[1]:
            raise ValueError("Overlapping or duplicate concrete DWARF subprogram ranges")
    if not ranges:
        raise ValueError("No supported concrete DWARF subprogram ranges")
    return ranges
