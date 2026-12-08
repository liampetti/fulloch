"""Helpers for preserving sentence and table boundaries in retrieved text."""

import re


def _prose_spans(text: str):
    """Yield offsets into the original text without normalizing it."""
    start = 0
    for match in re.finditer(r"[.!?](?=\s+(?:[A-Z0-9\"'(]|\n)|\s*$)|\n+", text):
        end = match.end()
        left = start
        while left < end and text[left].isspace():
            left += 1
        right = end
        while right > left and text[right - 1].isspace():
            right -= 1
        if right > left:
            yield left, right
        start = end
    left = start
    while left < len(text) and text[left].isspace():
        left += 1
    if left < len(text):
        yield left, len(text.rstrip())


def sentence_spans(text: str):
    """Keep table rows whole and separate from surrounding prose."""
    cursor = 0
    for row in re.finditer(r"^.*\|.*$", text, re.M):
        for start, end in _prose_spans(text[cursor:row.start()]):
            yield cursor + start, cursor + end
        left = row.start() + len(row[0]) - len(row[0].lstrip())
        right = row.end() - len(row[0]) + len(row[0].rstrip())
        if right > left:
            yield left, right
        cursor = row.end()
    for start, end in _prose_spans(text[cursor:]):
        yield cursor + start, cursor + end


def table_records(headers: list[str], cells: list[str]) -> list[dict]:
    """Map explicit repeated column groups without guessing missing cells."""
    width = len(headers)
    if not width:
        return [{"headers": [], "cells": cells, "relationship_status": "headers unavailable"}]
    if any(not header.strip() for header in headers):
        return [{"headers": headers, "cells": cells,
                 "relationship_status": "incomplete headers; no relationships inferred"}]
    for size in range(1, len(headers) + 1):
        if len(headers) % size == 0 and headers == headers[:size] * (len(headers) // size):
            width = size
            break
    if len(cells) != len(headers) or len(set(headers[:width])) != width:
        return [{"headers": headers, "cells": cells, "relationship_status": "ambiguous columns; no relationships inferred"}]
    return [{"columns": dict(zip(headers[:width], cells[start:start + width], strict=True)),
             "column_group": start // width, "headers": headers[:width], "cells": cells[start:start + width]}
            for start in range(0, len(cells), width)]
