"""Shared source-boundary helpers preserve original text and table structure."""

from utils.source_text import sentence_spans, table_records


def test_sentence_spans_preserve_prose_and_complete_table_rows():
    text = "First sentence. Second sentence.\nName | Value\nWidget | 42\nLast sentence."
    assert [text[start:end] for start, end in sentence_spans(text)] == [
        "First sentence.",
        "Second sentence.",
        "Name | Value",
        "Widget | 42",
        "Last sentence.",
    ]


def test_table_records_keep_repeated_groups_and_report_ambiguous_columns():
    rows = table_records(["Name", "Price", "Name", "Price"], ["A", "10", "B", "20"])
    assert [row["columns"] for row in rows] == [
        {"Name": "A", "Price": "10"},
        {"Name": "B", "Price": "20"},
    ]
    assert table_records(["Name", "Name"], ["A"]) == [{
        "headers": ["Name", "Name"],
        "cells": ["A"],
        "relationship_status": "ambiguous columns; no relationships inferred",
    }]
