"""Explicit source dates are parsed without filling in missing information."""

from utils.local_time import extract_dates


def test_extract_dates_normalizes_explicit_dates_and_rejects_invalid_ones():
    text = "Published October 23, 2026; updated 24 Oct 2026 and 2026-10-25. Invalid: 2026-02-30."
    assert extract_dates(text) == ["2026-10-23", "2026-10-24", "2026-10-25"]


def test_extract_dates_never_infers_missing_year():
    assert extract_dates("Published October 23, updated 24 Oct.") == []
