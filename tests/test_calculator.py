"""Tests for tools/calculator.py — the local calculator / date / unit tools.

These run pure Python (simpleeval / pint / dateutil), no models, so no
stubbing is needed. Covers arithmetic + sandbox safety, speech-friendly
number formatting across magnitudes, date maths, and unit conversion.
"""

from datetime import date

import pytest

from tools.calculator import (
    _calendar_reference,
    _fmt_number,
    _parse_date,
    calculate,
    convert_units,
    date_of,
    days_between,
    has_relative_calendar_reference,
    parse_nested_days_between,
)


class TestCalculate:
    def test_basic_arithmetic(self):
        assert calculate("3 * 8 + 7") == "That comes to 31."

    def test_percentage_phrasing(self):
        assert calculate("15% of 340") == "That comes to 51."

    def test_function_and_rounding(self):
        # sqrt(2) rounds to 2 dp.
        assert calculate("sqrt(2)") == "That comes to 1.41."

    @pytest.mark.parametrize("expression,expected", [
        ("gcd(8,4)", "That comes to 4."),
        ("max(1, 2)", "That comes to 2."),
        ("pow(2,3)", "That comes to 8."),
        ("round(1.234, 2)", "That comes to 1.23."),
        ("1,234 + 2", "That comes to 1236."),
        ("(1,234 + 2) * 2", "That comes to 2472."),
        ("gcd(1,234)", "That comes to 1."),
    ])
    def test_argument_commas_and_thousands_separators(self, expression, expected):
        assert calculate(expression) == expected

    @pytest.mark.parametrize("expression", [
        'days_between("2026-11-08", "2026-12-25")',
        'days_between("today", "2026-12-25")',
        'days_between("today", __import__("os"))',
        '1 + days_between("today", "2026-12-25")',
        'days_between "today", "2026-12-25"',
    ])
    def test_nested_tool_call_never_becomes_a_successful_date(self, expression):
        result = calculate(expression)
        assert result.startswith("Reactive question:")
        assert "Call days_between directly" in result

    def test_divide_by_zero_is_friendly(self):
        assert "dividing by zero" in calculate("1/0")

    def test_sandbox_blocks_code(self):
        # simpleeval must not execute attribute/name access into Python.
        out = calculate("__import__('os').system('echo hi')")
        assert out.startswith("Reactive question:")

    def test_empty_expression_asks(self):
        assert calculate("   ").startswith("Reactive question:")

    def test_iso_date_offsets_bypass_arithmetic_evaluation(self):
        assert calculate("2026-08-28 + 24 hours") == "Calendar date: 2026-08-29."


class TestFormatNumber:
    def test_integer_stays_whole(self):
        assert _fmt_number(51) == "51"
        assert _fmt_number(100.0) == "100"

    def test_two_decimal_places(self):
        assert _fmt_number(8.0467) == "8.05"
        assert _fmt_number(1 / 3) == "0.33"

    def test_scale_words_for_large(self):
        assert _fmt_number(1_234_567) == "1.23 million"
        assert _fmt_number(1_234_567_000) == "1.23 billion"
        assert _fmt_number(-1_234_567) == "-1.23 million"

    def test_scientific_for_tiny(self):
        assert _fmt_number(0.00012) == "1.2 times ten to the power of minus 4"

    def test_scientific_for_huge(self):
        assert "times ten to the power of 15" in _fmt_number(1.0995e15)

    def test_small_decimal_keeps_significance(self):
        # 2 dp would round this to zero; sig-figs keep it.
        assert _fmt_number(0.0033) == "0.0033"

    def test_zero(self):
        assert _fmt_number(0) == "0"


class TestDays:
    @pytest.mark.parametrize("expression,expected", [
        ('days_between("2026-11-08", "2026-12-25")', ("2026-11-08", "2026-12-25")),
        (" days_between('today', '2026-12-25') ", ("today", "2026-12-25")),
        ('days_between("yesterday", "tomorrow")', ("yesterday", "tomorrow")),
    ])
    def test_parse_nested_days_between(self, expression, expected):
        assert parse_nested_days_between(expression) == expected

    @pytest.mark.parametrize("expression", [
        'days_between("today", "2026-02-30")',
        'days_between("today", "Christmas")',
        'days_between("today", __import__("os"))',
        'days_between("today", "2026-12-25", "extra")',
        'days_between(date_a="today", date_b="2026-12-25")',
        'days_between("today", "2026-12-25") + 1',
        'other.days_between("today", "2026-12-25")',
        'days_between("today", "2026-12-25")' + " " * 257,
    ])
    def test_nested_parser_rejects_invalid_or_nonliteral_calls(self, expression):
        assert parse_nested_days_between(expression) is None

    def test_relative_dates_use_application_timezone(self, monkeypatch):
        import tools.calculator as calculator

        monkeypatch.setattr(calculator._local_time, "today", lambda: date(2026, 6, 14))

        assert _parse_date("today").isoformat() == "2026-06-14"
        assert _parse_date("tomorrow").isoformat() == "2026-06-15"

    def test_days_between_exact(self):
        assert days_between("2026-01-01", "2026-01-11") == (
            "There are 10 days between those two dates."
        )

    def test_same_day(self):
        assert days_between("2026-06-10", "2026-06-10") == "Those are the same day."

    def test_singular_day(self):
        assert "1 day between" in days_between("2026-06-10", "2026-06-11")

    def test_bad_date_asks(self):
        assert days_between("not-a-date", "2026-06-10").startswith("Reactive question:")


class TestRelativeCalendar:
    def test_resolves_week_month_year_and_offset_ranges(self, monkeypatch):
        import tools.calculator as calculator

        monkeypatch.setattr(calculator._local_time, "today", lambda: date(2026, 8, 27))

        assert _calendar_reference("next week") == (date(2026, 8, 31), date(2026, 9, 6))
        assert _calendar_reference("next month") == (date(2026, 9, 1), date(2026, 9, 30))
        assert _calendar_reference("next year") == (date(2027, 1, 1), date(2027, 12, 31))
        assert _calendar_reference("in 3 months") == (date(2026, 11, 27), date(2026, 11, 27))
        assert _calendar_reference("next Monday") == (date(2026, 8, 31), date(2026, 8, 31))
        assert _calendar_reference("last week") == (date(2026, 8, 17), date(2026, 8, 23))

    def test_calculate_returns_calendar_constraints(self, monkeypatch):
        import tools.calculator as calculator

        monkeypatch.setattr(calculator._local_time, "today", lambda: date(2026, 8, 27))

        assert calculate("find options next month") == "Calendar range: 2026-09-01 through 2026-09-30."
        assert calculate("remind me in 3 days") == "Calendar date: 2026-08-30."
        assert has_relative_calendar_reference("compare options next year") is True
        assert has_relative_calendar_reference("play the next song") is False


class TestDateOf:
    def test_resolves_to_correct_weekday(self):
        # The whole point of the tool: the resolved date must be that weekday.
        assert date_of("Sunday", "next").startswith("That falls on Sunday ")
        assert date_of("thursday", "this").startswith("That falls on Thursday ")

    def test_unknown_weekday_asks(self):
        assert date_of("blursday").startswith("Reactive question:")

    def test_resolves_relative_and_iso_dates(self, monkeypatch):
        monkeypatch.setattr("tools.calculator._local_time.today", lambda: date(2026, 12, 31))
        assert date_of("tomorrow") == "That falls on Friday 1 January 2027."
        assert date_of("2026-12-05") == "That falls on Saturday 5 December 2026."
        assert date_of("2026-02-30").startswith("Reactive question:")


class TestConvertUnits:
    def test_length(self):
        assert convert_units(5, "miles", "kilometres") == "5 miles is 8.05 kilometres."

    def test_temperature_offset(self):
        assert convert_units(20, "celsius", "fahrenheit") == "20 celsius is 68 fahrenheit."

    def test_uk_gallon_default(self, monkeypatch):
        import tools.calculator as calculator
        from utils.locale import HouseholdLocale

        monkeypatch.setattr(
            calculator, "household_locale", lambda: HouseholdLocale("Europe/London", "GB", "GBP", "miles", "celsius", "imperial")
        )

        # UK gallon ≈ 4.546 L → 3 gal ≈ 13.64 L.
        assert convert_units(3, "gallons", "litres") == "3 gallons is 13.64 litres."

    def test_us_gallon_opt_in(self):
        # US gallon ≈ 3.785 L → 3 gal ≈ 11.36 L.
        assert convert_units(3, "US gallons", "litres") == "3 US gallons is 11.36 litres."

    def test_ambiguous_gallon_follows_household_locale(self, monkeypatch):
        import tools.calculator as calculator
        from utils.locale import HouseholdLocale

        monkeypatch.setattr(
            calculator, "household_locale", lambda: HouseholdLocale("America/Chicago", "US", "USD", "miles", "fahrenheit", "us")
        )

        assert convert_units(3, "gallons", "litres") == "3 gallons is 11.36 litres."

    def test_omitted_target_uses_household_metric_defaults(self, monkeypatch):
        import tools.calculator as calculator
        from utils.locale import HouseholdLocale

        monkeypatch.setattr(
            calculator, "household_locale", lambda: HouseholdLocale("Australia/Sydney", "AU", "AUD", "kilometres", "celsius", "metric")
        )

        assert convert_units(5, "miles") == "5 miles is 8.05 kilometres."
        assert convert_units(68, "fahrenheit") == "68 fahrenheit is 20 celsius."

    def test_dimensionality_mismatch_asks(self):
        assert convert_units(5, "kg", "miles").startswith("Reactive question:")
