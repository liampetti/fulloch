"""Web-search summaries run without the agent GBNF grammar, so output is capped."""

import types
from unittest.mock import patch

from core.assistant import SUMMARY_MAX_NEW_TOKENS, SUMMARY_MAX_NEW_TOKENS_MEDICAL, Assistant
from core.satellite_context import current_medical_lookup


def _capture_generate():
    captured = {}

    def fake_generate(model, **kw):
        captured.update(kw)
        return "a short answer"

    return captured, fake_generate


def test_web_summariser_caps_output_tokens():
    captured, fake = _capture_generate()
    self_ = types.SimpleNamespace(slm_model=object(), web_summary_prompt="sys")
    with patch("core.assistant.generate_slm", fake):
        out = Assistant._summarise_search_result(self_, "raw snippets", cancel_check=None)
    assert out == "a short answer"
    assert captured["max_new_tokens"] == SUMMARY_MAX_NEW_TOKENS
    assert captured["thinking_mode"] is False


def test_medical_lookup_summariser_thinks_with_larger_budget():
    captured, fake = _capture_generate()
    self_ = types.SimpleNamespace(slm_model=object(), web_summary_prompt="sys")
    token = current_medical_lookup.set(True)
    try:
        with patch("core.assistant.generate_slm", fake):
            out = Assistant._summarise_search_result(self_, "raw snippets", cancel_check=None)
    finally:
        current_medical_lookup.reset(token)
    assert out == "a short answer"
    assert captured["thinking_mode"] is True
    assert captured["max_new_tokens"] == SUMMARY_MAX_NEW_TOKENS_MEDICAL
