"""Browser-level coverage of the Voice ID enrolment wizard (voice-id.js).

Runs the real ES modules (voice-id.js, mic-recorder.js, browser-utils.js) in
Chromium against a stubbed HTTP boundary, with a fake microphone so the actual
getUserMedia → AudioWorklet → WAV pipeline is exercised. Every endpoint the
wizard calls is intercepted; the test controls the server responses and
inspects the request log, web storage and the satellite mic-pause callback.

Skipped automatically when Playwright's Chromium is not installed (CI), so the
suite never downloads a browser or touches the network.
"""

import math
import struct
import wave
from pathlib import Path
from urllib.parse import urlparse

import pytest

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect

ROOT = Path(__file__).resolve().parents[1] / "server" / "static"

HARNESS = """
<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Voice ID wizard</title></head>
<body>
<div id="panel"></div>
<script type="module">
import { createVoiceWizard } from '/js/voice-id.js';
window.pauses = [];
window.wizard = createVoiceWizard({ onRecordingChange: (active) => window.pauses.push(active) });
window.openWizard = () => window.wizard.open(document.getElementById('panel'));
window.closeWizard = () => window.wizard.close();
window.ready = true;
</script>
</body>
</html>
"""


@pytest.fixture(scope="session")
def capture_wav(tmp_path_factory):
    """A looping 16 kHz mono tone the fake microphone plays into the worklet."""
    path = tmp_path_factory.mktemp("voice-capture") / "capture.wav"
    rate = 16000
    frames = bytearray()
    for i in range(rate * 2):
        value = int(0.3 * 32767 * math.sin(2 * math.pi * 440 * i / rate))
        frames += struct.pack("<h", value)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    return str(path)


@pytest.fixture(scope="module")
def browser(capture_wav):
    with playwright.sync_playwright() as runtime:
        try:
            instance = runtime.chromium.launch(
                timeout=20_000,
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    f"--use-file-for-fake-audio-capture={capture_wav}",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Playwright Chromium is not installed")
            raise
        yield instance
        instance.close()


def _default_stubs():
    return {
        "me": {"profile": {"voice_enrolled": False}},
        "start": {
            "ok": True,
            "language": "en",
            "prompts": ["Prompt one.", "Prompt two.", "Prompt three."],
            "trial": "Where did I leave my blue jacket?",
            "enrolled": False,
            "stale": False,
            "clips_done": 0,
            "limits": {"clip_seconds": [2.0, 12.0], "clip_bytes": 4194304, "attempts": 15, "draft_ttl_seconds": 600},
        },
        "samples": [],
        "sample_default": {
            "ok": True, "index": 0, "accepted": True, "reasons": [],
            "quality": {"duration_s": 3.0, "rms": 0.2, "peak": 0.5, "clipped_ratio": 0.0},
            "record_again": [], "accepted_count": 1, "all_complete": False, "attempts_left": 14,
        },
        "test": {"ok": True, "passed": True, "similarity": 0.9, "close_match": False},
        "commit": {"ok": True, "enrolled": True, "model": "fake", "quality": {}},
        "commit_status": 200,
    }


class Wizard:
    """Drives the wizard through a stubbed page; mirrors the production flow."""

    def __init__(self, page, stubs, requests, errors):
        self.page = page
        self.stubs = stubs
        self.requests = requests
        self.errors = errors

    # -- navigation ---------------------------------------------------------

    def open(self):
        self.page.evaluate("() => window.openWizard()")
        self.page.wait_for_function("() => window.ready")
        # Intro renders either Start (not enrolled) or Replace (enrolled).
        self.page.get_by_role("button", name="Start", exact=True).or_(
            self.page.get_by_role("button", name="Replace Voice ID", exact=True)
        ).wait_for(state="visible")

    def start(self):
        self.page.get_by_role("button", name="Start", exact=True).click()
        self.page.locator(".voice-prompt").wait_for(state="visible")

    def record_and_use(self, use_label):
        page = self.page
        record = page.get_by_role("button", name="Record", exact=True)
        record.wait_for(state="visible")
        record.click()
        stop = page.get_by_role("button", name="Stop", exact=True)
        expect(stop).to_be_enabled(timeout=10_000)
        page.wait_for_timeout(300)  # let a few 16 kHz frames accumulate
        stop.click()
        use = page.get_by_role("button", name=use_label, exact=True)
        use.wait_for(state="visible")
        use.click()

    def three_clips(self):
        for _ in range(3):
            self.record_and_use("Use this clip")

    def trial(self):
        self.record_and_use("Check this phrase")

    def full_flow(self):
        self.start()
        self.three_clips()
        self.trial()

    # -- assertions ---------------------------------------------------------

    def status(self):
        return self.page.locator('.voice-wizard [data-role="status"]').inner_text()

    def save(self, pin):
        self.page.locator("#voice-pin").fill(pin)
        self.page.get_by_role("button", name="Save Voice ID", exact=True).click()

    def prompts_seen(self):
        return [r for r in self.requests if r[1] == "/me/voice-id/sample"]


def _body_text(request):
    """Request body as text; WAV uploads are binary, so decode lossily."""
    try:
        raw = request.post_data_buffer
    except Exception:
        return None
    return raw.decode("latin-1", errors="replace") if raw else None


@pytest.fixture
def wizard(browser):
    stubs = _default_stubs()
    requests = []
    errors = []
    page = browser.new_page()
    page.set_default_timeout(8_000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("dialog", lambda dialog: dialog.accept())

    def route(r):
        request = r.request
        path = urlparse(request.url).path
        if path == "/":
            return r.fulfill(content_type="text/html", body=HARNESS)
        if path.startswith("/js/"):
            return r.fulfill(path=ROOT / "js" / path[len("/js/"):], content_type="text/javascript")
        requests.append((request.method, path, _body_text(request)))
        if path == "/me":
            return r.fulfill(json=stubs["me"])
        if path == "/me/voice-id/start":
            return r.fulfill(json=stubs["start"])
        if path == "/me/voice-id/sample":
            body = stubs["samples"].pop(0) if stubs["samples"] else stubs["sample_default"]
            return r.fulfill(json=body)
        if path == "/me/voice-id/test":
            return r.fulfill(json=stubs["test"])
        if path == "/me/voice-id/commit":
            return r.fulfill(status=stubs["commit_status"], json=stubs["commit"])
        if path == "/me/voice-id" and request.method == "DELETE":
            return r.fulfill(json={"ok": True})
        if path == "/me/voice-id/cancel":
            return r.fulfill(json={"ok": True})
        return r.fulfill(json={"ok": True})

    page.route("**/*", route)
    page.goto("http://localhost/")
    yield Wizard(page, stubs, requests, errors)
    assert errors == [], f"Uncaught browser errors: {errors}"
    page.close()


# --- Tests ------------------------------------------------------------------


def test_intro_offers_start_when_not_enrolled(wizard):
    wizard.open()
    assert wizard.page.get_by_role("button", name="Start", exact=True).is_visible()
    assert wizard.page.get_by_role("button", name="Replace Voice ID").count() == 0


def test_intro_offers_replace_and_remove_when_enrolled(wizard):
    wizard.stubs["me"] = {"profile": {"voice_enrolled": True}}
    wizard.open()
    assert wizard.page.get_by_role("button", name="Replace Voice ID", exact=True).is_visible()
    assert wizard.page.get_by_role("button", name="Remove Voice ID", exact=True).is_visible()
    assert wizard.page.get_by_text("Your Voice ID is active.").is_visible()


def test_cancel_returns_to_intro_and_calls_cancel_endpoint(wizard):
    wizard.open()
    wizard.start()
    wizard.page.get_by_role("button", name="Cancel", exact=True).click()
    wizard.page.get_by_role("button", name="Start", exact=True).wait_for(state="visible")
    assert any(method == "POST" and path == "/me/voice-id/cancel"
               for method, path, _ in wizard.requests)


def test_not_now_keeps_intro(wizard):
    wizard.open()
    wizard.page.get_by_role("button", name="Not now", exact=True).click()
    assert wizard.page.get_by_role("button", name="Start", exact=True).is_visible()
    assert not any(path == "/me/voice-id/start" for _, path, _ in wizard.requests)


def test_microphone_denied_shows_guidance(wizard):
    wizard.open()
    wizard.start()
    # Simulate the person denying microphone access.
    wizard.page.evaluate(
        "() => { navigator.mediaDevices.getUserMedia = () => "
        "Promise.reject(Object.assign(new Error('denied'), {name: 'NotAllowedError'})); }"
    )
    wizard.page.get_by_role("button", name="Record", exact=True).click()
    wizard.page.get_by_text("Microphone access denied", exact=False).wait_for()
    # The wizard stays usable: still on the first clip, Record re-enabled.
    expect(wizard.page.get_by_role("button", name="Record", exact=True)).to_be_enabled()


def test_quiet_clip_is_rejected_and_reasked(wizard):
    wizard.stubs["samples"] = [{
        "ok": True, "index": 0, "accepted": False, "reasons": ["too_quiet"],
        "quality": {"duration_s": 3.0, "rms": 0.001, "peak": 0.01, "clipped_ratio": 0.0},
        "record_again": [], "accepted_count": 0, "all_complete": False, "attempts_left": 14,
    }]
    wizard.open()
    wizard.start()
    wizard.record_and_use("Use this clip")
    wizard.page.get_by_text("Too quiet", exact=False).wait_for()
    # Still on clip 1 (Record re-enabled, not advanced).
    expect(wizard.page.get_by_role("button", name="Record", exact=True)).to_be_enabled()
    assert wizard.page.locator(".voice-progress li.done").count() == 0
    # A good second attempt advances past the first clip.
    wizard.record_and_use("Use this clip")
    wizard.page.get_by_text("Prompt two.", exact=True).wait_for()


def test_trial_failure_offers_retry_then_saves(wizard):
    wizard.stubs["test"] = {"ok": True, "passed": False, "similarity": 0.4, "close_match": False}
    wizard.open()
    wizard.full_flow()
    wizard.page.get_by_text("didn't match", exact=False).wait_for()
    # Retry with a passing trial.
    wizard.stubs["test"] = {"ok": True, "passed": True, "similarity": 0.9, "close_match": False}
    wizard.record_and_use("Check this phrase")
    wizard.page.get_by_role("button", name="Save Voice ID", exact=True).wait_for(state="visible")


def test_full_flow_wrong_pin_then_correct_pin_saves(wizard):
    wizard.open()
    wizard.full_flow()
    # Malformed PIN is rejected client-side.
    wizard.save("12345")
    wizard.page.get_by_text("PIN must be exactly 6 digits", exact=False).wait_for()
    # Server rejects the wrong PIN.
    wizard.stubs["commit_status"] = 403
    wizard.stubs["commit"] = {"detail": "PIN confirmation failed"}
    wizard.save("000000")
    wizard.page.get_by_text("PIN confirmation failed", exact=False).wait_for()
    # Correct PIN commits.
    wizard.stubs["commit_status"] = 200
    wizard.stubs["commit"] = {"ok": True, "enrolled": True, "model": "fake", "quality": {}}
    wizard.save("123456")
    wizard.page.get_by_text("Saved. Your voice signature is active", exact=False).wait_for()
    # The malformed PIN never reached the server; only the 403 and the success.
    commits = [r for r in wizard.requests if r[1] == "/me/voice-id/commit"]
    assert len(commits) == 2
    assert wizard.stubs["me"] == {"profile": {"voice_enrolled": False}}  # untouched by UI


def test_replace_starts_a_fresh_flow_when_enrolled(wizard):
    wizard.stubs["me"] = {"profile": {"voice_enrolled": True}}
    wizard.open()
    wizard.page.get_by_role("button", name="Replace Voice ID", exact=True).click()
    wizard.page.locator(".voice-prompt").wait_for(state="visible")
    assert any(path == "/me/voice-id/start" for _, path, _ in wizard.requests)


def test_remove_deletes_reference_and_returns_to_start(wizard):
    wizard.stubs["me"] = {"profile": {"voice_enrolled": True}}
    wizard.open()
    wizard.page.get_by_role("button", name="Remove Voice ID", exact=True).click()
    wizard.page.get_by_role("button", name="Start", exact=True).wait_for(state="visible")
    assert any(method == "DELETE" and path == "/me/voice-id"
               for method, path, _ in wizard.requests)


def test_satellite_mic_is_paused_only_while_recording(wizard):
    wizard.open()
    wizard.start()
    # Rendering the intro and the first clip step both call stopRecorder(),
    # which notifies onRecordingChange(false) so the satellite mic is never
    # left paused. Clear that baseline before measuring the recording itself.
    wizard.page.evaluate("() => { window.pauses.length = 0; }")
    record = wizard.page.get_by_role("button", name="Record", exact=True)
    record.click()
    stop = wizard.page.get_by_role("button", name="Stop", exact=True)
    expect(stop).to_be_enabled(timeout=10_000)
    assert wizard.page.evaluate("() => window.pauses") == [True]
    stop.click()
    assert wizard.page.evaluate("() => window.pauses") == [True, False]


def test_no_audio_vectors_or_transcripts_in_storage_or_commit_body(wizard):
    wizard.open()
    wizard.full_flow()
    wizard.save("123456")
    wizard.page.get_by_text("Saved. Your voice signature is active", exact=False).wait_for()

    # Nothing is persisted client-side.
    for store in ("localStorage", "sessionStorage"):
        dumped = wizard.page.evaluate(f"() => JSON.stringify(Object.entries({store}))")
        assert dumped == "[]", f"{store} must stay empty"
        assert "RIFF" not in dumped and "UklGR" not in dumped

    # The commit request carries only the PIN — no audio, transcript or vector.
    commit_bodies = [body for method, path, body in wizard.requests
                     if path == "/me/voice-id/commit" and body]
    assert commit_bodies, "expected a commit request"
    for body in commit_bodies:
        assert "RIFF" not in body and "UklGR" not in body
        assert "waveform" not in body and "embedding" not in body
    import json
    last = json.loads(commit_bodies[-1])
    assert set(last) == {"pin"} and last["pin"] == "123456"

    # Only the whitelisted wizard endpoints were contacted (no analytics/log leaks).
    allowed = {"/me", "/me/voice-id/start", "/me/voice-id/sample", "/me/voice-id/test",
               "/me/voice-id/commit", "/me/voice-id/cancel", "/me/voice-id"}
    contacted = {path for _, path, _ in wizard.requests}
    assert contacted <= allowed, f"unexpected endpoints: {contacted - allowed}"
