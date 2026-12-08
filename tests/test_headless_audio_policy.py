import asyncio
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from clients.headless.satellite import HeadlessSatellite


@pytest.mark.parametrize(
    "full_duplex,policy,expected",
    [(False, False, True), (False, True, True), (True, True, True), (True, False, False)],
)
def test_pi_mutes_only_when_policy_or_hardware_requires_it(monkeypatch, full_duplex, policy, expected):
    stream = MagicMock()
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(OutputStream=lambda **kwargs: stream))
    client = HeadlessSatellite({"server": {}, "satellite": {}, "audio": {"full_duplex": full_duplex}})
    client.led_hat = MagicMock()
    client._half_duplex = policy

    class Socket:
        def __init__(self):
            self.sent = []
            self.messages = iter([json.dumps({"type": "assistant.state", "state": "speaking", "turn_id": "t"})])

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.messages)
            except StopIteration:
                raise StopAsyncIteration from None

        async def send(self, message):
            self.sent.append(json.loads(message))

    ws = Socket()
    asyncio.run(client._recv_loop(ws))
    assert client._mic_muted is expected
    assert ws.sent == ([{"type": "satellite.mute", "muted": True}] if expected else [])


def test_blocking_speaker_write_does_not_block_microphone_event_loop(monkeypatch):
    writing = threading.Event()
    release = threading.Event()
    stream = MagicMock()

    def write(_pcm):
        writing.set()
        release.wait(timeout=2)

    stream.write.side_effect = write
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(OutputStream=lambda **kwargs: stream))
    client = HeadlessSatellite({"server": {}, "satellite": {}, "audio": {"full_duplex": True}})
    client.led_hat = MagicMock()
    client._half_duplex = False

    class Socket:
        def __init__(self):
            self.messages = iter([
                json.dumps({"type": "assistant.state", "state": "speaking", "turn_id": "t"}),
                b"\x00\x00" * 320,
            ])

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.messages)
            except StopIteration:
                raise StopAsyncIteration from None

    async def exercise():
        task = asyncio.create_task(client._recv_loop(Socket()))
        try:
            assert await asyncio.to_thread(writing.wait, 1)
            # The loop can still run the microphone sender while playback waits.
            assert not task.done()
            assert not release.is_set()
        finally:
            release.set()
            await task

    asyncio.run(exercise())
