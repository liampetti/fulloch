"""Fulloch Home Assistant integration.

Connects to Fulloch's token-authenticated integration API and
exposes:
  - sensor.fulloch_status / sensor.fulloch_last_utterance / sensor.fulloch_last_response
  - switch.fulloch_mic
  - fulloch.speak / fulloch.chat / fulloch.run_thinking_task services
  - fulloch_wakeword_detected / fulloch_turn_ended / fulloch_notification_created
    HA events (via SSE)
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress

import aiohttp
import voluptuous as vol
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import ConfigEntryNotReady, HomeAssistantError
from homeassistant.helpers import aiohttp_client

from .const import (
    CONF_HOST,
    CONF_PORT,
    CONF_TOKEN,
    DOMAIN,
    EVENT_NOTIFICATION_CREATED,
    EVENT_THINKING_TASK_UPDATED,
    EVENT_TURN_ENDED,
    EVENT_WAKEWORD_DETECTED,
    PLATFORMS,
)
from .coordinator import FullochCoordinator

logger = logging.getLogger(__name__)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    host = entry.data[CONF_HOST]
    port = entry.data[CONF_PORT]
    token = entry.data.get(CONF_TOKEN, "")
    url = f"http://{host}:{port}"
    headers = {"Authorization": f"Bearer {token}"}

    session = aiohttp_client.async_get_clientsession(hass)
    coordinator = FullochCoordinator(hass, session, url, headers)

    try:
        await coordinator.async_config_entry_first_refresh()
    except Exception as exc:
        raise ConfigEntryNotReady(f"Cannot reach Fulloch at {url}") from exc

    hass.data.setdefault(DOMAIN, {})
    hass.data[DOMAIN][entry.entry_id] = {
        "coordinator": coordinator,
        "session": session,
        "url": url,
        "headers": headers,
    }

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Services ---------------------------------------------------------------

    async def _post(path: str, payload: dict) -> None:
        try:
            async with session.post(
                f"{url}{path}",
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ):
                pass
        except aiohttp.ClientError as exc:
            logger.warning("Fulloch service call failed: %s", exc)

    async def handle_speak(call: ServiceCall) -> None:
        payload = {"text": call.data["text"], "satellite_id": call.data.get("satellite_id")}
        await _post_checked("/speak", payload)

    async def _post_checked(path: str, payload: dict) -> None:
        try:
            async with session.post(
                f"{url}{path}", json=payload, headers=headers,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                if resp.status >= 400:
                    try:
                        detail = (await resp.json()).get("detail", resp.reason)
                    except (ValueError, aiohttp.ContentTypeError):
                        detail = resp.reason
                    raise HomeAssistantError(f"Fulloch action failed: {detail}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise HomeAssistantError(f"Fulloch action failed: {exc}") from exc

    def satellite_handler(action: str):
        async def handle(call: ServiceCall) -> None:
            await _post_checked(f"/satellite/{action}", {"satellite_id": call.data.get("satellite_id")})
            await coordinator.async_refresh()
        return handle

    async def handle_chat(call: ServiceCall) -> None:
        # Run the full agent loop, then speak the result — this is the
        # intended path for HA automations (morning briefing, reminders, etc.)
        try:
            async with session.post(
                f"{url}/chat",
                json={"text": call.data["text"]},
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as resp:
                data = await resp.json()
                answer = data.get("answer", "")
        except aiohttp.ClientError as exc:
            logger.warning("Fulloch chat call failed: %s", exc)
            return
        if answer:
            await _post("/speak", {"text": answer})

    async def handle_mic(call: ServiceCall) -> None:
        await _post("/mic", {"enabled": call.data["enabled"]})
        await coordinator.async_refresh()

    async def handle_run_thinking(call: ServiceCall) -> None:
        await _post("/thinking/run", {"task": call.data["task"]})

    async def handle_cancel_thinking(call: ServiceCall) -> None:
        await _post(f"/thinking/{call.data['job_id']}/cancel", {})

    async def handle_thinking_status(call: ServiceCall) -> None:
        try:
            async with session.get(
                f"{url}/thinking/{call.data['job_id']}", headers=headers, timeout=aiohttp.ClientTimeout(total=10)
            ):
                pass
        except aiohttp.ClientError as exc:
            logger.warning("Fulloch thinking status call failed: %s", exc)

    hass.services.async_register(
        DOMAIN,
        "speak",
        handle_speak,
        schema=vol.Schema({vol.Required("text"): str, vol.Optional("satellite_id"): str}),
    )
    hass.services.async_register(
        DOMAIN,
        "speak_satellite",
        handle_speak,
        schema=vol.Schema({vol.Required("text"): str, vol.Required("satellite_id"): str}),
    )
    hass.services.async_register(
        DOMAIN,
        "chat",
        handle_chat,
        schema=vol.Schema({vol.Required("text"): str}),
    )
    hass.services.async_register(
        DOMAIN,
        "mic",
        handle_mic,
        schema=vol.Schema({vol.Required("enabled"): bool}),
    )
    hass.services.async_register(DOMAIN, "run_thinking_task", handle_run_thinking, schema=vol.Schema({vol.Required("task"): str}))
    hass.services.async_register(DOMAIN, "cancel_thinking_task", handle_cancel_thinking, schema=vol.Schema({vol.Required("job_id"): str}))
    hass.services.async_register(DOMAIN, "get_thinking_task_status", handle_thinking_status, schema=vol.Schema({vol.Required("job_id"): str}))
    for action in (
        "activate_wakeword", "interrupt", "activate_conversation", "stop_conversation",
        "mute_satellite", "unmute_satellite", "replay",
    ):
        api_action = {"mute_satellite": "mute", "unmute_satellite": "unmute"}.get(action, action)
        schema = vol.Schema({
            (vol.Required("satellite_id") if action == "activate_conversation" else vol.Optional("satellite_id")): str
        })
        hass.services.async_register(DOMAIN, action, satellite_handler(api_action), schema=schema)

    # SSE listener — fires HA events and refreshes coordinator on turns ------
    sse_task = entry.async_create_background_task(
        hass,
        _sse_listener(hass, coordinator, session, url, headers),
        "fulloch_sse_listener",
    )
    hass.data[DOMAIN][entry.entry_id]["sse_task"] = sse_task

    return True


async def _sse_listener(
    hass: HomeAssistant,
    coordinator: FullochCoordinator,
    session: aiohttp.ClientSession,
    url: str,
    headers: dict[str, str],
) -> None:
    """Stream /stream SSE events and fire HA bus events."""
    while True:
        try:
            async with session.get(
                f"{url}/stream",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=None, connect=10),
            ) as resp:
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    try:
                        data = json.loads(line[6:])
                    except ValueError:
                        continue

                    if data.get("type") == "satellites.changed":
                        await coordinator.async_refresh()
                        continue

                    if data.get("type") == "notification_created":
                        card = data.get("card") or {}
                        hass.bus.async_fire(
                            EVENT_NOTIFICATION_CREATED,
                            {
                                "card_id": card.get("id", ""),
                                "kind": card.get("kind", ""),
                                "title": card.get("title", ""),
                                "unread": data.get("unread", 0),
                            },
                        )
                        continue

                    role = data.get("role")
                    source = data.get("source", "")

                    if role == "user":
                        hass.bus.async_fire(
                            EVENT_WAKEWORD_DETECTED,
                            {"utterance": data.get("content", ""), "source": source},
                        )
                        # Update coordinator data in-place so last_utterance is
                        # current without waiting for the next 30s poll.
                        if coordinator.data:
                            coordinator.async_set_updated_data(
                                {**coordinator.data, "last_utterance": data.get("content", "")}
                            )

                    elif role == "assistant":
                        hass.bus.async_fire(
                            EVENT_TURN_ENDED,
                            {"response": data.get("content", ""), "source": source},
                        )
                        if coordinator.data:
                            coordinator.async_set_updated_data(
                                {**coordinator.data, "last_response": data.get("content", "")}
                            )

                    elif role == "thinking":
                        event_data = {
                            "job_id": data.get("job_id", ""),
                            "status": data.get("status", ""),
                            "summary": data.get("summary", ""),
                            "error": data.get("error", ""),
                            "note_id": data.get("note_id", ""),
                        }
                        hass.bus.async_fire(EVENT_THINKING_TASK_UPDATED, event_data)
                        if coordinator.data:
                            coordinator.async_set_updated_data(
                                {**coordinator.data, "thinking_job": event_data}
                            )

        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.debug("SSE listener disconnected (%s), retrying in 10s", exc)
            await asyncio.sleep(10)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    data = hass.data[DOMAIN].get(entry.entry_id, {})

    sse_task = data.get("sse_task")
    if sse_task is not None:
        sse_task.cancel()
        with suppress(asyncio.CancelledError):
            await sse_task

    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    hass.services.async_remove(DOMAIN, "speak")
    hass.services.async_remove(DOMAIN, "speak_satellite")
    hass.services.async_remove(DOMAIN, "chat")
    hass.services.async_remove(DOMAIN, "mic")
    hass.services.async_remove(DOMAIN, "run_thinking_task")
    hass.services.async_remove(DOMAIN, "cancel_thinking_task")
    hass.services.async_remove(DOMAIN, "get_thinking_task_status")
    for action in (
        "activate_wakeword", "interrupt", "activate_conversation", "stop_conversation",
        "mute_satellite", "unmute_satellite", "replay",
    ):
        hass.services.async_remove(DOMAIN, action)

    hass.data[DOMAIN].pop(entry.entry_id, None)
    return unload_ok
