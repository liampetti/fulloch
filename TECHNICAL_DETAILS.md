## llama.cpp decoding options

Native MTP speculative decoding is on by default for models that ship an MTP
draft head (Qwen3.5-9B, Ornith, Qwen3.8-27B, Qwen4), with decode speedups measured on 12 GB
and 16 GB VRAM systems (~1.5x and ~1.7x). Set `models.llm.mtp: false` to
disable it.
llama.cpp Flash Attention is on with the default quantized KV cache. Selecting
an `f16` cache defaults Flash Attention off unless you explicitly enable it;
setting `models.llm.flash_attn: false` forces an `f16` cache.
See [local model defaults](MODELS.md#language-models). These options do not
affect Python FlashAttention 2 for the GPU speech models.

## Docker Data Directory Permissions

Fulloch starts its entrypoint as root only long enough to make `/app/data`
owned by the in-container `appuser` (UID/GID `1000`), then launches the app as
that non-root user. This repairs a fresh Docker named volume automatically.

To use a bind mount in place of the named volume, supply an existing writable
directory, for example `-v "$PWD/data:/app/data:rw"`. If the entrypoint logs
`chown failed` or Fulloch reports `PermissionError`, fix the host directory,
then restart the container:

```bash
sudo chown -R 1000:1000 /path/to/fulloch-data
```

Do not use `--user` or replace the image entrypoint unless the mounted data
directory is already writable by the user you select; either bypasses the
automatic ownership repair. Read-only, root-squashed network mounts, and host
security policies can also prevent the repair.

## Docker memory limits and recovery

The GPU quick-start example caps the container at 16 GiB of system RAM and
disables container swap by setting `--memory-swap` equal to `--memory`. On a
smaller VM, size `--memory` for the models you use and leave headroom for the
guest OS and other services. A cap equal to the VM's RAM leaves no room for
those services to recover under pressure. If you provision host swap and want
Docker to let Fulloch use some of it, set `--memory-swap` higher than `--memory`;
Docker treats that value as the combined RAM and swap limit. `--gpus all`
doesn't limit VRAM.

Fulloch monitors system memory headroom and Linux cgroup limits. On a memory
emergency it stops the local language-model server, cancels active research,
and waits 300 seconds before attempting to restore the backend without
replaying research. If memory is still under pressure, it retries with backoff.
The app also returns unused glibc heap pages where possible and logs `App RAM`
every two minutes, with Python RSS before and after trimming, container usage
and limit, host availability, and the cgroup OOM counter. The images cap glibc
allocator arenas by default. If the container itself is killed, Docker may
restart it; the in-process cooldown does not survive a restart.

## SearXNG sidecar (optional, for live web answers)

Create a shared network before starting Fulloch, add `--network fulloch` to the
Fulloch `docker run` command, then run SearXNG on that network and point
Fulloch at it via `search.searxng_url`:

```bash
docker network create fulloch
docker run -d \
  --name searxng \
  --network fulloch \
  --restart unless-stopped \
  -p 8080:8080 \
  -e SEARXNG_SECRET=change-me \
  searxng/searxng
```

Then in the Fulloch setup wizard, set **Web search URL** to `http://searxng:8080/search`. (Skip the `-p 8080:8080` if you don't need to reach SearXNG from the host, the Fulloch container only needs the in-network name.)

### Once launched
- Open `https://localhost:8765` and follow the wizard. See [First 2 minutes](#first-2-minutes) below for a step-by-step walkthrough of what to expect.

## First 2 minutes

What the first two minutes of a fresh install actually look like, so
nothing in the timeline surprises you:

1. **`docker run` returns in a second.** The container starts and the
   entrypoint repairs the data directory's ownership when needed (including
   bind mounts and named volumes). The image is ~2 GB for the CPU stack and ~6
   GB for the GPU stack; only download size, not memory.
2. **Open `https://localhost:8765`.** The server logs show the dashboard URL.
   Click through the self-signed certificate warning; it's
   expected for a private LAN install.
3. **Walk the wizard.** Choose a hardware preset and a bundled wakeword,
   optionally connect Home Assistant, then optionally enter a SearXNG URL.
   Continue without changing anything for the defaults. Voice selection,
   individual models and external AI endpoints are in Settings afterwards.
4. **Models download.** The CPU stack pulls roughly 1.4 GB for Lite (Moonshine
   Base, Kokoro, and Laya). The Pro GPU stack pulls roughly 13 GB (Qwen3 1.7B
   PyTorch ASR and TTS, plus the 9B language model).
5. **Startup.** Once models are downloaded, Fulloch loads them on this and every
   later restart. This normally takes a minute or two; Qwen3 TTS takes longest
   to warm up. The wizard then opens chat directly. Set a password in
   **Settings → Dashboard** before exposing the server outside a trusted
   network. You can type text or click to activate voice mode. Selecting
   **Always Listen** starts exclusive Conversation mode: it skips the wakeword,
   keeps the mic live during replies, and disconnects other voice satellites
   until you turn it off (the default wakeword is “Atticus”).

## Trusted LAN HTTPS

The default certificate is self-signed, which is enough for browser microphone
permission after accepting the warning once. To remove that warning on home
network devices, create a private Fulloch CA and dashboard certificate:

```bash
python scripts/create_local_ca.py --force
```

The script writes the dashboard certificate to `data/certs/dashboard.crt`, so it
uses the existing HTTPS configuration. It prints the one-time trust command for
Linux, macOS, Windows, iOS/iPadOS, and Android. Install only
`data/certs/fulloch-home-ca.crt` on client devices; never distribute
`fulloch-home-ca.key`. Restart Fulloch after running the script. Add extra names
or addresses before clients use them, for example:

```bash
python scripts/create_local_ca.py --force --host fulloch.home --ip 192.168.1.20
```

If iOS rejects certificates from an older version of this script, rerun the
command with `--force --repair-ca` and the same extra `--host` and `--ip` values.
This keeps the CA key, updates the public root certificate if it was missing its
key identifier, and replaces the dashboard certificate. Restart Fulloch, remove
the old Fulloch Home CA profile from the iPhone, install the updated
`fulloch-home-ca.crt`, and enable full trust in **Settings → General → About →
Certificate Trust Settings**.

Keep a copy of the old public CA certificate if it also signed another service's
certificate. A service certificate that identifies its issuer by serial number
still needs the old CA until it is reissued. For Home Assistant, point
`home_assistant.ca_cert` at that copy rather than at the updated dashboard CA.

## Configuration

The **setup wizard** configures Fulloch on first boot. Use **Settings → Audio Models**
for speech models and **Settings → AI & Model Priority** for local models
or OpenAI-compatible endpoints. Model changes require a restart.
Fulloch downloads missing weights for an existing installation or reopens setup
when needed.

Advanced settings—including academic paper search (`research.enabled`),
wakeword tuning, barge-in, timezone overrides, Spotify OAuth, native
`satellite_tokens`, and external LLM timeouts—are in
[`data/config.example.yml`](data/config.example.yml). Restart after changing
the research setting. The setup browser seeds `general.timezone` only when
unset; ordinary dashboard visits leave it alone. Saving an unrelated visible
control preserves config-file options.

Most secrets, including the Home Assistant access token, API keys, and the
dashboard password, are stored in `data/credentials.json`. Native satellite
tokens and provisioning state are stored in `data/config.yml`. Protect both
files and copy the `data/` directory when moving your installation. For
headless setup, fill in a copy of
[`data/credentials.example.json`](data/credentials.example.json) at
`data/credentials.json`, or set `HA_TOKEN`, `LLM_API_KEY`, `DASHBOARD_PASSWORD`,
and `OBSIDIAN_TOKEN` as needed in `.env`.

## Pocket TTS configuration

Pocket TTS clones from the selected `data/voices/<name>.wav` reference. See
[voice-cloning consent and weight provenance](MODELS.md#pocket-tts-pytorch-provenance-and-consent).

For Pocket TTS ONNX and PyTorch, set the default language in **Settings →
Voice** or set `general.tts_language` in `data/config.yml`. Changing it
requires a restart and may download weights. This setting applies only to
these two backends and is independent of recognition and intent languages.
It does not translate responses. For PyTorch, local compatible config, weights,
and tokenizer files can override individual languages through
`models.tts.language_models`; see [`data/config.example.yml`](data/config.example.yml).

Pocket PyTorch can switch to a supported response language automatically.
Missing weights and tokenizers download in the background from the pinned
Pocket mirror. While a download is pending or an uncached language is
unavailable offline, speech uses the configured default. Once cached, the
alternate loads on CPU for the next matching utterance. This can delay first
use, and only one alternate is kept in system RAM, so the alternate does not
use additional GPU VRAM. Detection can be imperfect for short or mixed-language
responses. Automatic switching is available only on the PyTorch backend.

## Web Dashboard

The web dashboard is **unauthenticated and bound to `127.0.0.1` by default**. To reach it from another device, set `dashboard_host: "0.0.0.0"` and a password in **Settings → Dashboard**.

The Android app can find a LAN-accessible HTTPS dashboard through mDNS.
Fulloch announces the listener's IP address and port automatically, or
announces the opt-in mobile HTTP listener when HTTPS is unavailable on the
LAN. Set `general.dashboard_discovery_url` only to override the announced
URL, for example when the certificate requires a hostname or a reverse proxy
uses a different port. This doesn't change where the dashboard listens.

## Paired mobile app HTTP listener

Fulloch mobile apps are planned for Android and iOS. Follow the pairing
instructions in your app.

The optional mobile app listener is disabled by default. To opt in, set
`general.mobile_http_enabled: true` in `data/config.yml`. For Docker access
from a phone, set `general.mobile_http_host: "0.0.0.0"` inside the container,
set a dashboard password, and add this port mapping before the image name
when creating the container:

```bash
-p "${FULLOCH_LAN_IP:-127.0.0.1}:8770:8770"
```

Keep the existing data volume when recreating a container. The port maps to
host loopback unless you set `FULLOCH_LAN_IP` to the host's private LAN IPv4
address. Enter that address and port `8770` in the app. Restrict access with a
firewall on a trusted network: plain HTTP is unencrypted, and pairing and
private addresses do not prevent interception or replay. If you change
`general.mobile_http_port`, adjust the Docker mapping and app accordingly.

## Voice Satellites

The dashboard is itself a browser voice satellite: open it on any trusted LAN
device, enable Voice mode, and its microphone and speaker connect to the
Fulloch server over WebSocket. Expose the dashboard with
`general.dashboard_host: "0.0.0.0"`, use the server's HTTPS URL, and set a
dashboard password before using it from another device.

For Waveshare ESP32-S3 Touch LCD 1.85C Box Rev 2 and ReSpeaker Lite
with XIAO ESP32-S3 (factory 16 kHz I2S XMOS firmware), use the USB wizard on
the dashboard's **Satellites** tab or the
[satellite USB setup and CLI guide](server/static/satellite-usb-cli.txt).
The guide covers certificate trust, token migration, revocation, and recovery.

For a dedicated Raspberry Pi, laptop, or other native microphone/speaker
device, use [fulloch-satellite](https://github.com/liampetti/fulloch-satellite).
Configure that client with the Fulloch server's LAN address and dashboard port
(normally `8765`), and leave TLS enabled unless the server is deliberately
configured without HTTPS. Add its `server.token` to the server's optional
`satellite_tokens:` list in `data/config.yml` to require satellite
authentication. See the satellite repository for installation and its client
configuration reference.

Conversation mode is exclusive: enabling it disconnects other voice satellites
and rejects their reconnections until Conversation mode is turned off.
You can also ask Fulloch to announce a message through a named connected
satellite, for example: "Tell downstairs that dinner is ready." Browser
satellites use their selected Home Assistant area as their name; native
satellites use their configured room name.

Native clients use `/ws/satellite-v2`. The first message is `satellite.hello`;
the server replies with `satellite.welcome`. Protocol v2.4's uplink is fixed at
16 kHz mono `pcm_s16le` in exactly 640-byte (20 ms) frames. Protocol v2.5 adds
negotiated AEC output channels: a client advertises its supported counts in
`capabilities`, and the server selects one in the welcome audio contract. A
selected two-channel uplink is interleaved 16 kHz `pcm_s16le` in exactly
1,280-byte (20 ms) frames. The server must continue to select the v2.4 mono
contract for v2.4 and mono-only clients, even when its configuration prefers two
channels. Downlink remains mono `pcm_s16le` in frames of at most 4 KiB.

Every 60 seconds the server sends a `satellite.health_request`; clients must
return its ID in a `satellite.health_response`. Three unanswered requests
disconnect the native satellite. Protocol minor 2 added sequenced `tts.audio`
frames and a two-second replay window after a same-device reconnect. Clients
that declare `conversation_mode_control: true` can request exclusive
wakeword-free conversation mode with `conversation_mode.enable` or return to
normal wakeword-gated operation with `conversation_mode.disable`; the server
confirms either request with `conversation_mode.changed`.

### Wakeword verification

The default **Atticus** preset uses v0.9 with a threshold of `0.875`, a
moving average of three 80 ms scores and a 1,500 ms cooldown. The name alone
can open the follow-up window. A command can also follow it immediately.
To switch an existing installation, select **Atticus** in Settings and restart.

The openWakeWord gate gives a native satellite
immediate wake feedback. ASR normally verifies the final endpointed utterance;
Moonshine Base/Tiny and Parakeet ONNX instead trust the acoustic gate by default.
This avoids rejecting unusual names such as Atticus, at the cost of possible
false activations. Custom wakeword models, names, regexes, and `verify_asr`
overrides are configured in `config.yml`. See [wakeword model sources](MODELS.md#wakeword).
Verification work has priority in the bounded, single-consumer ASR scheduler,
with one pending candidate per satellite. A new candidate may replace the
oldest ordinary queued request rather than wait behind stale speech. A candidate
that cannot be retained, or is not verified within ten seconds, returns its
satellite to idle. This preserves real-time capture and prevents an optimistic
listening indicator from becoming stuck during ASR overload.

## Model cascade

**Settings → AI & Model Priority** and the setup wizard use the same list.
Fast Commands always run first. For requests needing a model, Fulloch uses
the first enabled, available entry that supports the request. Drag the handle
or use the arrows to reorder. Save and restart to apply the list.

For example, this `config.yml` block tries two servers before the local model:

```yaml
models:
  llm:
    priority:
      - id: main
        name: Strata
        backend: external
        base_url: http://192.168.1.20:8080/v1
        model: strata
      - id: office
        backend: external
        base_url: http://192.168.1.30:11434/v1
        model: gemma
        vision: false
      - id: gpu
        backend: local
        local_model: ornith
      - id: commands
        backend: laya
```

The GPU image supports one local preset or custom GGUF anywhere in the list.
On-device standbys load at startup and keep using memory. Omit the GPU entry
on the CPU image. Laya is optional and always last: it handles supported
commands but cannot generate answers. Set `enabled: false` to skip a row
without losing its settings. Use `priority: []` for Fast Commands only.

Existing single-model and `fallbacks` configurations still work. Editing the
list converts them to `priority`. Keys are saved separately in
`data/credentials.json`, under `llm_endpoints` by ID, for example
`{"llm_endpoints":{"main":{"url":"http://192.168.1.20:8080/v1","key":"..."}}}`.
The old `LLM_API_KEY` is retained only for the original endpoint on migration.
Changing an address requires entering a key for the new destination.

Independent background workers check each enabled model. A remote startup
or recovery check uses a one-token completion. Idle checks use `/models`
when supported and fall back to a completion for unlisted models. The bundled
server has a local `/health` check and process watcher. The default interval
is 30 seconds (`health_interval`, 10–3600 seconds). Checks may count towards
provider quotas. Requests use cached health and never wait for probes.
If inference fails, the next compatible model can answer the same request.
When several models are available, a 30-second inference budget is shared
across attempts. The dashboard's status dot names the active model; clicking
it shows every entry's health (green connected, red offline). Turn stats show
the route.

Fulloch does not replay completed actions, restart an ongoing research job
on another model, or send images to a text-only fallback. New research jobs
use the available language model. A standby that fails to load at startup
is shown as offline; fix the load error and restart to enable it.

Branding uses the endpoint address, without DNS lookups. Loopback, private
IPv4, IPv6 unique-local, link-local, single-label hosts, `host.docker.internal`
and `.localhost`, `.local`, `.lan` and `.home.arpa` names keep Fulloch.
Other hostnames and public addresses use Parloch while active. A LAN endpoint
still receives conversation prompts and tool observations.

## OpenAI Endpoint Grammar
Docker images use the `agent.gbnf` from the image, so an upgrade uses the new
grammar even if the data volume contains an older copy. A source checkout uses
`data/models/grammars/agent.gbnf`.

> **Note:** When `agent.gbnf` is available, Fulloch sends it as the `grammar`
> request option to OpenAI-compatible endpoints. llama.cpp-family servers enforce
> it; endpoints that ignore it can return unconstrained text. Fulloch validates
> the result locally and may attempt one repair round-trip, so tool-call errors
> are more likely on servers without grammar support.

## How requests authorize actions

Personal preference questions such as “Do you like rainbows?” use a reply-only
prompt. If the model still proposes tools, Fulloch discards the plan and gives
it one more chance to answer directly.

Before running a model-generated batch, Fulloch checks each operation against
the user's request. One unsupported operation blocks the whole batch. A bare
“yes” can accept an explicit proposal from the immediately preceding assistant
message. A later model call cannot reuse a completed request to change another
device. Read-only lookups and background research have separate rules.

These checks use English request patterns. Unrecognized phrasing may require
restating a command. The multilingual command matchers continue to handle
their supported instructions directly. New model-selected operations need a
request rule in `core/action_requests.py`; generic `ha_service` calls are
blocked on this path.

## Home Assistant connection and sensors

Before changing a thermostat, Fulloch reads `min_temp` and `max_temp` from
each target in Home Assistant's configured temperature units. If any device is
unavailable, lacks valid limits, or would be outside its range, Fulloch sends
no temperature command to the group. After a successful service call, the
thermostat tool checks each device's reported setpoint.

In the wizard or **Settings → Home Assistant**, enter Home Assistant's LAN
address (for example, `http://192.168.1.50:8123`) and long-lived access token.
From Docker, `localhost` refers to the Fulloch container.

For a private HTTPS CA, place the CA that signed Home Assistant's certificate
where Fulloch can read it and configure its public PEM file:

```yaml
home_assistant:
  url: "https://192.168.1.50:8123"
  ca_cert: "/app/data/certs/home-assistant-ca.pem"
```

For temperature and humidity questions, Fulloch looks for matching sensor
device classes in the requested area or floor and prefers an exact name such
as `Upstairs Temperature`. Equally plausible sources are reported. For outside
readings it looks for outdoor-named areas and sensors; weather forecasts are
not treated as sensor readings.

To prefer a sensor, assign the **Fulloch Preferred** label directly to its
entity or sensor group helper, and assign the entity or helper to the relevant
area. Labels on devices or areas do not apply to the entities within them.
Equally ranked preferred sources are reported. A group helper can provide a
Home Assistant average; its history starts when Home Assistant begins recording
it. Discovery refreshes about every five minutes.

## HACS Integration

Install Fulloch from HACS or add `https://github.com/liampetti/fulloch` in
**HACS → Custom repositories** (category **Integration**), download it, and
restart Home Assistant.

In the wizard's Home Assistant step or **Settings → Home Assistant → Connect
from Home Assistant**, select **Create Fulloch token** and copy it while it is
shown. In Home Assistant, go to **Settings → Integrations → Add → Fulloch**
and enter Fulloch's LAN address, port `8766` (default), and that token. The
Fulloch token is separate from the Home Assistant access token, the dashboard
password, and `satellite_tokens`. Creating a token does not revoke existing ones.

For headless setup, add a token to `data/credentials.json` instead:

```json
{"integration_tokens": ["a-long-random-token"]}
```

The token-authenticated integration API uses plain HTTP on a trusted network.
It uses `general.dashboard_host` as its bind address. To connect from another
host when Fulloch is listening only on loopback, set **Dashboard Host** to
`0.0.0.0`, set a dashboard password, and restart. In Docker, publish the
integration port. Set `general.integration_api_enabled: false` to disable the
API, or change `general.integration_api_port` to use a different port.

Use events in automations, e.g. dim lights on `fulloch_wakeword_detected`, restore on `fulloch_turn_ended`. Use `fulloch.speak` for proactive notifications from your home.

| Entity | Description |
| --- | --- |
| `sensor.fulloch_status` | `idle` / `thinking` / `speaking` |
| `sensor.fulloch_last_utterance` | Last thing the user said |
| `sensor.fulloch_last_response` | Last thing Fulloch said (`full_text` contains the full string) |
| `sensor.fulloch_thinking_task` | Active deliberate-thinking task and status |
| `sensor.fulloch_conversation_satellite` | Conversation owner connection ID, or `idle`; its `satellites` attribute lists connected IDs, stable device IDs, labels, and mute state |
| `switch.fulloch_mic` | Mute or unmute the microphone |
| `text.fulloch_speak` | Submit text for Fulloch to speak |
| `text.fulloch_chat` | Submit a query to the full agent |

| Action | Field | Description |
| --- | --- | --- |
| `fulloch.speak` | `text`, optional `satellite_id` | Speak a message on one satellite or all |
| `fulloch.speak_satellite` | `text`, `satellite_id` | Speak a message on the specified satellite or all |
| `fulloch.chat` | `text` | Run a full agent query and speak the result |
| `fulloch.mic` | `enabled` | Turn the mic on or off |
| `fulloch.activate_wakeword` | optional `satellite_id` | Interrupt and listen without a wakeword for up to 10 seconds |
| `fulloch.interrupt` | optional `satellite_id` | Stop speech and the current turn |
| `fulloch.activate_conversation` | `satellite_id` | Start exclusive conversation mode on one satellite |
| `fulloch.stop_conversation` | optional `satellite_id` | End conversation mode |
| `fulloch.mute_satellite` / `fulloch.unmute_satellite` | optional `satellite_id` | Pause or resume listening independently of the global mic |
| `fulloch.replay` | optional `satellite_id` | Speak the last assistant response again |
| `fulloch.run_thinking_task` | `task` | Queue a deeper background investigation |
| `fulloch.cancel_thinking_task` | `job_id` | Cancel a queued or active investigation |
| `fulloch.get_thinking_task_status` | `job_id` | Retrieve an investigation's current status |

For satellite actions, use a connected satellite's stable `device_id`
(recommended for native devices) or current connection `id`, shown in the
conversation satellite sensor's `satellites` attribute. Omit `satellite_id` or
use `all` to target all connected satellites, except for `activate_conversation`,
which requires one explicit satellite and disconnects the others. Browser IDs
change on reconnect. Manual listening does not unmute a muted microphone.
Replay synthesizes the last assistant response observed since the integration
API started. Broadcast announcements share one playback session, so
interrupting one satellite can stop the broadcast on the others.

| Event | When |
| --- | --- |
| `fulloch_wakeword_detected` | Voice turn starts |
| `fulloch_turn_ended` | Fulloch finishes speaking |

The dashboard's **Entities** tab blocks specific entities (locks, alarms) from voice control without affecting dashboard or automation access. Changes apply immediately.

Search-by-name music requests require a `spotify:` block and one-time OAuth setup
with `scripts/spotify_auth.py` (see `data/config.example.yml`). For *“shuffle the
Best Discovers playlist”*, Fulloch checks every page of visible playlists, tries
exact titles with and without the spoken label, then looks for a unique title
containing all requested words. An ambiguous or missing named playlist prompts
for clarification. Open-ended requests can also use semantic search.

For default playback and transport, `spotify.device_id` can specify an exact
Connect name or ID. Without it, Fulloch matches a Sonos `home_assistant.spotify_entity`
to a unique Spotify speaker by room name. With no HA music player configured,
Spotify can target the active device. [Spotify's device API](https://developer.spotify.com/documentation/web-api/reference/get-a-users-available-devices)
may omit Sonos or mark it restricted. Keep the HA player configured for that
case: [HA's Sonos integration](https://www.home-assistant.io/integrations/sonos/#playing-media)
can queue the full Spotify playlist link when Spotify is linked in the Sonos app.
Explicit room and multi-room requests use HA. Artist queues and other HA players
use a bounded set of tracks. Stop pauses playback; it does not power off Sonos.

## Obsidian Integration

Connect your Obsidian vault so Fulloch reads, writes, appends, and searches your notes by voice. The folder link is all that these standard note features require; Obsidian itself can be closed. The first time you connect, Fulloch offers to copy your existing notes into the vault as `Inbox/fulloch-import/`. Cloud sync (Remotely Save, etc.) is unchanged, Fulloch only sees the local vault.

The optional Fulloch plugin adds live Obsidian-app integration. It supplies the currently open note's path, tags, links, backlinks, frontmatter, and selected text to the assistant; immediately re-indexes edits made in Obsidian; and opens notes Fulloch has written. With **Enable edit/delete** turned on, it also permits explicit active-editor actions: insert at the cursor, replace selected text, rename the active note, and move it to Obsidian trash. The plugin is therefore useful whenever you want help with the note currently open in Obsidian, not only while typing.

**Setup (about 2 minutes):**

1. In Docker, mount the vault before the image name, for example
   `-v /path/to/your/ObsidianVault:/vault:rw`. Set **Settings → General → Notes
   directory** to the mounted path (`/vault` in the example), or to the vault's
   native path when running outside Docker. This is sufficient for ordinary Markdown notes.
2. For the optional plugin, use [`scripts/setup_obsidian.py`](scripts/setup_obsidian.py) to select the vault, download the plugin archive and reveal the pairing token. See [`scripts/OBSIDIAN.md`](scripts/OBSIDIAN.md). Extract the archive into `<your-vault>/.obsidian/plugins/fulloch/`, then enable the Fulloch plugin in Obsidian's **Settings → Community plugins** and enter the token.

   In the plugin settings, use the HTTPS dashboard URL (for example, `https://localhost` with port `8765`). A plain `localhost` value creates an insecure `ws://` connection, which Fulloch redirects and WebSockets cannot follow. The default self-signed dashboard certificate must be trusted on the computer running Obsidian; use the private-CA instructions above for a permanent trust setup.

Once the plugin connects, voice notes go straight to your vault. Closing Obsidian doesn't break anything; Fulloch remembers the notes directory and voice keeps working. Plugin controls are not part of the web setup/settings UI. Existing bridge configurations remain supported.

By default, voice can only create and append notes. Advanced users can configure `obsidian.allow_edit_delete` in config.yml for active-editor actions. Treat this as an explicit opt-in and disable it when no longer needed.

To point Fulloch at a different vault later, update the Notes directory or use the optional script's `--vault-path` argument.

The plugin reports host paths (e.g. `/Users/you/Documents/MyVault`), which
Fulloch inside Docker cannot see directly. After mounting the vault, map the
host path to the container path in `data/config.yml`:

```yaml
obsidian:
  path_translation:
    "/Users/you/Documents/MyVault": "/vault"
```

This mapping goes from host to container. Live context and immediate
re-indexing work in Docker, but automatic navigation from a container path
such as `/vault/note.md` back to Obsidian is unavailable when the paths differ.
Standard filesystem note features are unaffected.
