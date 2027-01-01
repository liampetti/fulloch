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
wakeword tuning, barge-in, timezone overrides, music player selection, native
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

## Household profiles and Voice ID

**Pre-release — experimental.** Household profiles and Voice ID are off by
default and are offered as a pre-release build for testing, not as a
supported general feature. Household mode is opt-in via
`household.enabled: true` in `config.yml` and applies on restart. While it is
off every path behaves exactly as before: one shared vault, one conversation
history, no per-person identity. When on, the dashboard gains **People** and
each person's data is stored separately under `data/`:

| Store | Path | Contents |
|---|---|---|
| Profiles | `data/profiles.json` | display name, PBKDF2 PIN verifier, vault binding, optional `calendar.*`/`todo.*` entity overrides, Voice ID reference flag, shared-mic consent (owner-only file permissions) |
| PIN sessions | `data/profile_sessions.json` | short-lived dashboard sessions (15 min idle / 8 h absolute), revoked on lock, PIN reset or profile deletion |
| Private vault | `data/people/<id>/vault/` (or an operator-bound directory) | notes, `fulloch_facts.md`, the person's own vault content |
| General household store | `notes.path` root + `conversations.sqlite3` beside `config.yml` | the shared notes and chat history every single-user install uses; unidentified context (no PIN session, unmatched voice) falls back to it, so enabling profiles never partitions the household's own data |
| Voice reference | `data/people/<id>/voice.json` | the embedding plus model/preprocessing metadata — never audio |
| Conversations | per-user SQLite via `user_db_path` | active chat state, search index, lessons, titles |

**Per-person Home Assistant entities.** A profile may carry optional
`calendar_entity` / `todo_entity` overrides (validated `calendar.*` /
`todo.*` entity ids, operator-managed from **People**). They ride on the
bound `UserIdentity`; the calendar and todo tools use the override when the
person is identified and otherwise the shared autodetected/configured
entities. `create_calendar_event` writes to the override when set, and the
reminder poll covers the shared reminder calendar plus every enabled
profile's override so personal reminders still fire. Turn-recall HA reads
are cached per identity scope so one person's digest never leaks to
another's turn.

**Upgrading an existing installation.** No migration is required: the
general household store — the configured notes root and the legacy
`data/conversations.sqlite3` — keeps serving unidentified context exactly
as before, and profiles only add private stores on top. Optionally, an
operator can *claim* the existing notes as one profile's private vault with
`scripts/migrate_household_data.py` (never inferred from a name fact). It
records a pre-validated plan in `data/household_migration.json` (copy the
global notes root into the profile vault, bind an external vault in place,
or start clean), never touches the shared conversation database, revokes
the profile's old sessions, enables household mode **last**, and rolls
every completed step back on failure — a re-run resumes the recorded plan
or reports a committed one. Plans recorded under the older model that moved
the database are refused; delete the record and re-plan. Stop the dashboard
before running it; it does not coordinate with a live server.

Identity is always resolved server-side: the dashboard middleware binds the
PIN session from the profile cookie, and the turn worker binds a voice match.
A user id supplied by a prompt, tool argument or client header is never
honoured. Notes tools, prompts, conversation lookups, background jobs,
reports, notifications and the Home Assistant integration all resolve their
store from the bound identity; private items are excluded from household
views and from the HA listener.

**Voice ID** enrolment (dashboard → My profile → Voice ID) records three
fixed prompts plus one trial phrase through the browser microphone. Raw clips
live in memory only, are checked for speech quality and consistency, and are
discarded after the trial; nothing is learned silently from conversations.
The committed reference is a single normalised embedding produced by one of
two frozen pretrained models — `speechbrain/spkrec-ecapa-voxceleb` (default,
Apache 2.0) or `pyannote/wespeaker-voxceleb-resnet34-LM` (CC BY 4.0) — pinned
by revision in `core/voice_id.py` together with a preprocessing version. A
reference built under a different revision or preprocessing version is stale
and requires re-enrolment; old vectors are never silently reinterpreted. At
load time the pinned revision is materialised from the local Hugging Face
cache; because the app deliberately runs with `HF_HUB_OFFLINE=1` after setup,
a model that is not cached yet is downloaded in a separate *online*
subprocess — the same explicit-download pattern Pocket TTS uses — on first
enrolment (~80 MB for the default model). A failed download surfaces as a
clear 503 on the enrolment route and degrades recognition turns to guests.
Matching accepts the best profile only when cosine similarity clears
`MIN_SIMILARITY` (0.75) and beats the runner-up by `MARGIN_THRESHOLD` (0.05);
anything else stays unknown. Deleting a Voice ID removes the stored reference
and its cached vectors immediately, and setup backups never include voice
references or the `data/people` tree.

**Shared-microphone recognition** (per satellite, off by default) matches an
opted-in speaker to a turn without changing any existing routing:

- A satellite only matches when its **Recognise speakers** switch is on
  (`POST /satellites/{id}/recognise-speakers`, household-gated) *and* the
  person has allowed Voice ID on shared microphones (`allow_shared_mic` in
  their profile). Revoking consent excludes them from matching immediately —
  the matching view is rebuilt from the store on every pass, and consent,
  profile enablement and the reference are re-checked after a match before
  the turn is bound.
- A personal browser mic or typed chat carrying a valid PIN session always
  wins: the handshake captures the session server-side (never echoed to the
  client) and the turn worker prefers it over any voice match. A match can
  never switch profiles.
- Deterministic fast-path commands (lights, time, …) and provisional,
  too-short or unavailable audio skip recognition entirely — no model import,
  warm-up or inference. The fast-path decision is computed once, without side
  effects, and reused by every gate that consults it.
- The dispatch thread snapshots a bounded PCM window (1.5–12 s, truncated)
  into an independent buffer before queueing the turn; the worker never
  fetches "the latest audio". Canceled and superseded turns drop their
  snapshots.
- Matching runs on a helper thread bounded by `SPEAKER_IDENTIFY_TIMEOUT_S`
  (5 s); a cold model or stuck scoring degrades the turn to a guest rather
  than stalling it, and a late result is discarded. Each utterance resolves
  independently — nothing is inherited across turns or rooms.
- Outcome telemetry (`speaker_identity`) records the decision reason
  (session/matched/guest/timeout/no enrolments/error/profile gone/consent
  revoked) and latency only — never audio, transcripts or embeddings.

The recognition contract is covered by `tests/test_speaker_recognition.py`
(counting fake embedder, no models or network); isolation, session,
enrolment and migration flows are covered by `tests/test_household_isolation.py`,
`tests/test_profile_auth.py`, `tests/test_voice_routes.py`,
`tests/test_voice_id_wizard.py`, `tests/test_voice_id_models.py` and
`tests/test_household_migration.py`. Synthetic
pilot measurements for both models are recorded in
`docs/multi-user-voice-id-plan.md`.

## Language Learning (pre-release)

**Pre-release — experimental.** The language-learning tutor is off by default
and is offered as a pre-release build for testing, not as a supported general
feature. Enable it with `language_learning.enabled: true` in `config.yml` and
restart; the dashboard then shows **Learn** in the sidebar, where you can
practise languages such as English, German or French by typing or, with a
supported voice setup, by speaking. Saved practice conversations remain
readable while Learn is off.

## Proactive awareness and notification cards

Fulloch automatically investigates while idle when Home Assistant is
configured with a token and a local model is serving requests. This also
applies to upgrades where `proactive.enabled` was omitted. An explicit
`enabled: false` is preserved. Change **Enable proactive investigations**
in **Settings → Proactive Learning** or `config.yml`, then restart.
Proactive internet access and installation of HA automations, scripts and
scenes are separate permissions, both off by default. These two switches
apply live. The dashboard preserves all other `config.yml` overrides.
The single-user inbox lives at `data/notifications.json`.

**Insights → Proactive Learning** shows whether the scheduler is active,
waiting or disabled, why it is waiting, and the last start and next planned
attempt for general discovery. Times display in the browser's timezone.
The daily budget includes saved checks across all profiles. The saved check
count covers only the current inbox and excludes paused, expired and
web-disabled checks. Select **Saved checks** to follow a question daily,
review history, pause or delete a check. Findings, notifications and
routine proposals appear directly under the overview.

**Run investigation now** requests general discovery on the existing worker.
It skips the randomized delay, uses one daily slot when work starts and
schedules the next attempt after the run. It cannot override quiet hours,
model locality, foreground activity or the daily limit. Duplicate requests
are refused during queued or running work. If conditions change before
dispatch, the request is dropped. In household mode use the installation
account in Household Insights with no personal profile unlocked.

In `config.yml`, you can set the minimum discovery interval to 1–72 hours
(actual gap up to 1.5×), the shared daily budget to 1–12 runs and spoken
check-ins to 0–4 per day. Restart after editing the file.
Quiet hours and check-in windows use
household local time and may cross midnight. `00:00-00:00` disables quiet
hours. Recall and spoken check-ins work independently of idle investigations.
Enabling web access or HA installation prompts for confirmation at save time.

**Per-turn context recall** (on by default) ranks individual saved facts,
notes, pending todos and upcoming calendar events before building the prompt.
It skips social and very short turns and runs once when a model call is needed.
The digest contains up to four distinct results within `turn_context_max_chars`
(default 700). Both reads share a 1.2-second deadline. Home Assistant results
are cached for two minutes and scored again for each turn. An explicit request
such as “What do you remember about me?” can retrieve a longer, bounded list
of current facts. The Facts tab shows the complete file.

`min_relevance` applies even with background investigations disabled. It sets
the minimum cosine similarity for semantic results (including document search)
or the fraction of meaningful query terms matched for keyword results. These
are retrieval scores, not probabilities. A semantic append needs at least 0.60;
investigation searches need at least 0.65 and exclude saved facts and generated
reports. A higher configured threshold takes precedence. The first scan after
upgrading rebuilds the local index to give each fact its own embedding.

**Local discovery** uses the available read-only tools and Home Assistant's
cached entity domains and device classes to choose topics. For example, a
temperature sensor makes climate history relevant, while a home without
power or energy sensors skips meter prompts once discovery is complete.
Fulloch excludes blocked devices from examples and only supplies entity IDs
when history is available. Single-user investigations may also draw on the
calendar, tasks, notes and recent conversations. Findings are schema-
validated; invalid output drops the whole run silently. A finding can file a
notification card, and with `auto_deep_think: true` queue a **read-only** Deep
Think report whose finished page links from the card. The engine never runs
while a foreground turn, a live satellite, or a Deep Think job owns the
assistant, stays dormant while the active model cascade is remote, and yields
instantly to conversation.

**Saved investigations and preferences:** Fulloch uses HA device names
and built-in research guidance automatically. Existing personal corrections
and playbooks remain active and can be removed under **Saved checks**.
See [live checks and advanced options](docs/proactive-learning.md).
Saved checks share the background run budget across profiles. The counter
resets at local midnight or on restart.
With a budget above one, the scheduler reserves a slot for general discovery.
External monitoring requires `allow_web` plus approval per saved query.
In household mode general discovery uses only home and energy overviews.
Profiles have private saved checks and inboxes; open Insights after unlocking
to read them. Household mode suppresses card broadcasts and announcements.

**General discovery filing limits:** Both model-rated confidence and usefulness must reach
`min_confidence` (default 0.80). Fulloch checks quoted evidence against the
run's tool results and ranks candidates by confidence × usefulness. It files
at most one finding per run and two per local day, including at most one fact
suggestion. Recent cards, including dismissals, suppress repeated topics and
evidence for seven days while retained in the inbox. A run can produce no cards.

**Cards** (`insight`, `automation_suggestion`, `report`, `event`,
`fact_suggestion`, `fact_review`, `guidance_proposal`, `learned`) carry
evidence references and are deduplicated by fingerprint.
`max_cards` and `retain_days` control inbox retention.
A card can be read, dismissed, or acted on: read aloud, open a report, queue a
Deep Think report, add a calendar event, add a todo, or create an automation.

**Suggested facts:** With Home Assistant configured and investigations enabled,
`suggest_facts` allows proposals supported by distinct quotes from at least
two notes or user statements. Both scores must reach at least 0.90. Checks for
contradictions, sensitive content and similar existing facts are conservative
heuristics. Review the evidence in **Insights → Remember or edit**, then
**Confirm** to save to `fulloch_facts.md`. Reading or dismissing never saves.
By voice, ask Fulloch to read the suggestion, then say “remember that fact”
within five minutes in the same conversation and on the same satellite.
Only the dashboard supports editing before approval. Pending proposals expire
after seven calendar days or at an earlier quoted end date. A saved temporary
fact has an `[until YYYY-MM-DD]` prefix and drops out of recall after that day.

**Fact review:** The prompt block that carries saved facts is capped at
`facts.block_max_chars` (config-file only, default 1600, 400–20000; raise it
to keep more facts in context). Every investigation run also checks the saved
facts deterministically — no model involvement. When a fact expires within 14
days, or the block passes 80% of its cap, Insights receives at most one quiet
review card per week. The dashboard shows the same warning as a badge on the
Facts nav item and a banner in the Facts tab; the oldest facts drop out of the
block first, newest always ride.

**Card approvals:** Card taps (dashboard) and
spoken confirmations (voice) go through the same executor, so both record an
identical decision. Spoken confirmations must state the request — "set that
automation up", "schedule that on my calendar" — and each authorizes exactly
one action; a bare "yes" never confirms a card action.

**Automation creation is opt-in** (`create_automations: true`, default
`false`). HA's documented REST API cannot create automations; the UI-managed
config endpoint works in practice but is undocumented, so a confirmed card
submits the YAML there, **verifies it by reading the config back**, and only
then reports success. Definite refusals fall back to a draft under
`fulloch-automations/` in the vault. If installation is uncertain, inspect HA
before retrying. The dashboard shows the full YAML before confirmation.
The same setting permits reviewed HA scripts and scenes in single-user mode.
Configuration writes require an HA admin token. Read-back verifies the saved
definition; check actual device operation separately. Calendar and todo
approvals use their own HA services regardless of this setting.

**Voice check-ins** (`announce_max` per day inside `announce_window`, `0` =
cards only) propose unread cards at a randomised moment: *"You've got three
new insights — want me to read them, or would you rather look in the app?"*
The microphone stays open for the answer, which routes through the normal
conversation path. Check-ins never fire during an active turn, a learning
lesson, or while the models are still warming, and same-day check-ins stay
well spaced apart.

**Home Assistant surface:** in single-user mode the token-authenticated integration API serves
`GET /notifications` (read-only — acting on a card stays on the dashboard and
voice paths), and mirrors every new card on its SSE stream as
`notification_created`, which the HACS integration fires as the
`fulloch_notification_created` bus event (attributes `card_id`, `kind`,
`title`, `unread`). The integration receives only metadata for suggested
facts. Reading or updating a card does not trigger a second creation event.
In household mode this endpoint returns an empty inbox and card events are
suppressed. Private research jobs stay off the integration API.

**Privacy:** investigations run on a local model unless `allow_remote_model: true`
opts them into a remote or capable tier. `allow_web: false` also
restricts follow-up reports to local tools. Ordinary chat sends selected
context to the model serving that turn, including a remote model if configured.
The local inbox contains evidence and pending suggestions. Finding telemetry
records scores and rejection reasons without quotes or fact text.
Run telemetry lands in `data/logs/telemetry.jsonl`
(`turn_context`, `proactive_run`, `proactive_finding`,
`notification_created`, `proactive_announcement`).

```yaml
# === Proactive awareness =============================================
proactive:
  turn_context: true          # quick per-turn recall of notes/calendar/todos (default on)
  turn_context_max_chars: 700
  min_relevance: 0.55         # semantic or keyword retrieval
  min_confidence: 0.80        # minimum for each finding score
  suggest_facts: true         # propose facts for review during investigations
  enabled: true               # set false to stop idle investigations; restart required
  investigate_min_hours: 6    # randomised minimum gap between runs
  max_runs_per_day: 4
  quiet_hours: "23:00-07:00"
  allow_web: false            # proactive Deep Think web access and approved external checks
  allow_remote_model: false   # investigations, saved checks and reports may use a remote/capable model
  auto_deep_think: true       # findings may queue a read-only report
  create_automations: false   # approved HA automations, scripts and scenes
  announce_max: 2             # randomised voice check-ins per day (0 = cards only)
  announce_window: "08:00-21:00"
  max_cards: 40               # store trim limits
  retain_days: 14
```

**Live check:** while signed in to a ready dashboard, run this in its browser
console to add a sample card without waiting for an idle investigation:

```js
await fetch('/notifications/test', {
  method: 'POST', headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({kind: 'fact_suggestion'})
})
```

Cancel an edit and check that **Facts** has not changed. Reopen the card,
replace the example with a real preference and confirm. Try a related question
and an unrelated one in separate new chats. The injector reuses the same
sample within the hour and bypasses investigation scoring. To test discovery,
select **Run investigation now** in Insights and check
`proactive_run` and `proactive_finding` telemetry. A run can finish without a card.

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

An entry can declare `capability: capable` (alongside its prompt-scaling use:
capable tiers get fewer few-shot examples). Research-shaped work — explicit
research requests, continuations of an active plan, and Deep Think reports —
prefers a ready capable tier when one exists, then falls back to any ready
tier; quick single-domain turns keep the list order. A single-model install
sees no change. Capable remote tiers also get wider default read/generation
timeouts and larger output ceilings than the compact defaults sized for a 9B;
pin `read_timeout`/`generation_timeout` per entry to override. Nothing sends
prompts to an endpoint you have not configured.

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
| `fulloch_notification_created` | A notification card is filed (attributes: `card_id`, `kind`, `title`, `unread`) — see [Proactive awareness](#proactive-awareness-and-notification-cards) |

An automation can react to findings, e.g. notify a phone when Fulloch files
an insight, or log titles to a file:

```yaml
automation:
  - alias: Ping me when Fulloch finds something
    trigger:
      - platform: event
        event_type: fulloch_notification_created
    action:
      - service: notify.mobile_app
        data:
          title: "Fulloch: {{ trigger.event.data.title }}"
```

The dashboard's **Entities** tab blocks specific entities (locks, alarms) from voice control without affecting dashboard or automation access. Changes apply immediately.

### Music Assistant

Connect your speakers and providers (including Spotify if desired) in Music
Assistant. In Home Assistant, add the [Music Assistant integration](https://www.home-assistant.io/integrations/music_assistant/)
under **Settings → Devices & services**. Enter your HA URL and access token in
Fulloch. Discovery runs on login, on first use and every five minutes. **Entities
→ Refresh** picks up changes immediately. No separate music login is required.

Try “What’s playing?”, “What’s up next?”, “Shuffle my road trip playlist”,
“Play Blue by Guest in the kitchen”, “Add Blue to the queue” or “Move the music
to the office”. Named playlists are matched across every library page. When
several saved playlists satisfy a loose name, the one that clearly dominates the
rest — or your only favorite — plays automatically and confirmation says it was
the closest match; near-ties still leave the choice to you with a list. Tracks
and artists behave the same way: a result that clears no confidence bar still
plays when it clearly leads the field, flagged as a closest match. A single
favorite breaks ties between identical titles. Otherwise rename one or mark a
favorite in Music Assistant. Open-ended requests can use semantic playlist
matching. Search ranking uses MA library membership, favorites and the
library's most-played tracks and artists to break close ties; HA does
not expose the old Spotify account's top-track and top-artist statistics.

Assign players to HA areas for voice and typed room selection. A unique native
speaker with matching manufacturer, model and device name can supply a missing
area. Follow-up controls remember the caller’s player for 15 minutes. Stop
pauses. An unknown explicit target or an unresolved group does not redirect.
Optional **Settings → Home Assistant** overrides:

- `music_entity`: default player when there is no applicable room. Without a
  default, a unique preferred, sole or uniquely playing speaker can be selected.
- `music_everywhere`: one speaker or an existing synchronized MA group. Otherwise
  name an MA group “Everywhere”. Fulloch never joins players automatically.
- `music_explicit_only`: comma-separated MA entity IDs. These players must be
  named, even on follow-ups. A group containing one is excluded.

For “announce on the kitchen speaker that dinner is ready”, expose one allowed
HA TTS engine. Regular voice satellite messages still use satellite speech.
Music account credentials and the `spotify:` block are no longer used by the
server. A legacy `home_assistant.spotify_entity` can identify a matching MA
speaker until you select a new default. Direct Spotify Connect-only setups need
to expose their players through Music Assistant. Satellite firmware provisioning
is independent.

### Music setup and dashboard

The setup wizard discovers Music Assistant automatically from the saved Home
Assistant connection and offers the detected speakers as the default. **Settings
→ Music Assistant** replaces the raw music entity inputs with a speaker table
(Default, Everywhere, Only when named), a read-only routing test, a Music
Assistant link and diagnostics including the last discovery time. Changes save
without a restart; a speaker marked “Only when named” cannot be chosen as the
default or Everywhere, and groups containing one are excluded everywhere.

By default, the dashboard shows a **Now playing** bar when a discovered player is
playing or paused: artwork, track, speaker, progress, volume, queue, shuffle
and an explicit transfer control (no implicit moves). The **−** button in the
top-right corner minimizes the bar without interrupting playback. Your browser
remembers this choice across reloads and playback sessions. To restore the bar,
select the music note beside Search in the sidebar while a player is playing
or paused.

Search and library answers attach interactive result cards: choose the exact item and speaker,
then play or queue it. Ambiguous playlist names stay separate rather than
guessing; choices expire after 30 minutes, are bound to the signed-in profile,
and the server re-validates the speaker and its instance before any write.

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
