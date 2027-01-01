# Fulloch

[![GitHub Release][releases-shield]][releases] [![License][license-shield]](LICENSE) [![hacs][hacs-shield]][hacs]

<p align="center">
  <img src="fulloch.png" alt="Fulloch Logo" width="200">
</p>

_The **Ful**ly **Loc**al **H**ome Voice Assistant, a private voice layer for your notes, your home, and the web._

Fulloch is a private voice assistant that runs locally, works offline by default
and connects to your Home Assistant setup. Multi-lingual device control,
ask follow-up questions without repeating yourself and have Fulloch remember
your preferences across conversations. Fulloch can proactively spot patterns in device use, notice changes and suggest automations, calendar events or tasks for your approval.
Use it from any computer or phone browser, or add [voice satellites](https://github.com/liampetti/fulloch-satellite)
around your home. See [satellite setup](TECHNICAL_DETAILS.md#voice-satellites)
for supported devices.

## Development Disclosure

This project was developed with assistance from AI coding tools. If you don't want anything running on your home server that has been coded by AI (even if what you are running is AI itself), then stay away from this project.

## Why use Fulloch?

Home Assistant's native voice assistant is a great choice for straightforward smart-home control. Fulloch goes further, combining intelligent speech processing and early command recognition for responsive voice interactions. The advanced voice pipeline is coupled with the capabilities of a comprehensive personal AI assistant that proactively learns about your house and preferences. Everything is brought together in a single, locally hosted solution, without the complexity of selecting, testing, integrating and maintaining your own AI stack.

## Features

- **Local processing** - speech, notes, facts, and conversation history stay on your machine unless you enable an integration or remote language model that sends requests off-device.
- **Natural voice conversations** - use the browser dashboard or connected satellites; Fulloch keeps conversational context, supports follow-up turns, and lets you barge in with the wakeword
- **Smart-home control** - control [Home Assistant](https://github.com/home-assistant) lights, locks, covers, climate, media, calendars, todos, weather, and more in natural language
- **Fast, responsive multilingual commands** - **[HassIL-powered](https://github.com/OHF-Voice/hassil)** language matching and local fast paths handle common commands without waiting for a language model, bringing near-instant home control to multiple languages
- **Obsidian notes and memory** - read, write, append, and semantically search your [Obsidian](https://github.com/obsidianmd/obsidian-releases) vault by voice; remembered facts persist across restarts
- **Live answers** - get source-aware summaries through self-hosted [SearXNG](https://github.com/searxng/searxng) and save results to your vault
- **[Music Assistant](TECHNICAL_DETAILS.md#music-assistant)** - connect Home Assistant to discover speakers automatically, pick a default, play or shuffle playlists, browse search results with interactive cards, watch Now Playing and move music between rooms.
- **Deliberate research and planning** - queue deeper background investigations for comparisons, academic literature, travel, and finance.
- **[Proactive Learning](TECHNICAL_DETAILS.md#proactive-awareness-and-notification-cards)** - with Home Assistant and a local model, Fulloch automatically looks for changes while idle. Review suggestions in **Insights**. Home changes require your approval.
- **Home Assistant automation** - use the HACS integration for status, mic control, proactive speech, chat, calendar announcements, and scheduled research

## Quick installation

Install Docker Desktop (or Docker Engine) first. The first run downloads the selected speech models, so it needs an internet connection, several GB of free disk, and enough Docker memory for the wizard's displayed estimate. For the GPU image, install a current NVIDIA driver and NVIDIA Container Toolkit, then confirm `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi` works before launching Fulloch.

### CPU (macOS, Linux, Windows, ARM64)

The published CPU image is **multi-arch** (`linux/amd64` and `linux/arm64`).

```bash
docker run -d \
  --name fulloch-ai \
  --restart unless-stopped \
  --log-opt max-size=10m \
  --log-opt max-file=5 \
  --network host \
  -p 8765:8765 \
  -p 8766:8766 \
  -e DASHBOARD_HOST=0.0.0.0 \
  -v fulloch-data:/app/data:rw \
  ghcr.io/liampetti/fulloch:cpu
```

### GPU (Linux/Windows + NVIDIA)

```bash
docker run -d \
  --name fulloch-ai \
  --restart unless-stopped \
  --log-opt max-size=10m \
  --log-opt max-file=5 \
  --memory=16g \
  --memory-swap=16g \
  --gpus all \
  --network host \
  -p 8765:8765 \
  -p 8766:8766 \
  -e DASHBOARD_HOST=0.0.0.0 \
  -v fulloch-data:/app/data:rw \
  ghcr.io/liampetti/fulloch:latest
```

The GPU example caps container **system RAM** at 16 GiB and disables swap.
`--gpus all` does not cap VRAM. See [Docker memory limits and recovery](TECHNICAL_DETAILS.md#docker-memory-limits-and-recovery)
before choosing a limit for your models.

### Proxmox VE

One-command installers for Proxmox VE hosts include an LXC container for the CPU
image, and a VM with NVIDIA GPU passthrough for the GPU image:

```bash
bash -c "$(wget -qLO - https://raw.githubusercontent.com/liampetti/fulloch/main/proxmox/fulloch-install.sh)"
```

See [proxmox/README.md](proxmox/README.md) for the GPU variant, all options,
and uninstall instructions.

### Finish setup

Open the HTTPS URL shown by `docker logs fulloch-ai` and follow the wizard:
choose a preset and wakeword, then optionally connect Home Assistant and web
search. A self-signed certificate warning is expected on first visit; accept
it to use the browser microphone, or [install a trusted local certificate](TECHNICAL_DETAILS.md#trusted-lan-https).
Set a password in **Settings → Dashboard** before exposing the dashboard beyond
your trusted network.

The `fulloch-data` volume keeps your settings, downloads, and starter voice
references. See [first-run details](TECHNICAL_DETAILS.md#first-2-minutes),
[bind-mount permissions](TECHNICAL_DETAILS.md#docker-data-directory-permissions),
and [mobile app setup](TECHNICAL_DETAILS.md#paired-mobile-app-http-listener).

### OpenAI Endpoint

<img src="parloch.png" alt="Fulloch being Parloch" width="180" align="right">

Both images can use OpenAI-compatible endpoints such as Strata, Ollama or
LM Studio. In **Settings → AI & Model Priority**, choose **Add model or endpoint**
and **OpenAI-compatible API**. Enter the address, find or type the model ID
and test the connection. **Fulloch** stays on screen for local and LAN addresses. **Parloch**
appears when an off-network endpoint is active.

Drag entries or use the arrows to set their order, then save and restart.
Fast Commands run first. Fulloch skips unavailable entries and automatically
returns to the preferred one when it recovers. Expand **AI** on the dashboard
to see live availability. [Setup and failover behavior](TECHNICAL_DETAILS.md#model-cascade).

### Recovering Or Reconfiguring

Use **Settings** to change presets, voices, and integrations. Model changes
need a restart and may download weights or reopen setup. See [configuration and recovery](TECHNICAL_DETAILS.md#configuration)
for custom models, config-file options, and credentials.

## Model options

| Preset | GPU capacity class | AI | Speech-to-text | Text-to-speech |
| -- | -- | -- | -- | -- |
| Max | 32 GB | Qwen4 35B-A3B | Qwen 1.7B GPU | Qwen 1.7B GPU |
| Pro | 16 GB | Ornith 9B | Qwen 1.7B GPU | Qwen 1.7B GPU |
| Premium | 12 GB | Ornith 9B | Orukeet GPU | Pocket PyTorch GPU |
| Economy | 8 GB | Ornith 9B | Moonshine Base CPU | Kokoro CPU |
| Lite | No GPU required | Laya + regex | Moonshine Base CPU | Kokoro CPU |

These are hardware classes, not precise model-memory estimates. The wizard
recommends the highest available tier that fits; it falls back to Lite when
no GPU tier fits or GPU information is unavailable. Local LLM presets default
to 16,384 context tokens per slot with image attachments off. You can enable
image attachments per model in **Settings → AI & Model Priority**, choose
speech models in **Settings → Audio Models**, and
change voices in **Settings → Voice**. See [MODELS.md](MODELS.md) for other
backends, supported languages, and licenses.
See [Pocket TTS configuration](TECHNICAL_DETAILS.md#pocket-tts-configuration)
for language selection and switching.

The default wakeword is **Atticus**. Say “Atticus, turn on the lights” in
one breath, or pause after the name. You can also choose **Alexa** or
**Hey Jarvis** in the wizard or Settings.
All three run locally. See [wakeword sources and licenses](MODELS.md#wakeword)
and [verification behavior](TECHNICAL_DETAILS.md#wakeword-verification).

## Obsidian Integration

In Docker, add `-v /path/to/your/ObsidianVault:/vault:rw` before the image name,
then set **Settings → General → Notes directory** to `/vault`. The folder link
supports ordinary notes without a plugin. See [Obsidian setup](TECHNICAL_DETAILS.md#obsidian-integration)
for live editor context and path translation.

## Home Assistant Integration

To let Fulloch control devices, enter Home Assistant's LAN address and a
Home Assistant long-lived access token in the wizard or **Settings → Home
Assistant**. For HACS automations that call Fulloch, create a separate
**Fulloch integration token** under **Connect from Home Assistant** and enter
Fulloch's LAN address, port `8766`, and that token in Home Assistant. The
integration API uses plain HTTP; keep it on a trusted network.

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=liampetti&repository=fulloch&category=Integration)

See [Home Assistant connection and sensors](TECHNICAL_DETAILS.md#home-assistant-connection-and-sensors)
for private HTTPS certificates and sensor preferences, and the
[HACS reference](TECHNICAL_DETAILS.md#hacs-integration) for entities, actions,
events, and satellite targeting.

## Instant Commands

Common commands can skip the language model. Compound requests, vague
references such as *"turn it off"*, and conversation go to the full agent
when a language model is configured.

| Say | Does |
| -- | -- |
| *"turn on/off the fan"* | on / off |
| *"toggle the porch light"* | toggle |
| *"set the kitchen lights to 60 percent"* | brightness |
| *"dim / brighten the lights"* | dim (30%) / brighten (100%) |
| *"make the lamp blue"* | colour |
| *"turn the volume up / down"* | volume |
| *"lock / unlock the front door"* | lock / unlock |
| *"open / close the blinds"* | covers |
| *"play the Beatles"* | music search & play |
| *"stop"* · *"skip"* · *"resume"* | media control |
| *"set a timer for 5 minutes"* · *"list my timers"* | timers |
| *"what time is it"* | time |
| *"think about …"* · *"summarise your thinking"* | thinking mode |

### Laya semantic commands

The **Lite** preset uses [Laya](MODELS.md#semantic-command-routing) for more
flexible command phrasing without running a full language model.

## Reporting a Problem

Submit a [Bug Report](https://github.com/liampetti/fulloch/issues/new?labels=bug) or a [Feature Request](https://github.com/liampetti/fulloch/issues/new?labels=enhancement).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add tools and submit changes.

## Credits

See [MODELS.md](MODELS.md) for model download sources, licensing, and supported
[speech input](MODELS.md#asr-languages) and [speech output](MODELS.md#tts-languages) languages.

Voices in `data/voices/`:
- **`atticus` / `tulloch`** - generated with [Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) (Apache-2.0) from text descriptions; synthetic, not clones of real people
- **`cori`** - sample from [Piper](https://github.com/rhasspy/piper) `en_GB/cori/high` by Bryce Beattie, trained on LibriVox recordings (MIT / public domain)
- **Kokoro voices** - generated with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0)

## License

MIT - see [LICENSE](LICENSE).

***

[releases-shield]: https://img.shields.io/github/release/liampetti/fulloch.svg?style=for-the-badge
[releases]: https://github.com/liampetti/fulloch/releases
[license-shield]: https://img.shields.io/github/license/liampetti/fulloch.svg?style=for-the-badge
[hacs]: https://github.com/hacs/integration
[hacs-shield]: https://img.shields.io/badge/HACS-Custom-41BDF5.svg?style=for-the-badge
