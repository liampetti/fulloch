# Fulloch on Proxmox VE

Two standalone, one-command installers for Proxmox VE hosts. Neither needs the
community-scripts engine — they run straight from this repository (see
[docs/community-scripts-submission.md](../docs/community-scripts-submission.md)
for submitting them upstream).

| Script | Shape | Image | Use when |
|---|---|---|---|
| `fulloch-install.sh` | LXC container + Docker | `ghcr.io/liampetti/fulloch:cpu` | Default. Any x86-64 Proxmox host, no GPU. |
| `fulloch-gpu-install.sh` | q35/UEFI VM + Docker | `ghcr.io/liampetti/fulloch:latest` | You want the GPU presets and have an NVIDIA GPU to pass through. |

The GPU path is a **VM, not an LXC**: PCIe passthrough requires a VM, and the
helper-script ecosystem's LXC-only pattern is exactly why GPU Fulloch installs
are fiddly everywhere else. Inside the VM the flow is the boring one you may
already know — `hostpci` passthrough, NVIDIA driver, `nvidia-container-toolkit`,
`docker run --gpus all`.

## Requirements

**Both**

- Proxmox VE 7.3+ (8/9 are the tested targets), x86-64 host, root shell.
- Internet access on the host (template/cloud-image downloads) **and** in the
  container/VM (the first-run wizard downloads several GB of speech models).
- ~16 GiB free disk for CPU (40 GiB for GPU: the CUDA image is large).
- The CPU image is multi-arch (`:cpu` covers amd64+arm64), but Proxmox hosts
  are x86-64 in practice, so both scripts target amd64 templates.

**GPU additionally**

- IOMMU enabled on the host: `intel_iommu=on` (Intel) or
  `amd_iommu=on iommu=pt` (AMD) in `GRUB_CMDLINE_LINUX_DEFAULT`, then reboot.
  The script checks `/sys/kernel/iommu_groups` and tells you to fix this.
- "Above 4G Decoding" enabled in the host BIOS (required by recent GPUs with
  UEFI/OVMF).
- An NVIDIA GPU. The script auto-selects it when there is exactly one; with
  several, set `fulloch_gpu=<pci-address>`.
- The guest driver comes from the **NVIDIA CUDA repository** (driver ≥ 570,
  required by the image's CUDA 12.8 — Debian 12's packaged driver is older).

## Install

CPU (LXC):

```bash
bash -c "$(wget -qLO - https://raw.githubusercontent.com/liampetti/fulloch/main/proxmox/fulloch-install.sh)"
```

GPU (VM):

```bash
bash -c "$(wget -qLO - https://raw.githubusercontent.com/liampetti/fulloch/main/proxmox/fulloch-gpu-install.sh)"
```

Both scripts are safe to re-run: they refuse to touch an existing CT/VM ID and
replace any stale `fulloch-ai` container inside.

## Options

Every setting has a default; export any of them before the command to override.

| Variable | Default | Applies to | Meaning |
|---|---|---|---|
| `fulloch_ctid` / `fulloch_vmid` | next free ID | both | Container / VM ID |
| `fulloch_hostname` | `fulloch` / `fulloch-gpu` | both | Guest hostname |
| `fulloch_cores` | 4 / 8 | both | vCPUs |
| `fulloch_memory` | 8192 / 16384 (MiB) | both | RAM |
| `fulloch_disk` | 16 / 40 (GiB) | both | Root disk |
| `fulloch_storage` | `local-lvm` → `local-zfs` → `local` | both | Storage for disks |
| `fulloch_bridge` | `vmbr0` | both | Network bridge |
| `fulloch_ip` | DHCP | both | Static IP in CIDR notation |
| `fulloch_vlan` | — | CPU | VLAN tag |
| `fulloch_unprivileged` | 1 | CPU | 0 for a privileged container |
| `fulloch_gpu` | auto (single NVIDIA GPU) | GPU | PCI address, e.g. `01:00` |
| `fulloch_password` | generated, shown once | GPU | `fulloch` user password in the VM |
| `fulloch_image` | `:cpu` / `:latest` | both | Image to run (pin a version for reproducibility) |
| `fulloch_template` | newest Debian 12 via `pveam` | CPU | Explicit template volume |

## After installation

- Open the printed **dashboard URL** (`https://<ip>:8765`). The self-signed
  certificate warning on first visit is expected — accept it to use the browser
  microphone, or [install a trusted local certificate](../TECHNICAL_DETAILS.md#trusted-lan-https).
- Follow the **setup wizard** to pick a preset and wakeword. First run downloads
  the selected models (several GB); the dashboard answers once that finishes.
- Settings, models and voice references live in the `fulloch-data` Docker volume
  inside the container/VM, so `vzdump` backups of the CT/VM cover them.
- Resource changes: `pct set <ctid> -cores N -memory M` / `pct resize <ctid> rootfs +NG`,
  `qm set <vmid> -cores N -memory M` / `qm resize <vmid> scsi0 +NG`.

## Uninstall

```bash
# CPU
pct stop <ctid> && pct destroy <ctid>
# GPU
qm stop <vmid> && qm destroy <vmid> --purge
```

## Troubleshooting

- **Script failed midway** — both scripts keep the CT/VM for debugging and print
  the exact `pct enter` / `qm terminal` command.
- **No IP** — check the bridge name (`fulloch_bridge`); DHCP must be available
  on it. For a static IP pass `fulloch_ip=192.168.1.50/24` (CPU) or set the VM's
  `ipconfig0` (GPU).
- **`pveam` lists no Debian 12 template** — enable the pve-no-subscription
  repository, or point `fulloch_template=<storage>:vztmpl/<file>` at an
  existing template.
- **GPU VM won't start** — the host driver still owns the GPU: blacklist it
  (`blacklist nvidia` / `blacklist nouveau` in `/etc/modprobe.d/`), `update-initramfs -u`,
  reboot. Also confirm IOMMU and Above-4G-Decoding.
- **`nvidia-smi` fails inside the VM** — the script already reboots once; if it
  persists, check `dmesg | grep -i nvidia` in the VM (`qm terminal <vmid>`).
- **Guest agent never comes up (GPU)** — use the Web UI console / `qm terminal`;
  the Debian cloud image ships `qemu-guest-agent`, so a dead agent usually means
  cloud-init is stuck or networking is broken.

## Upstream listing

To get these listed on [community-scripts.org](https://community-scripts.org/),
follow [docs/community-scripts-submission.md](../docs/community-scripts-submission.md).