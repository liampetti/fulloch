#!/usr/bin/env bash
#
# Fulloch — one-command Proxmox VE installer (NVIDIA GPU, VM).
#
# GPU passthrough needs a VM (an LXC cannot take PCIe devices), so this script
# creates a q35/UEFI Debian 12 VM, passes the NVIDIA GPU (plus its HDMI audio
# function, when present) through, installs the NVIDIA driver from the CUDA
# repository (the image needs driver 570+ for CUDA 12.8 — newer than Debian 12
# ships), then nvidia-container-toolkit and Docker inside the VM, and runs the
# Fulloch GPU image.
#
# Host prerequisites (the script checks what it can and explains the rest):
#   - IOMMU enabled: 'intel_iommu=on' (Intel) or 'amd_iommu=on iommu=pt' (AMD)
#     on the kernel command line, then reboot.
#   - "Above 4G Decoding" enabled in the host BIOS (needed by recent GPUs).
#   - An NVIDIA GPU visible via lspci. With several NVIDIA GPUs, set
#     fulloch_gpu=<pci-address> (e.g. fulloch_gpu=01:00).
#
# Usage — paste into a root shell on the Proxmox host:
#   bash -c "$(wget -qLO - https://raw.githubusercontent.com/liampetti/fulloch/main/proxmox/fulloch-gpu-install.sh)"
#
# Optional environment overrides:
#   fulloch_vmid        VM ID             (default: next free ID)
#   fulloch_hostname    VM name           (default: fulloch-gpu)
#   fulloch_cores       vCPUs             (default: 8)
#   fulloch_memory      RAM in MiB        (default: 16384)
#   fulloch_disk        disk in GiB       (default: 40)
#   fulloch_storage     storage           (default: local-lvm, else local-zfs, else local)
#   fulloch_bridge      network bridge    (default: vmbr0)
#   fulloch_ip          static IP in CIDR (default: DHCP)
#   fulloch_gpu         GPU PCI address   (default: auto-detect the only NVIDIA GPU)
#   fulloch_password    VM login password (default: generated once, shown at the end)
#   fulloch_image       image to run      (default: ghcr.io/liampetti/fulloch:latest)
#
# Uninstall:  qm stop <vmid> && qm destroy <vmid> --purge
#
# This script is standalone — it needs no community-scripts engine. See
# docs/community-scripts-submission.md for submitting it upstream.

set -euo pipefail

info() { printf '\033[1;32m[fulloch-gpu]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[fulloch-gpu] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[fulloch-gpu] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

VMID=""
on_error() {
  warn "Installation failed. VM ${VMID:-<none>} was kept for debugging — inspect with 'qm terminal ${VMID:-<vmid>}' or remove with 'qm destroy ${VMID:-<vmid>} --purge'."
}
trap on_error ERR

# --- Preflight --------------------------------------------------------------------

[[ "$(id -u)" -eq 0 ]] || die "Run as root on the Proxmox VE host."
command -v qm >/dev/null 2>&1 || die "qm not found — this is not a Proxmox VE host."

# IOMMU must be active for PCIe passthrough.
shopt -s nullglob
IOMMU_GROUPS=(/sys/kernel/iommu_groups/*)
shopt -u nullglob
if [[ "${#IOMMU_GROUPS[@]}" -eq 0 ]]; then
  die "IOMMU is not enabled. Add 'intel_iommu=on' (Intel) or 'amd_iommu=on iommu=pt' (AMD) to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, run 'update-grub', reboot, then re-run this script."
fi

VMID="${fulloch_vmid:-}"
if [[ -z "$VMID" ]]; then
  VMID="$(pvesh get /cluster/nextid 2>/dev/null || true)"
  [[ -n "$VMID" ]] || die "Could not determine the next free VM ID. Set fulloch_vmid=<id> and re-run."
fi
if qm status "$VMID" >/dev/null 2>&1; then
  die "VM ${VMID} already exists. Set fulloch_vmid=<other-id> or destroy it first."
fi

# --- GPU selection ------------------------------------------------------------------

mapfile -t GPU_LINES < <(lspci -nn 2>/dev/null | grep -iE '(VGA|3D|Display)' | grep -i nvidia || true)
GPU="${fulloch_gpu:-}"
if [[ -z "$GPU" ]]; then
  if [[ "${#GPU_LINES[@]}" -eq 0 ]]; then
    die "No NVIDIA GPU found via lspci. Set fulloch_gpu=<pci-address> manually."
  elif [[ "${#GPU_LINES[@]}" -eq 1 ]]; then
    GPU="$(awk '{print $1}' <<< "${GPU_LINES[0]}")"
    info "Auto-selected GPU ${GPU}: ${GPU_LINES[0]#*: }"
  else
    warn "Multiple NVIDIA GPUs found:"
    for line in "${GPU_LINES[@]}"; do printf '  %s\n' "$line" >&2; done
    die "Set fulloch_gpu=<pci-address> (first column above) to choose one, then re-run."
  fi
fi

# Strip any function suffix so <base>.1 is the HDMI audio function, if present.
GPU_BASE="${GPU%%.*}"
AUDIO=""
if lspci -s "${GPU_BASE}.1" 2>/dev/null | grep -qi 'audio'; then
  AUDIO="${GPU_BASE}.1"
fi

HOST_DRIVER="$(lspci -k -s "$GPU" 2>/dev/null | awk -F': ' '/Kernel driver in use/ {print $2}' | head -1 || true)"
if [[ -n "$HOST_DRIVER" && "$HOST_DRIVER" != "vfio-pci" ]]; then
  warn "GPU is currently bound to '${HOST_DRIVER}' on the host. Proxmox rebinds it to vfio-pci when the VM starts; if the VM fails to start, blacklist the host driver and reboot."
fi

# --- Settings -------------------------------------------------------------------------

HOST="${fulloch_hostname:-fulloch-gpu}"
CORES="${fulloch_cores:-8}"
MEM="${fulloch_memory:-16384}"
DISK="${fulloch_disk:-40}"
BRIDGE="${fulloch_bridge:-vmbr0}"
IMAGE="${fulloch_image:-ghcr.io/liampetti/fulloch:latest}"

STORAGE="${fulloch_storage:-}"
if [[ -z "$STORAGE" ]]; then
  for candidate in local-lvm local-zfs local; do
    if pvesm status 2>/dev/null | awk -v s="$candidate" '$1 == s && $3 == "active" { found = 1 } END { exit !found }'; then
      STORAGE="$candidate"
      break
    fi
  done
fi
[[ -n "$STORAGE" ]] || die "No usable storage found. Set fulloch_storage=<storage> and re-run."

GENERATED_PASS=0
PASS="${fulloch_password:-}"
if [[ -z "$PASS" ]]; then
  PASS="$(tr -dc 'A-Za-z0-9' </dev/urandom | head -c 16)"
  GENERATED_PASS=1
fi

# --- VM ---------------------------------------------------------------------------------

info "Creating VM ${VMID} (${HOST}: ${CORES} vCPUs, ${MEM} MiB RAM, ${DISK} GiB on ${STORAGE}, GPU ${GPU} passed through)..."
QM_ARGS=(
  create "$VMID"
  --name "$HOST"
  --machine q35
  --bios ovmf
  --cpu host
  --cores "$CORES"
  --memory "$MEM"
  --balloon 0
  --net0 "virtio,bridge=${BRIDGE}"
  --ipconfig0 "ip=${fulloch_ip:-dhcp}"
  --scsihw virtio-scsi-pci
  --agent enabled=1
  --onboot 1
  --efidisk0 "${STORAGE}:1,pre-enrolled-keys=0"
  --hostpci0 "${GPU},pcie=1"
  --ciuser fulloch
  --cipassword "$PASS"
)
if [[ -n "$AUDIO" ]]; then
  QM_ARGS+=(--hostpci1 "${AUDIO},pcie=1")
fi
qm "${QM_ARGS[@]}" >/dev/null

# --- Disk from the Debian 12 cloud image ------------------------------------------------

QCOW2="/var/lib/vz/images/debian-12-genericcloud-amd64-${VMID}.qcow2"
CLOUD_URL="https://cloud.debian.org/images/cloud/bookworm/latest/debian-12-genericcloud-amd64.qcow2"
if [[ ! -f "$QCOW2" ]]; then
  info "Downloading the Debian 12 cloud image..."
  mkdir -p /var/lib/vz/images
  wget -q -O "${QCOW2}.part" "$CLOUD_URL" || die "Download failed: ${CLOUD_URL}"
  mv "${QCOW2}.part" "$QCOW2"
fi

info "Importing the disk into ${STORAGE}..."
qm importdisk "$VMID" "$QCOW2" "$STORAGE" >/dev/null || die "qm importdisk failed — see output above."
DISK_VOL="$(pvesm list "$STORAGE" --vmid "$VMID" 2>/dev/null | awk '{ for (i = 1; i <= NF; i++) if ($i == "image") { print $1; exit } }')"
[[ -n "$DISK_VOL" ]] || die "Imported disk volume not found on ${STORAGE}."
qm set "$VMID" --scsi0 "${DISK_VOL},discard=on,iothread=1" >/dev/null
qm resize "$VMID" scsi0 "${DISK}G" >/dev/null
qm set "$VMID" --ide2 "${STORAGE}:cloudinit" >/dev/null
qm set "$VMID" --boot order=scsi0 >/dev/null

# --- Boot, wait for cloud-init + guest agent ----------------------------------------------

info "Starting VM (first boot runs cloud-init and grows the disk; a few minutes)..."
qm start "$VMID"

wait_for_agent() {
  local tries="$1"
  for _ in $(seq 1 "$tries"); do
    if qm agent "$VMID" ping >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  return 1
}
wait_for_agent 90 || die "Guest agent did not respond within ~7.5 minutes. Check 'qm terminal ${VMID}' and the Web UI console; the Debian cloud image ships qemu-guest-agent, so a dead agent usually means cloud-init is still running or networking is broken."

# Marker-based check — do not rely on qm guest exec exit codes.
NET_OK=""
for _ in $(seq 1 24); do
  out="$(qm guest exec "$VMID" -- /bin/bash -c 'getent hosts deb.debian.org >/dev/null 2>&1 && echo NET_OK' 2>/dev/null || true)"
  [[ "$out" == *NET_OK* ]] && { NET_OK=1; break; }
  sleep 5
done
[[ -n "$NET_OK" ]] || die "VM ${VMID} has no working network/DNS. Check the bridge (${BRIDGE}) and 'qm terminal ${VMID}'."

# --- Driver + Docker + toolkit inside the VM ------------------------------------------------

info "Installing NVIDIA driver, Docker and nvidia-container-toolkit inside the VM (10-20 minutes)..."
GUEST_SCRIPT=$(cat <<'GUEST_EOF'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo ">>> apt prerequisites"
apt-get update -qq
apt-get install -y -qq linux-headers-amd64 curl gnupg ca-certificates >/dev/null

# The Fulloch GPU image is CUDA 12.8, which needs an NVIDIA driver >= 570.
# Debian 12's packaged driver tops out at 535, so use the CUDA repository.
echo ">>> NVIDIA CUDA repository"
curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb
dpkg -i /tmp/cuda-keyring.deb
apt-get update -qq

echo ">>> NVIDIA driver (cuda-drivers)"
apt-get install -y -qq cuda-drivers >/dev/null

echo ">>> Docker"
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian ${VERSION_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update -qq
apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-compose-plugin >/dev/null
systemctl enable --now docker

echo ">>> nvidia-container-toolkit"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt-get update -qq
apt-get install -y -qq nvidia-container-toolkit >/dev/null
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

echo ">>> FULLOCH_GUEST_DONE"
GUEST_EOF
)
out="$(qm guest exec "$VMID" --pass-stdin --timeout 3600 -- /bin/bash -s <<< "$GUEST_SCRIPT" 2>&1 || true)"
if [[ "$out" != *FULLOCH_GUEST_DONE* ]]; then
  printf '%s\n' "$out" >&2
  die "In-guest setup failed (output above). The VM was kept — debug with 'qm terminal ${VMID}'."
fi

# --- Verify GPU, run Fulloch ------------------------------------------------------------------

info "Verifying GPU access inside the VM..."
out="$(qm guest exec "$VMID" -- /bin/bash -c 'modprobe nvidia 2>/dev/null; nvidia-smi -L' 2>&1 || true)"
if [[ "$out" != *"GPU "* ]]; then
  warn "nvidia-smi not ready — rebooting the VM once to load the fresh driver..."
  qm reboot "$VMID" >/dev/null 2>&1 || true
  wait_for_agent 60 || die "VM did not come back after reboot."
  out="$(qm guest exec "$VMID" -- /bin/bash -c 'nvidia-smi -L' 2>&1 || true)"
fi
[[ "$out" == *"GPU "* ]] || { printf '%s\n' "$out" >&2; die "nvidia-smi still failing inside the VM (output above)."; }
info "GPU visible: $(grep -m1 'GPU ' <<< "$out" || true)"

info "Starting Fulloch..."
out="$(qm guest exec "$VMID" --pass-stdin --timeout 300 -- /bin/bash -s <<EOF
set -euo pipefail
docker volume create fulloch-data >/dev/null
docker rm -f fulloch-ai >/dev/null 2>&1 || true
docker run -d \\
  --name fulloch-ai \\
  --restart unless-stopped \\
  --log-opt max-size=10m --log-opt max-file=5 \\
  --gpus all \\
  --network host \\
  -e DASHBOARD_HOST=0.0.0.0 \\
  -v fulloch-data:/app/data:rw \\
  ${IMAGE}
sleep 5
docker ps --filter name=fulloch-ai --format '{{.Status}}'
EOF
)" || true
[[ "$out" == *"Up"* ]] || { printf '%s\n' "$out" >&2; die "Fulloch container did not start (output above)."; }

VM_IP=""
for _ in $(seq 1 12); do
  VM_IP="$(qm guest exec "$VMID" -- /bin/bash -c 'hostname -I' 2>/dev/null | awk '{print $1}' | tail -1 || true)"
  [[ -n "$VM_IP" ]] && break
  sleep 5
done

trap - ERR

info "Fulloch is starting. The first boot runs the setup wizard and downloads the selected speech models (several GB) — expect a few minutes before the dashboard answers."

cat <<EOF

  VM        : ${VMID} (${HOST})
  GPU       : ${GPU}${AUDIO:+ (+ audio ${AUDIO})}
  Dashboard : https://${VM_IP:-<vm-ip>}:8765
              Self-signed certificate — accept the browser warning, or install
              a trusted local certificate (see TECHNICAL_DETAILS.md).
  Console   : qm terminal ${VMID}
  Logs      : qm guest exec ${VMID} -- docker logs -f fulloch-ai
  Uninstall : qm stop ${VMID} && qm destroy ${VMID} --purge
EOF

if [[ "$GENERATED_PASS" -eq 1 ]]; then
  cat <<EOF

  The generated 'fulloch' login password is shown ONCE (also in the VM config):
      qm config ${VMID} --current | grep cipassword
  Change it any time with:  qm set ${VMID} --cipassword <new>

  The cloud image copy at ${QCOW2} can be deleted to reclaim disk space.
  The VM's RAM (${MEM} MiB) is the memory boundary for Fulloch; to add Docker's
  own cap, set --memory/--memory-swap on the container as in the README's GPU
  example.
EOF
fi