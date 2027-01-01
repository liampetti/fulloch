#!/usr/bin/env bash
#
# Fulloch — one-command Proxmox VE installer (CPU, LXC container).
#
# Creates a Debian 12 LXC on the Proxmox VE host, installs Docker inside it,
# and runs the Fulloch CPU image from GHCR. The first boot starts Fulloch's
# setup wizard, which downloads the selected speech models — the container
# needs internet access, ~16 GB of free disk, and 8 GiB+ of RAM.
#
# Usage — paste into a root shell on the Proxmox host:
#   bash -c "$(wget -qLO - https://raw.githubusercontent.com/liampetti/fulloch/main/proxmox/fulloch-install.sh)"
#
# Every setting has a default; override by exporting before running:
#   fulloch_ctid          container ID          (default: next free ID)
#   fulloch_hostname      container hostname    (default: fulloch)
#   fulloch_cores         CPU cores             (default: 4)
#   fulloch_memory        RAM in MiB            (default: 8192)
#   fulloch_disk          root disk in GiB      (default: 16)
#   fulloch_storage       storage for rootfs    (default: local-lvm, else local-zfs, else local)
#   fulloch_bridge        network bridge        (default: vmbr0)
#   fulloch_ip            static IP in CIDR     (default: DHCP)
#   fulloch_vlan          VLAN tag              (default: none)
#   fulloch_unprivileged  1 (default) or 0
#   fulloch_image         image to run          (default: ghcr.io/liampetti/fulloch:cpu)
#   fulloch_template      existing template volume (default: newest Debian 12 via pveam)
#
# Uninstall:  pct stop <ctid> && pct destroy <ctid>
#
# This script is standalone — it needs no community-scripts engine. See
# docs/community-scripts-submission.md for submitting it upstream.

set -euo pipefail

info() { printf '\033[1;32m[fulloch]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[fulloch] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[fulloch] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

on_error() {
  warn "Installation failed. Container ${CTID:-<none>} was kept for debugging — inspect with 'pct enter ${CTID:-<ctid>}' or remove with 'pct destroy ${CTID:-<ctid>}'."
}
trap on_error ERR

# --- Preflight ----------------------------------------------------------------

[[ "$(id -u)" -eq 0 ]] || die "Run as root on the Proxmox VE host."
command -v pct >/dev/null 2>&1 || die "pct not found — this is not a Proxmox VE host."

CTID="${fulloch_ctid:-}"
if [[ -z "$CTID" ]]; then
  CTID="$(pvesh get /cluster/nextid 2>/dev/null || true)"
  [[ -n "$CTID" ]] || die "Could not determine the next free container ID. Set fulloch_ctid=<id> and re-run."
fi
if pct status "$CTID" >/dev/null 2>&1; then
  die "Container ${CTID} already exists. Set fulloch_ctid=<other-id> or destroy it first."
fi

HOST="${fulloch_hostname:-fulloch}"
CORES="${fulloch_cores:-4}"
MEM="${fulloch_memory:-8192}"
DISK="${fulloch_disk:-16}"
BRIDGE="${fulloch_bridge:-vmbr0}"
UNPRIV="${fulloch_unprivileged:-1}"
IMAGE="${fulloch_image:-ghcr.io/liampetti/fulloch:cpu}"
NET0="name=eth0,bridge=${BRIDGE},ip=${fulloch_ip:-dhcp}"
if [[ -n "${fulloch_vlan:-}" ]]; then
  NET0="${NET0},tag=${fulloch_vlan}"
fi

# Rootfs storage: first active of the usual candidates.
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

# --- Debian 12 template ---------------------------------------------------------

if [[ -n "${fulloch_template:-}" ]]; then
  VOLUME="$fulloch_template"
else
  info "Looking up the current Debian 12 template..."
  pveam update >/dev/null 2>&1 || true
  TEMPLATE="$(pveam available 2>/dev/null | grep -oE 'debian-12-standard[^ ]*_amd64\.tar\.(zst|gz)' | sort -V | tail -1 || true)"
  [[ -n "$TEMPLATE" ]] || die "pveam lists no Debian 12 template. Enable the pve-no-subscription repository (https://pve.proxmox.com/pve-docs/pveadm.1.html) or set fulloch_template=<storage>:vztmpl/<file>."
  info "Downloading template ${TEMPLATE}..."
  pveam download local "$TEMPLATE" >/dev/null || die "pveam download failed for ${TEMPLATE}."
  VOLUME="local:vztmpl/${TEMPLATE}"
fi

# --- Container -------------------------------------------------------------------

info "Creating container ${CTID} (${HOST}: ${CORES} cores, ${MEM} MiB RAM, ${DISK} GiB disk on ${STORAGE})..."
pct create "$CTID" "$VOLUME" \
  --hostname "$HOST" \
  --unprivileged "$UNPRIV" \
  --cores "$CORES" \
  --cpu host \
  --memory "$MEM" \
  --swap 512 \
  --net0 "$NET0" \
  --rootfs "${STORAGE}:${DISK}" \
  --features "nesting=1,keyctl=1" \
  --onboot 1 \
  --tags "fulloch" >/dev/null

info "Starting container..."
pct start "$CTID"

info "Waiting for networking..."
CT_IP=""
for _ in $(seq 1 30); do
  CT_IP="$(pct exec "$CTID" -- hostname -I 2>/dev/null | awk '{print $1}' || true)"
  [[ -n "$CT_IP" ]] && break
  sleep 2
done
[[ -n "$CT_IP" ]] || die "Container ${CTID} has no IP after 60s. Check the bridge (${BRIDGE}) and debug with 'pct enter ${CTID}'."

# --- Docker inside the container ---------------------------------------------------

info "Installing Docker inside the container (a few minutes)..."
pct exec "$CTID" -- /bin/bash -s <<'DOCKER_EOF'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ca-certificates curl gnupg >/dev/null
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian ${VERSION_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update -qq
apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-compose-plugin >/dev/null
systemctl enable --now docker
DOCKER_EOF

# --- Fulloch -----------------------------------------------------------------------

info "Starting Fulloch..."
pct exec "$CTID" -- /bin/bash -s <<EOF
set -euo pipefail
docker volume create fulloch-data >/dev/null
docker rm -f fulloch-ai >/dev/null 2>&1 || true
docker run -d \\
  --name fulloch-ai \\
  --restart unless-stopped \\
  --log-opt max-size=10m --log-opt max-file=5 \\
  --network host \\
  -e DASHBOARD_HOST=0.0.0.0 \\
  -v fulloch-data:/app/data:rw \\
  ${IMAGE}
sleep 5
docker ps --filter name=fulloch-ai --format '{{.Status}}'
EOF

trap - ERR

info "Fulloch is starting. The first boot runs the setup wizard and downloads the selected speech models (several GB) — expect a few minutes before the dashboard answers."

cat <<EOF

  Container : ${CTID} (${HOST})
  Dashboard : https://${CT_IP}:8765
              Self-signed certificate — accept the browser warning, or install
              a trusted local certificate (see TECHNICAL_DETAILS.md).
  Exact URL : pct exec ${CTID} -- docker logs fulloch-ai
  Shell     : pct enter ${CTID}
  Logs      : pct exec ${CTID} -- docker logs -f fulloch-ai
  Uninstall : pct stop ${CTID} && pct destroy ${CTID}

  Settings, models and voice references live in the 'fulloch-data' Docker
  volume inside the container, so vzdump backups of CT ${CTID} cover them.
  To change resources later:  pct set ${CTID} -cores N -memory M
                              pct resize ${CTID} rootfs +NG
EOF