#!/bin/bash
# Google Compute Engine startup script: installs Docker, builds this repo's image and runs the
# web app on port 80 (restarts on reboot). Used by deploy/gcp_deploy.sh.
set -e
REPO="${REPO:-https://github.com/YogeshGutta01/hangar-scan.git}"
if ! command -v docker >/dev/null; then
  apt-get update && apt-get install -y docker.io git
  systemctl enable --now docker
fi
mkdir -p /data
if [ ! -d /opt/hangar-scan ]; then git clone --depth 1 "$REPO" /opt/hangar-scan; fi
cd /opt/hangar-scan && git pull --ff-only || true
docker build -t hangar-scan .
docker rm -f hangar-scan 2>/dev/null || true
docker run -d --name hangar-scan --restart unless-stopped -p 80:8000 -v /data:/data hangar-scan
