#!/bin/bash
# Run in Google Cloud Shell (shell.cloud.google.com) after creating a project:
#   bash deploy/gcp_deploy.sh <PROJECT_ID>
# Creates one VM (4 vCPU, 16 GB RAM, 100 GB disk), opens port 80 and starts the web app.
# Prints the public link. About 10 minutes until the app answers (Docker build).
set -e
PROJECT="$1"; ZONE="${ZONE:-us-east1-b}"
[ -n "$PROJECT" ] || { echo "usage: bash deploy/gcp_deploy.sh <PROJECT_ID>"; exit 1; }
gcloud config set project "$PROJECT"
gcloud services enable compute.googleapis.com
gcloud compute firewall-rules describe allow-http-80 >/dev/null 2>&1 || \
  gcloud compute firewall-rules create allow-http-80 --allow tcp:80 --target-tags http-server
gcloud compute instances create hangar-scan --zone "$ZONE" --machine-type e2-standard-4 \
  --boot-disk-size 100GB --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
  --tags http-server --metadata-from-file startup-script="$(dirname "$0")/gcp_startup.sh"
IP=$(gcloud compute instances describe hangar-scan --zone "$ZONE" --format 'get(networkInterfaces[0].accessConfigs[0].natIP)')
echo
echo "Public link (ready in ~10 min, once Docker has built): http://$IP"
echo "Check progress: gcloud compute ssh hangar-scan --zone $ZONE -- sudo journalctl -u google-startup-scripts -f"
