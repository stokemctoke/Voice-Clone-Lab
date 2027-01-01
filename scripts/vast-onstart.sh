#!/bin/bash
# Paste this into a Vast.ai template's on-start script (plain Ubuntu or Vast.ai base image, CUDA 12.8 or higher,
# port 7860 opened with -p 7860:7860). It installs Voice Clone Lab in /workspace/voice-clone-lab and starts it.
# The address, user name and password are in /workspace/logs; or run: /workspace/voice-clone-lab/setup.sh info
set -e
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update && apt-get install -y git curl ca-certificates
fi
mkdir -p /workspace/logs && cd /workspace
[ -d voice-clone-lab ] || git clone https://github.com/stokemctoke/Voice-Clone-Lab voice-clone-lab
cd voice-clone-lab
./setup.sh install
nohup ./setup.sh start > /workspace/logs/voice-clone-lab_onstart.log 2>&1 &
echo "Voice Clone Lab is starting. Follow it with: tail -f /workspace/logs/voice-clone-lab_onstart.log"
