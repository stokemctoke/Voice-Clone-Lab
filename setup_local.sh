#!/usr/bin/env bash
# Set up Voice Clone Lab on a Linux machine with an NVIDIA GPU, your own or a rented one. Safe to run again.
#   bash setup_local.sh
#   .venv/bin/python app.py
set -euo pipefail
cd "$(dirname "$0")"

# The version of audio.cpp that this app was tested with.
AUDIOCPP_COMMIT=8e839587b74224fea958ba3ed2fffcf271d25eff
BACKEND="${VOICE_LAB_DEVICE:-cuda}"  # or cpu, for testing

need=(git cmake ninja g++ ffmpeg sox)
missing=()
for tool in "${need[@]}"; do command -v "$tool" >/dev/null || missing+=("$tool"); done
if ((${#missing[@]})); then
  if [[ $(id -u) == 0 ]] && command -v apt-get >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq git cmake ninja-build g++ ffmpeg sox
  else
    echo "Install these first: ${missing[*]}" >&2
    echo "On Ubuntu: sudo apt install git cmake ninja-build g++ ffmpeg sox" >&2
    exit 1
  fi
fi

if [[ $BACKEND == cuda ]] && ! command -v nvcc >/dev/null; then
  [[ -x /usr/local/cuda/bin/nvcc ]] && export PATH="/usr/local/cuda/bin:$PATH"
  if ! command -v nvcc >/dev/null; then
    echo "The CUDA toolkit (nvcc) is missing, and audio.cpp needs it to be built for your GPU." >&2
    echo "Install it from https://developer.nvidia.com/cuda-downloads, or rent with an image that has it." >&2
    exit 1
  fi
fi

echo "== Python packages"
python="${PYTHON:-python3}"
"$python" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info < (3, 14))' ||
  { echo "Python 3.10 to 3.13 is needed. Set PYTHON to one." >&2; exit 1; }
[[ -x .venv/bin/python ]] || "$python" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements-local.txt

echo "== audio.cpp (the first build takes a while)"
gpu=()
[[ $BACKEND == cuda ]] && gpu=(--cuda-arch native)  # for this machine's GPU only, which is much quicker to build
[[ -d audio.cpp/.git ]] || git init -q audio.cpp
if [[ $(git -C audio.cpp rev-parse -q --verify HEAD || true) != "$AUDIOCPP_COMMIT" ]]; then
  git -C audio.cpp fetch -q --depth 1 https://github.com/0xShug0/audio.cpp "$AUDIOCPP_COMMIT"
  git -C audio.cpp checkout -q --detach FETCH_HEAD
fi
(cd audio.cpp && bash scripts/build_linux.sh --backend "$BACKEND" "${gpu[@]}" --build-type Release --build-dir build/voice-lab \
  --deployment-build --model-set custom --models voxcpm2,ming3_tts,fish_drama3 --target audiocpp_server)

[[ -x audio.cpp/build/voice-lab/bin/audiocpp_server ]] || { echo "The build finished without audiocpp_server." >&2; exit 1; }
echo
echo "Ready. Start it with: .venv/bin/python app.py"
