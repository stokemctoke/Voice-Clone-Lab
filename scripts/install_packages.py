"""Install the packages into venv/. Run by setup.sh.

Uses only Python's standard library, because nothing else is installed yet.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DRIVERS = "https://www.nvidia.com/drivers"
MIN_DRIVER = 570  # torch 2.9.1 from PyPI is the CUDA 12.8 build, the same as the Space
SPACE_GB = 45  # packages plus the models (about 21 GB), with room for audio
ALL_MODELS_GB = 31  # every model loaded at once, with room to generate


def find_gpu():
    """The driver's main version and the card's memory in GB, or None without an NVIDIA GPU."""
    if not shutil.which("nvidia-smi"):
        return None
    query = ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader,nounits"]
    result = subprocess.run(query, capture_output=True, text=True)
    first = re.match(r"\s*(\d+)[\d.]*\s*,\s*(\d+)", result.stdout)
    if result.returncode or not first:
        return None
    return int(first[1]), int(first[2]) / 1024


def main():
    done = Path(sys.prefix) / ".installed"  # setup.sh looks for this
    done.unlink(missing_ok=True)
    gpu = find_gpu()
    if not gpu:
        raise SystemExit("Voice Clone Lab needs an NVIDIA graphics card, and none was found.\n"
                         f"If you have one, install its driver from {DRIVERS}, then run ./setup.sh install again.")
    driver, memory = gpu
    print(f"Found an NVIDIA card with {memory:.0f} GB of memory, driver {driver}.", flush=True)
    if driver < MIN_DRIVER:
        raise SystemExit(f"The NVIDIA driver ({driver}) is too old: version {MIN_DRIVER} or newer is needed (CUDA 12.8)."
                         "\nOn Vast.ai, rent a machine listed with CUDA 12.8 or higher.")
    if memory < ALL_MODELS_GB:
        print(f"Warning: all the models together need about {ALL_MODELS_GB} GB. This card may run out of memory, "
              "especially on long Narrate or Translate jobs.")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < SPACE_GB:
        print(f"Warning: only {free:.0f} GB of disk is free here. Voice Clone Lab needs about {SPACE_GB} GB.")
    for tool in ("ffmpeg", "sox"):
        if not shutil.which(tool):
            print(f"Warning: {tool} isn't installed. " + ("MP3 downloads and loudness levelling won't work. "
                  if tool == "ffmpeg" else "") + f"Install it with: apt-get install -y {tool}")

    print("Installing packages. This downloads several GB.", flush=True)
    uv = os.getenv("UV") or shutil.which("uv") or "uv"
    command = [uv, "pip", "install", "--python", sys.executable, "-r", str(ROOT / "scripts" / "requirements-local.txt")]
    if subprocess.run(command, cwd=ROOT).returncode:
        raise SystemExit("The installation didn't finish. Check the internet connection and run ./setup.sh install again.")
    check = "import torch, sys; sys.exit(not torch.cuda.is_available())"
    if subprocess.run([sys.executable, "-c", check]).returncode:
        raise SystemExit(f"Everything is installed, but PyTorch can't use the card. Update its driver: {DRIVERS}")
    done.touch()


if __name__ == "__main__":
    main()
