# Running Voice Clone Lab on your own or a rented GPU

The Hugging Face Space doesn't use anything in this folder, or `setup.sh`. Changing them doesn't touch the Space.

**You need:** Linux, one NVIDIA GPU with **32 GB** or more (an RTX 5090, or a 48 GB card like the RTX A6000 or
L40S), a driver for **CUDA 12.8** or newer (version 570+), and about **60 GB** of disk. All five models load at
start (about 21 GB), and generating needs room on top, so 24 GB cards may run out of memory on long jobs.

## Quick start

```
git clone https://github.com/stokemctoke/Voice-Clone-Lab voice-clone-lab
cd voice-clone-lab
./setup.sh
```

`./setup.sh` installs everything the first time, then starts it. After that:

| Command | What it does |
|---|---|
| `./setup.sh` | Install if needed, then start |
| `./setup.sh install` | Install or repair the packages. Safe to run again |
| `./setup.sh start` | Start it. Options are passed on, such as `--port 7861` or `--password secret` |
| `./setup.sh update` | Get the latest code from GitHub and update the packages |
| `./setup.sh info` | Show the address, user name and password again |
| `./setup.sh help` | List the start options |

**Where things go:**

- `venv/`: Python and the packages, inside the install folder.
- Models: `/workspace/models/huggingface` on a rented machine, otherwise `models/` here. It's the standard Hugging
  Face layout, so other tools using the same folder share the downloads. Change it with `--models-dir`.
- `data/`: working files, finished audio, and the Library when there's no Hugging Face token.
- Logs: `/workspace/logs` on a rented machine, otherwise `logs/` here, one file per run.

**Your Library:** put your Hugging Face token in `hf_token.txt` (or set `HF_TOKEN`) and the Library is the same
private dataset the Space uses for you, `<username>/voice-clone-lab-library`, so your saved voices are all there.
Without a token, voices are kept in `data/` on this machine only.

**Password:** on a rented machine (anything with `/workspace`) the page is open to the internet, so it always asks
for one. The user name is `voicelab`. Set `VOICE_LAB_PASSWORD` to choose the password; otherwise one is made up,
kept in `password.txt`, and shown when it starts and by `./setup.sh info`. On your own computer it only listens to
that computer and asks for no password unless you add `--listen` or `--share`.

## Vast.ai

1. Pick a plain Ubuntu 24.04 or Vast.ai base template. Under **Docker options**, add `-p 7860:7860`, plus
   `-e VOICE_LAB_PASSWORD=your-password` and `-e HF_TOKEN=...` if you want them.
2. Paste the contents of [vast-onstart.sh](vast-onstart.sh) into the template's **on-start script**. It installs
   Voice Clone Lab in `/workspace/voice-clone-lab` and starts it in the background.
3. Rent a machine with **32 GB+** of GPU memory, **CUDA 12.8+**, and **60 GB+** of disk.
4. When it's ready, `/workspace/logs/voice-clone-lab_onstart.log` shows the address and login, or run
   `/workspace/voice-clone-lab/setup.sh info`. The first start downloads about 21 GB of models.

Vast.ai gives port 7860 a different number on each machine, so `:7860` won't work in your browser: use the address
it prints, which starts with `http://`, not `https://`. That address isn't encrypted, so use a password you don't use
anywhere else. If no address is printed, click the machine's IP and ports button and use the one to the left of
`-> 7860/tcp`.

**By hand instead** (SSH or Jupyter terminal): run the Quick start commands above from `/workspace`.

## Differences from the Space

No ZeroGPU limits: there's no daily GPU allowance, no token expiry, and Translate takes clips up to 3 hours (30 min
on the Space). There's no Hugging Face sign-in button: the token above decides whose Library it is.
