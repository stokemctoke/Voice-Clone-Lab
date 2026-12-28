---
title: Voice Clone Lab
emoji: 🎙️
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.17.3
python_version: '3.12'
app_file: app.py
short_description: Voice cloning and design with Qwen3-TTS and ZONOS3-Mini
startup_duration_timeout: 1h
pinned: false
hf_oauth: true
models:
- Qwen/Qwen3-TTS-12Hz-1.7B-Base
- Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
- Zyphra/ZONOS3-Mini-hf
- openai/whisper-large-v3-turbo
---

# Voice Clone Lab

Stokes ZeroGPU Space for zero-shot voice cloning from one reference clip, and for designing new voices.

- **Qwen3-TTS 1.7B Base** clones the voice (Apache-2.0).
- **ZONOS3-Mini** also clones the voice: smaller, quicker and 44.1 kHz (Apache-2.0).
- **Qwen3-TTS 1.7B VoiceDesign** invents a voice from a written description (Apache-2.0).
- **Whisper large-v3-turbo** fills in the reference transcript automatically (MIT).

**Voice model:** the drop-down at the top sets the model for the Clone, Mix and Dialogue tabs. Design always uses
Qwen VoiceDesign. Qwen copies the clip itself, using its transcript. ZONOS3-Mini works from a voice fingerprint, so tone
carries over better than accent. It reads dates like 12/03/2024 the American way, so write "12 March 2024".
Library voices work with every model. **Models** lists everything the Space loads, and **Settings** has the temperature.

**Clone tab:** the reference is converted to mono, trimmed of leading and trailing silence, capped at 30 s and
peak-normalised before Whisper transcribes it, so the transcript always matches the audio Qwen gets.

**Design tab:** describe a voice, audition it on a sample line, then "Use this voice in Clone" sends the clip and
its exact transcript to the Clone tab as the reference, so every line keeps that voice.

**Mix tab:** blend two voices (Library or upload) with a slider. The two speaker embeddings are blended evenly
by direction, then scaled to the in-between strength. Pitch and tone carry over well; accent and delivery mostly
don't. Save a take you like and it becomes a normal Library voice, with that take as its reference.

**Dialogue tab:** two to four named speakers, each from an uploaded clip or a Library voice. Write the script with
tags, `[Name]` or `[1]`, plus `[pause 2s]` for a gap. Lines are generated one at a time with their own seed, level
matched and joined; any single line can be redone. Download the full WAV, or a ZIP with the WAV, numbered line
clips and an SRT subtitle file.

**Library tab:** named voices (reference clip + transcript) saved to the dataset
`stokemctoke/voice-clone-lab-library`, using the `HF_TOKEN` secret (needs write access). Save from the Clone,
Design or Mix tab, then load any saved voice into Clone, Mix or a Dialogue speaker. The code lives in `library.py`.
Only the Space owner, signed in with Hugging Face on the Library tab, can use it. Everyone else works with their own
uploads.

## Run it yourself

On a Linux machine with an NVIDIA GPU, your own or a rented one, the same app has three more voice models. They run in
[audio.cpp](https://github.com/0xShug0/audio.cpp), a separate program that the setup script builds.

| Model | Download | GPU memory | Mix | Licence |
|---|---|---|---|---|
| VoxCPM2 | 4.8 GB | about 8 GB | No | Apache-2.0 |
| Ming 3.0 TTS 0.5B | 3.0 GB | not measured, allow 6 GB | Yes | MIT |
| Drama 3, unofficial Q4 | 24.6 GB | about 27 GB, or less with part of it in ordinary memory | No | [Fish Audio Community](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) |

```bash
bash setup_local.sh
.venv/bin/python app.py
```

Then open http://127.0.0.1:7860. The setup needs the CUDA toolkit (`nvcc`), and Python 3.10 to 3.13.

- **On a rented machine**, such as Vast.ai, choose an image that has the CUDA toolkit and connect with
  `ssh -L 7860:127.0.0.1:7860 ...`, so that the page opens on your own computer and nobody else can reach it. The page
  has no password, so don't open the port to the internet.
- **Downloads:** a model is downloaded the first time it is used, with its progress at the top of the page. The Models
  panel can also download or delete one. They go in Hugging Face's cache. Set `HF_HOME` to put that on another disk.
- **GPU memory:** a model is loaded when it is first used. When the next one doesn't fit, the one used longest ago makes
  way. Drama 3 keeps more of itself in ordinary memory on cards under 32 GB, which is slower.
- **Directions:** Drama 3 acts on tags like `[sighs]`, and Ming on `[Laughter]`, `[Sigh]`, `[Breathing]`, `[Cough]` and
  `[Uhm]`. In a dialogue they go after the speaker: `[Tam] [sighs] Fine.`
- **Library:** saved in the `voices` folder, or in the dataset if you set `HF_TOKEN`.
- **Drama 3's licence** allows commercial use while your yearly revenue is under US$500,000. It doesn't allow offering
  it to others as a service, so it is never on the Space, and it needs the consent of anyone you clone.
- **Another copy of audio.cpp:** set `AUDIOCPP_SERVER` to its `audiocpp_server`.

## Notes

Gradio is held at 6.17.3 because newer Gradio needs `huggingface-hub>=1.16`, while
`qwen-tts` pins `transformers==4.57.3`, which needs `huggingface-hub<1.0`.

> **Do not accept Hugging Face's "Update Gradio" prompt on this Space.** It changes `sdk_version`
> above and breaks the app. If it happens again, set `sdk_version` back to `6.17.3`.

**The code:** `app.py` is the page, `engines.py` the voice models, `audiocpp.py` the ones that run in audio.cpp,
`downloads.py` the downloads and `theme.py` the look, which comes from
[Fluxxen](https://huggingface.co/spaces/stokemctoke/fluxxen). To add a voice model, add a class to `engines.py` or
`audiocpp.py`.
ZONOS3-Mini runs Python code from its own repo, so it is pinned to one version there. To work on the page without
models or a GPU, run `VOICE_LAB_DRY_RUN=1 python app.py`.

**Updating:** GitHub is the master copy. Every push to `master` uploads the files to the Space
(`.github/workflows/publish.yml`), so edits made directly on the Space get overwritten. It needs the `HF_TOKEN`
secret (write access to the Space) and the `HF_SPACE` variable (`stokemctoke/Voice-Clone-Lab`) on the GitHub repo.

Only clone voices you own or have permission to use.
