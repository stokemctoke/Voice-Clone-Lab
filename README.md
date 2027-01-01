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
hf_oauth_scopes:
- contribute-repos
hf_oauth_expiration_minutes: 10080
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
- **Qwen3-4B-Instruct-2507** translates text on the Translate tab (Apache-2.0).

**Voice model:** the drop-down at the top sets the model for the Clone, Mix and Dialogue tabs. Design always uses
Qwen VoiceDesign. Qwen copies the clip itself, using its transcript. ZONOS3-Mini works from a voice fingerprint, so tone
carries over better than accent. It reads dates like 12/03/2024 the American way, so write "12 March 2024".
Library voices work with both. **Models** lists everything the Space loads, and **Settings** has the temperature.

**Clone tab:** the reference is converted to mono, trimmed of leading and trailing silence, capped at 30 s and
peak-normalised before Whisper transcribes it, so the transcript always matches the audio Qwen gets.
Whisper detects the clip's language, so a reference in any language it knows gets a transcript in that language.

**Design tab:** describe a voice, audition it on a sample line, then "Use this voice in Clone" sends the clip and
its exact transcript to the Clone tab as the reference, so every line keeps that voice.

**Mix tab:** blend two voices (Library or upload) with a slider. The two speaker embeddings are blended evenly
by direction, then scaled to the in-between strength. Pitch and tone carry over well; accent and delivery mostly
don't. Save a take you like and it becomes a normal Library voice, with that take as its reference.

**Dialogue tab:** two to four named speakers, each from an uploaded clip or a Library voice. Write the script with
tags, `[Name]` or `[1]`, plus `[pause 2s]` for a gap. Lines are generated one at a time with their own seed, level
matched and joined; any single line can be redone. Like Narrate, a long scene is generated one batch per request so it doesn't hit
ZeroGPU's token expiry. Download the full WAV, or a ZIP with the WAV, numbered line
clips and an SRT subtitle file.

**Narrate tab:** one narrator reads a whole chapter. The text is split into sentence-sized chunks (up to 260
characters), every chunk is spoken with the same seed so the voice stays consistent, and the pauses follow the text:
short between sentences, adjustable between paragraphs, longer for `***` scene breaks and after the title. Whisper
listens back to each chunk; one that skips or garbles words is retried once with another seed, then flagged so you
can Redo or Keep it. A pronunciations list (`Corbie Bay = Corby Bay`) changes what is said but not the subtitles.
Downloads: a WAV, an MP3 (both levelled to -16 LUFS) and an SRT built from your own text. Before starting it shows
the estimated audio length and GPU time against the daily ZeroGPU allowance (about 40 min on PRO, 5 min free).
Signed in, you can save a **book** (narrator, seed, model and settings, reused for every chapter; a book's model,
temperature and seed override the Settings panel) and **Save progress**, which stores finished chunks in your
Library dataset as it goes, so a chapter that runs out of GPU time can be **Resumed** another day. **Stop** halts after the current batch. Each batch of chunks runs as its own request, because ZeroGPU checks a
short-lived token from the browser every time it hands out a GPU: one long request kept the token it started with
and failed partway through longer chapters ("Expired ZeroGPU proxy token"). The text
handling lives in `narrate.py`.

**Translate tab:** upload or record speech (one speaker, up to 30 min on the Space, 3 hours elsewhere) and pick
the language to translate into. Whisper transcribes it with timestamps (it spots the language itself, or you set it),
then Qwen3-4B-Instruct translates 25 lines per request, each batch given the 4 lines before it so the wording stays
consistent. Whisper turbo isn't trained to translate, hence the separate model. The lines land in a table you can
edit before anything is spoken. Text downloads: the original subtitles, translated subtitles on the original timing
(for the original audio or video), and a side-by-side transcript. **Speak translation** then reads it with Narrate's
machinery (same seed throughout, Whisper check, Redo/Keep, Stop, one batch per request) in the voice of the person in
the upload, copied from 8 to 20 s of their clearest speech, or in a Library voice. Pauses follow the gaps in the
original. Qwen3-TTS speaks 10 languages (English, Chinese, Japanese, Korean, German, French, Russian, Portuguese,
Spanish, Italian), so those are the targets; ZONOS3-Mini is English only, so Translate always uses Qwen. Translated
speech runs at its own pace, so its SRT follows the new audio, not the original. The logic lives in `translate.py`.

**Library tab:** everyone who signs in with Hugging Face gets their own Library of named voices (reference clip +
transcript), kept in a private dataset in *their* account: `<username>/voice-clone-lab-library`. The Space asks
only for the `contribute-repos` permission, so it can create and use that dataset and nothing else in their account.
Save from the Clone, Design or Mix tab, then load any saved voice into Clone, Mix or a Dialogue speaker. The Space
owner's Library uses the `HF_TOKEN` secret instead, because `contribute-repos` only reaches datasets the Space
created itself. Sign-ins last 7 days. The code lives in `library.py`.

**Voice packs:** no sign-in needed. The Clone tab's Voice pack box downloads the current reference and transcript as
one `.voice.zip` (a `ref.wav` plus `meta.json`) and loads one back. Signed-in users can also download any Library voice
as a pack, or import a pack into their Library.

**Duplicating the Space:** works as is. Your copy's Library is `<your username>/voice-clone-lab-library`, using your
`HF_TOKEN` secret if you add one, or your sign-in otherwise.

Gradio is held at 6.17.3 because newer Gradio needs `huggingface-hub>=1.16`, while
`qwen-tts` pins `transformers==4.57.3`, which needs `huggingface-hub<1.0`.

> **Do not accept Hugging Face's "Update Gradio" prompt on this Space.** It changes `sdk_version`
> above and breaks the app. If it happens again, set `sdk_version` back to `6.17.3`.

**The code:** `app.py` is the page, `engines.py` the voice models and `theme.py` the look, which comes from
[Fluxxen](https://huggingface.co/spaces/stokemctoke/fluxxen). To add a voice model, add a class to `engines.py`.
ZONOS3-Mini runs Python code from its own repo, so it is pinned to one version there. To work on the page without
models or a GPU, run `VOICE_LAB_DRY_RUN=1 python app.py`.

**Updating:** GitHub is the master copy. Every push to `master` uploads the files to the Space
(`.github/workflows/publish.yml`), so edits made directly on the Space get overwritten. It needs the `HF_TOKEN`
secret (write access to the Space) and the `HF_SPACE` variable (`stokemctoke/Voice-Clone-Lab`) on the GitHub repo.

Only clone voices you own or have permission to use.
