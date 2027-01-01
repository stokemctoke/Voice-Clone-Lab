"""Voice Clone Lab: zero-shot voice cloning and voice design on ZeroGPU.

The voice models that clone are in engines.py, and the look of the page is in theme.py. Here,
Whisper large-v3-turbo transcribes the reference and Qwen3-TTS 1.7B VoiceDesign invents new voices.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import spaces  # must be imported before torch

import datetime
import json
from collections import Counter
import random
import re
import shutil
import tempfile
import time
import traceback
import uuid
import zipfile
from pathlib import Path

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch

from engines import (
    DEFAULT_ENGINE, DESIGN_ID, DRY_RUN, ENGINES, SPOKEN_LANGUAGES, TRANSLATOR_ID, WHISPER_ID, get_engine, models_html,
    needs_transcript,
)
from theme import CSS, HEAD, THEME

MAX_CHARS = 1200
MIN_REF_S, MAX_REF_S = 3.0, 30.0
MAX_SAMPLE_CHARS = 400

# --------------------------------------------------------------------------------------
# Models (loaded at module scope; ZeroGPU intercepts the move to CUDA)
# --------------------------------------------------------------------------------------
DESIGN = None
ASR = None
TRANSLATOR = TRANSLATOR_TOK = None
if not DRY_RUN:
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from transformers import pipeline

    for engine in ENGINES.values():
        engine.load()
    DESIGN = Qwen3TTSModel.from_pretrained(
        snapshot_download(DESIGN_ID),
        device_map="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    ASR = pipeline("automatic-speech-recognition", model=WHISPER_ID, torch_dtype=torch.float16, device="cuda")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    TRANSLATOR_TOK = AutoTokenizer.from_pretrained(TRANSLATOR_ID)
    TRANSLATOR = AutoModelForCausalLM.from_pretrained(TRANSLATOR_ID, dtype=torch.bfloat16).eval().to("cuda")


def to_int16(wav) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    return (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Reference handling
# --------------------------------------------------------------------------------------
def prepare_reference(path):
    """Mono, trim silence, cap at 30 s, peak-normalise. Returns (clean path, info markdown)."""
    if not path:
        return None, ""
    wav, sr = librosa.load(path, sr=None, mono=True)
    wav, _ = librosa.effects.trim(wav, top_db=35)
    dur = len(wav) / sr
    if dur < MIN_REF_S:
        raise gr.Error(f"Reference is only {dur:.1f} s of speech. Use at least {MIN_REF_S:.0f} s, ideally 10 to 20 s.")
    note = ""
    if dur > MAX_REF_S:
        wav = wav[: int(MAX_REF_S * sr)]
        note = f" Trimmed to the first {MAX_REF_S:.0f} s."
        dur = MAX_REF_S
    peak = float(np.max(np.abs(wav))) or 1.0
    wav = wav / peak * 0.95
    out = Path(tempfile.gettempdir()) / f"ref-{uuid.uuid4().hex[:10]}.wav"
    sf.write(out, wav, sr, subtype="PCM_16")
    quality = "good length" if 8 <= dur <= 25 else "works, but 10 to 20 s is the sweet spot"
    return str(out), f"Reference ready: **{dur:.1f} s** of speech ({quality}).{note}"


@spaces.GPU(duration=30)
def transcribe(ref_path):
    """Whisper transcript of the cleaned reference. Edit it if anything is misheard."""
    if not ref_path:
        return gr.update()
    if DRY_RUN:
        return "This is a dry-run transcript of the reference clip."
    audio, _ = librosa.load(ref_path, sr=16000, mono=True)
    # No language forced: Whisper detects it, so a French or Japanese clip gets a French or Japanese transcript.
    # "transcribe" stops it translating into English.
    result = ASR({"raw": audio, "sampling_rate": 16000}, generate_kwargs={"task": "transcribe"})
    text = (result.get("text") or "").strip()
    if not text:
        raise gr.Error("Whisper heard no speech. Type the transcript yourself.")
    return text


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def validate(model, text, ref_path, ref_text, xvec_only):
    if not ref_path:
        raise gr.Error("Upload or record a reference clip first.")
    if not (text or "").strip():
        raise gr.Error("Type something for the cloned voice to say.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Script is {len(text)} characters. Keep it under {MAX_CHARS} per run.")
    if needs_transcript(model, xvec_only) and not (ref_text or "").strip():
        raise gr.Error("The reference transcript is empty. Wait for Whisper or type it in.")


def speech_seconds(text):
    audio_s = max(5.0, len((text or "").split()) / 2.5)  # ~150 words per minute
    return int(min(max(20 + 0.8 * audio_s, 30), 180))


def gpu_seconds(model, text, *_):
    return speech_seconds(text)


@spaces.GPU(duration=gpu_seconds)
def synthesise(model, text, ref_path, ref_text, seed, xvec_only, temperature):
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    seed_everything(seed)
    engine = get_engine(model)
    t0 = time.time()
    try:
        if DRY_RUN:
            sr = engine.sample_rate
            wav = 0.2 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr, endpoint=False))
        else:
            prompt = engine.prompt(ref_path, (ref_text or "").strip(), xvec_only)
            wav, sr = engine.speak(text.strip(), prompt, seed, float(temperature))
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Generation failed: {type(exc).__name__}: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    wav = np.asarray(wav).reshape(-1)
    status = f"{engine.name} · seed **{seed}** · {len(wav) / sr:.1f} s of audio in {time.time() - t0:.1f} s"
    return (int(sr), to_int16(wav)), status, seed


def keep_last_seed(last_seed):
    if last_seed is None:
        raise gr.Error("Generate something first, then you can keep its seed.")
    return int(last_seed)


# --------------------------------------------------------------------------------------
# Voice design
# --------------------------------------------------------------------------------------
DESIGN_SAMPLE = (
    "Right then. I've been waiting a long time to say this, so listen carefully, "
    "because I'm only going to say it once, and then we're getting on with it."
)

# (button label, full description). Buttons rather than gr.Examples: examples in a tab that is
# hidden at page load render blank in this Gradio version.
DESIGN_EXAMPLES = [
    ("Gravelly older man", "Gravelly older man in his sixties. Low, slow and warm, with a smoker's rasp and a dry sense of humour."),
    ("Radio DJ", "Bright, fast-talking young woman with radio DJ energy. Clear mid-range, lots of smile in the voice."),
    ("Old storyteller", "Elderly storyteller, soft and unhurried, slightly breathy, like reading aloud by a fire."),
    ("Calm AI assistant", "Calm, precise female AI assistant. Even pitch, crisp consonants, very little emotion."),
    ("Nervous teen", "Nervous teenage boy, tenor range, voice cracks a little when he gets excited."),
    ("Theatrical villain", "Booming theatrical villain with a deep bass voice, relishing every word."),
]


def validate_design(description, sample_text):
    if not (description or "").strip():
        raise gr.Error("Describe the voice you want first.")
    if not (sample_text or "").strip():
        raise gr.Error("Give the voice a sample line to say.")
    if len(sample_text) > MAX_SAMPLE_CHARS:
        raise gr.Error(f"Sample line is {len(sample_text)} characters. Keep it under {MAX_SAMPLE_CHARS}.")


def design_gpu_seconds(description, sample_text, *_):
    return speech_seconds(sample_text)


@spaces.GPU(duration=design_gpu_seconds)
def design_voice(description, sample_text, seed, temperature):
    """Invent a voice from a description and speak the sample line with it."""
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    seed_everything(seed)
    t0 = time.time()
    try:
        if DRY_RUN:
            sr = 24000
            freq = 180 + (seed % 200)
            wav = 0.2 * np.sin(2 * np.pi * freq * np.linspace(0, 6.0, 6 * sr, endpoint=False))
        else:
            wavs, sr = DESIGN.generate_voice_design(
                text=sample_text.strip(),
                instruct=description.strip(),
                language="English",
                temperature=float(temperature),
                max_new_tokens=2048,
            )
            wav = wavs[0]
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Voice design failed: {type(exc).__name__}: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    path = Path(tempfile.gettempdir()) / f"design-{uuid.uuid4().hex[:10]}.wav"
    sf.write(path, wav, int(sr), subtype="PCM_16")
    status = (f"Seed **{seed}** · {len(wav) / sr:.1f} s in {time.time() - t0:.1f} s. "
              "Like it? Send it to the Clone tab. Not quite? Change the seed or the description.")
    return (int(sr), to_int16(wav)), {"path": str(path), "text": sample_text.strip()}, status


def send_design_to_clone(design):
    """Load the designed sample into the Clone tab as its reference, with its exact transcript."""
    if not design:
        raise gr.Error("Design a voice first.")
    clean, info = prepare_reference(design["path"])
    info = f"{info} Generated voice, transcript filled in for you."
    return gr.update(value=design["path"]), clean, info, design["text"], gr.Tabs(selected="clone")


from library import LIBRARY, ON_SPACE, make_pack, read_pack, signed_in, slugify  # noqa: E402


def library_choices(selected=None):
    metas = LIBRARY.list()
    choices = [(f"{m['name']}  ·  {m['source']}", m["slug"]) for m in metas]
    slugs = [c[1] for c in choices]
    value = selected if selected in slugs else (slugs[0] if slugs else None)
    return gr.Dropdown(choices=choices, value=value)


def show_library_controls():
    """Reveal the Library controls to anyone signed in. The real lock is in library.py; this only tidies the page."""
    mine = signed_in()
    sources = gr.Radio(choices=["Upload", "Library"] if mine else ["Upload"])
    return ([gr.update(visible=not mine), gr.update(visible=mine)]
            + [gr.update(visible=mine)] * 2 + [sources] * (MAX_SPEAKERS + 2))


def library_refresh(selected=None):
    if not signed_in():
        return gr.Dropdown(choices=[], value=None), ""
    try:
        return library_choices(selected), LIBRARY.where()
    except gr.Error as e:
        return gr.Dropdown(choices=[], value=None), f"**Library offline.** {e}"
    except Exception as e:
        traceback.print_exc()
        return gr.Dropdown(choices=[], value=None), f"**Library offline.** {type(e).__name__}: {e}"


def library_show(slug):
    if not slug:
        return None, "No voices saved yet. Save one from the Clone or Design tab."
    wav, meta = LIBRARY.get(slug)
    lines = [f"**{meta['name']}** · {meta['source']} · {meta['duration']} s · saved {meta['created']}"]
    if meta.get("description"):
        lines.append(f"*Description:* {meta['description']}")
    lines.append(f"*Transcript:* {meta['transcript']}")
    return wav, "\n\n".join(lines)


def save_from_clone(name, ref_path, ref_text):
    if not ref_path:
        raise gr.Error("Load a reference in the Clone tab first.")
    if not (ref_text or "").strip():
        raise gr.Error("The Clone tab's transcript is empty. Wait for Whisper or type it in first.")
    meta = LIBRARY.save(name, ref_path, ref_text, "clone")
    return library_choices(meta["slug"]), f"Saved **{meta['name']}**. {LIBRARY.where()}", ""


def save_from_design(name, design, description):
    if not design:
        raise gr.Error("Design a voice first.")
    clean, _ = prepare_reference(design["path"])
    meta = LIBRARY.save(name, clean, design["text"], "design", description)
    return library_choices(meta["slug"]), f"Saved **{meta['name']}** to the Library.", ""


def load_into_clone(slug):
    if not slug:
        raise gr.Error("Pick a saved voice first.")
    wav, meta = LIBRARY.get(slug)
    clean, info = prepare_reference(wav)
    info = f"{info} Loaded **{meta['name']}** from the Library."
    return gr.update(value=wav), clean, info, meta["transcript"], gr.Tabs(selected="clone")


def delete_voice(slug, confirmed):
    if not slug:
        raise gr.Error("Pick a saved voice first.")
    if not confirmed:
        raise gr.Error("Tick the box to confirm the delete.")
    LIBRARY.delete(slug)
    return library_choices(), f"Deleted `{slug}`.", False


# Voice packs: one voice as a small .voice.zip (clip + transcript). No sign-in needed.
def pack_from_clone(name, ref_path, ref_text):
    if not ref_path:
        raise gr.Error("Load a reference in the Clone tab first.")
    if not (ref_text or "").strip():
        raise gr.Error("The transcript is empty. Wait for Whisper or type it in first.")
    return gr.update(value=make_pack(ref_path, name, ref_text), visible=True)


def pack_into_clone(file):
    wav, meta = read_pack(file)
    clean, info = prepare_reference(wav)
    info = f"{info} Loaded **{meta['name']}** from a voice pack."
    return gr.update(value=wav), clean, info, meta["transcript"], meta["name"]


def pack_from_library(slug):
    if not slug:
        raise gr.Error("Pick a saved voice first.")
    wav, meta = LIBRARY.get(slug)
    path = make_pack(wav, meta["name"], meta["transcript"], meta.get("source", "clone"), meta.get("description", ""))
    return gr.update(value=path, visible=True)


def pack_into_library(file):
    wav, meta = read_pack(file)
    if not meta["transcript"]:
        raise gr.Error("That voice pack has no transcript, so it can't go in the Library.")
    clean, _ = prepare_reference(wav)
    saved = LIBRARY.save(meta["name"], clean, meta["transcript"], meta["source"], meta["description"])
    return library_choices(saved["slug"]), f"Imported **{saved['name']}**. {LIBRARY.where()}"


# --------------------------------------------------------------------------------------
# Dialogue: several voices, one script with [Name] / [1] tags, per-line redo
# --------------------------------------------------------------------------------------
MAX_SPEAKERS = 4
MAX_DIALOGUE_CHARS = 4000
MAX_DIALOGUE_LINES = 60
TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")
PAUSE_RE = re.compile(r"^pause\s*([0-9]*\.?[0-9]+)\s*s?$", re.IGNORECASE)
FORMAT_WAV = "Full WAV"
FORMAT_ZIP = "ZIP: WAV + line clips + subtitles"


def default_name(i):
    return f"Voice {i + 1}"


def parse_script(script, names):
    """Split a tagged script into line and pause segments. names = active speaker names, in slot order."""
    lowered = [n.strip().lower() for n in names]
    segments, current = [], None

    def resolve(tag):
        if tag.isdigit():
            k = int(tag) - 1
            if 0 <= k < len(names):
                return k
        elif tag.lower() in lowered:
            return lowered.index(tag.lower())
        options = ", ".join(f"[{n}]" for n in names) + f" or [1] to [{len(names)}]"
        raise gr.Error(f"Unknown speaker [{tag}]. Use {options}.")

    for raw in (script or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = TAG_RE.match(line)
        while m:  # one or more leading tags, e.g. "[pause 1s] [Tam] Fine."
            tag, line = m.group(1).strip(), m.group(2).strip()
            pm = PAUSE_RE.match(tag)
            if pm:
                segments.append({"type": "pause", "secs": min(10.0, float(pm.group(1)))})
            else:
                current = resolve(tag)
            m = TAG_RE.match(line)
        if not line:
            continue
        if current is None:
            raise gr.Error("Start the script with a speaker tag, e.g. [Voice 1] or [1].")
        segments.append({"type": "line", "slot": current, "text": line})
    if not any(s["type"] == "line" for s in segments):
        raise gr.Error("The script has no lines to say yet.")
    return segments


def dialogue_seconds(jobs, *_):
    audio_s = sum(max(1.5, len(j["text"].split()) / 2.5) for j in jobs)
    return int(min(max(20 + 0.8 * audio_s + 2 * len(jobs), 30), 180))


def chunk_jobs(jobs, budget=150):
    """Group lines so each GPU call stays inside its time budget."""
    chunks, cur = [], []
    for j in jobs:
        if cur and dialogue_seconds(cur + [j]) > budget:
            chunks.append(cur)
            cur = []
        cur.append(j)
    if cur:
        chunks.append(cur)
    return chunks


@spaces.GPU(duration=dialogue_seconds)
def dialogue_gpu(jobs, model, temperature, xvec_only):
    """Generate each line with its own seed, reusing one prepared prompt per voice."""
    engine = get_engine(model)
    out, prompts = [], {}
    try:
        for j in jobs:
            seed_everything(j["seed"])
            if DRY_RUN:
                sr = engine.sample_rate
                n = int(sr * max(0.8, len(j["text"].split()) / 2.5))
                wav = 0.2 * np.sin(2 * np.pi * (200 + 70 * j["slot"]) * np.arange(n) / sr)
            else:
                key = (j["ref_path"], j["ref_text"], bool(xvec_only))
                if key not in prompts:
                    prompts[key] = engine.prompt(j["ref_path"], j["ref_text"], xvec_only)
                wav, sr = engine.speak(j["text"], prompts[key], j["seed"], float(temperature))
            out.append((np.asarray(wav, dtype=np.float32).reshape(-1), int(sr)))
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Dialogue generation failed: {type(exc).__name__}: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def level(wav, target_rms=0.1):
    """Even out loudness between voices, then keep peaks below clipping."""
    rms = float(np.sqrt(np.mean(wav ** 2))) or 1e-6
    wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav))) or 1.0
    return wav * (0.95 / peak) if peak > 0.95 else wav


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def save_line(scene_dir, seg, wav, sr):
    path = Path(scene_dir) / f"{seg['n']:02d}_{slugify(seg['speaker']) or 'voice'}_{seg['seed']}.wav"
    sf.write(path, level(wav), sr, subtype="PCM_16")
    seg["path"], seg["dur"] = str(path), len(wav) / sr


def build_scene_files(scene, fmt):
    """Join the lines (with gaps and pauses) and write the chosen download."""
    sr, gap = scene["sr"], float(scene["gap"])
    pieces, srt, t = [], [], 0.0
    lines = [s for s in scene["segments"] if s["type"] == "line"]
    for i, seg in enumerate(scene["segments"]):
        if seg["type"] == "pause":
            pieces.append(np.zeros(int(seg["secs"] * sr), dtype=np.float32))
            t += seg["secs"]
            continue
        wav, _ = sf.read(seg["path"], dtype="float32")
        start, t = t, t + len(wav) / sr
        srt.append(f"{len(srt) + 1}\n{srt_time(start)} --> {srt_time(t)}\n{seg['speaker']}: {seg['text']}\n")
        pieces.append(wav)
        if seg is not lines[-1]:
            pieces.append(np.zeros(int(gap * sr), dtype=np.float32))
            t += gap
    full = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
    scene_dir = Path(scene["dir"])
    full_path = scene_dir / f"scene-{uuid.uuid4().hex[:6]}.wav"
    sf.write(full_path, full, sr, subtype="PCM_16")
    if fmt == FORMAT_ZIP:
        zip_path = scene_dir / f"dialogue-{uuid.uuid4().hex[:6]}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(full_path, "scene.wav")
            for seg in lines:
                z.write(seg["path"], f"lines/{seg['n']:02d}_{slugify(seg['speaker']) or 'voice'}.wav")
            z.writestr("subtitles.srt", "\n".join(srt))
        download = str(zip_path)
    else:
        download = str(full_path)
    return str(full_path), download, len(full) / sr


def make_scene(model, script, gap, base_seed, fmt, temperature, xvec_only, tick, n_visible, *slot_values):
    """Check the script and voices and set up the scene; scene_step then generates it batch by batch."""
    n_visible = int(n_visible)
    names = [(v or "").strip() for v in slot_values[0:MAX_SPEAKERS]][:n_visible]
    refs = list(slot_values[MAX_SPEAKERS:2 * MAX_SPEAKERS])[:n_visible]
    texts = [(v or "").strip() for v in slot_values[2 * MAX_SPEAKERS:3 * MAX_SPEAKERS]][:n_visible]
    if any(not n for n in names):
        raise gr.Error("Every speaker needs a name.")
    if len({n.lower() for n in names}) != len(names):
        raise gr.Error("Two speakers share a name. Give each one a different name.")
    if len(script or "") > MAX_DIALOGUE_CHARS:
        raise gr.Error(f"Script is {len(script)} characters. Keep it under {MAX_DIALOGUE_CHARS} per scene.")
    segments = parse_script(script, names)
    lines = [s for s in segments if s["type"] == "line"]
    if len(lines) > MAX_DIALOGUE_LINES:
        raise gr.Error(f"Script has {len(lines)} lines. Keep it to {MAX_DIALOGUE_LINES} per scene.")
    for slot in sorted({s["slot"] for s in lines}):
        if not refs[slot]:
            raise gr.Error(f"{names[slot]} has no voice yet. Upload a clip or pick one from the Library.")
        if needs_transcript(model, xvec_only) and not texts[slot]:
            raise gr.Error(f"{names[slot]}'s transcript is empty. Wait for Whisper or type it in.")

    base = int(base_seed) if base_seed is not None and int(base_seed) >= 0 else None
    jobs = []
    for i, seg in enumerate(lines):
        seg.update(n=i + 1, speaker=names[seg["slot"]], ref_path=refs[seg["slot"]], ref_text=texts[seg["slot"]],
                   seed=(base + i) if base is not None else int(np.random.randint(0, 2**31 - 1)))
        jobs.append({k: seg[k] for k in ("text", "slot", "ref_path", "ref_text", "seed")})

    scene = {"dir": tempfile.mkdtemp(prefix="scene-"), "gap": float(gap), "sr": get_engine(model).sample_rate,
             "model": model, "segments": segments}
    job = {"scene": scene, "jobs": jobs, "done": 0, "temperature": temperature, "xvec_only": xvec_only,
           "started": time.time()}
    return f"Starting: {len(jobs)} lines.", gr.update(value=None), gr.update(value=None), None, job, (tick or 0) + 1


# Like Narrate, a scene is generated one batch per request: each finished batch bumps dlg_tick and the page
# sends the next batch with fresh ZeroGPU headers. One long request re-uses the token it started with, and
# long scenes failed partway with "Expired ZeroGPU proxy token".
def scene_step(job, tick, fmt):
    """Generate the next batch of lines; finish the scene when none are left."""
    if not job:
        return gr.update(), gr.update(), gr.update(), gr.update(), job, gr.update()
    scene, jobs, done = job["scene"], job["jobs"], job["done"]
    lines = [s for s in scene["segments"] if s["type"] == "line"]
    if done < len(jobs):
        chunk = chunk_jobs(jobs[done:])[0]
        yield (f"Generating lines {done + 1} to {done + len(chunk)} of {len(jobs)}...", gr.update(), gr.update(),
               gr.update(), job, gr.update())
        try:
            results = dialogue_gpu(chunk, scene["model"], job["temperature"], job["xvec_only"])
        except gr.Error as exc:
            reason = getattr(exc, "message", None) or str(exc)
            yield (f"**Stopped at line {done + 1} of {len(jobs)}.** {reason} Press Generate scene to try again.",
                   gr.update(), gr.update(), gr.update(), None, gr.update())
            return
        for (wav, sr), seg in zip(results, lines[done:done + len(chunk)]):
            scene["sr"] = sr
            save_line(scene["dir"], seg, wav, sr)
        job["done"] = done = done + len(chunk)
        if done < len(jobs):
            yield (f"Generated {done} of {len(jobs)} lines. Carrying on...", gr.update(), gr.update(), gr.update(),
                   job, (tick or 0) + 1)
            return
    full_path, download, dur = build_scene_files(scene, fmt)
    status = (f"{get_engine(scene['model']).name} · **{len(jobs)} lines**, {len({s['slot'] for s in lines})} voices · "
              f"{dur:.1f} s of audio in {time.time() - job['started']:.0f} s. Not happy with a line? Redo just that one below.")
    yield status, full_path, download, scene, None, gr.update()


def redo_line(scene, n, temperature, xvec_only, fmt):
    """Regenerate one line with a fresh seed and rebuild the scene."""
    if not scene:
        raise gr.Error("Generate a scene first.")
    seg = next(s for s in scene["segments"] if s["type"] == "line" and s["n"] == n)
    seg["seed"] = int(np.random.randint(0, 2**31 - 1))
    job = {k: seg[k] for k in ("text", "slot", "ref_path", "ref_text", "seed")}
    # The scene's own model, even if another is picked by now: the lines have to share a sample rate.
    (wav, sr), = dialogue_gpu([job], scene["model"], temperature, xvec_only)
    save_line(scene["dir"], seg, wav, sr)
    full_path, download, dur = build_scene_files(scene, fmt)
    return scene, full_path, download, f"Redid line **{n}** ({seg['speaker']}) with seed {seg['seed']}."


def rebuild_download(scene, fmt):
    if not scene:
        return gr.update()
    return build_scene_files(scene, fmt)[1]


def slot_from_library(slug, name, i):
    """Load a Library voice into a speaker slot; take the voice's name if the slot still has its default."""
    if not slug:
        return gr.update(), gr.update(), gr.update(), gr.update()
    wav, meta = LIBRARY.get(slug)
    clean, info = prepare_reference(wav)
    new_name = meta["name"] if (name or "").strip() in ("", default_name(i)) else name
    return clean, f"{info} From the Library.", meta["transcript"], new_name


def slot_library_choices():
    try:
        choices = [(m["name"], m["slug"]) for m in LIBRARY.list()]
    except Exception:
        choices = []
    return [gr.Dropdown(choices=choices, value=None, visible=True) for _ in range(MAX_SPEAKERS)]


def library_dropdowns_keep(*current):
    """Fresh Library list for several dropdowns, keeping whatever each one has selected."""
    try:
        choices = [(m["name"], m["slug"]) for m in LIBRARY.list()]
    except Exception:
        choices = []
    slugs = {c[1] for c in choices}
    out = [gr.Dropdown(choices=choices, value=c if c in slugs else None) for c in current]
    return out if len(out) > 1 else out[0]


def set_speaker_count(n):
    n = max(2, min(MAX_SPEAKERS, int(n)))
    return [n] + [gr.update(visible=i < n) for i in range(MAX_SPEAKERS)]


# --------------------------------------------------------------------------------------
# Narrate: one narrator, a chapter at a time, the same seed for every chunk
# --------------------------------------------------------------------------------------
import narrate as N  # noqa: E402

UNSORTED = "_unsorted"  # where progress goes when no book is picked


def whisper_text(wav, sr, language="English"):
    audio = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=16000)
    # Whisper takes 30 s at a time; a longer take (one that ran on, say) needs its timestamped long-form mode.
    long = len(audio) > 30 * 16000
    result = ASR({"raw": audio, "sampling_rate": 16000}, return_timestamps=long or None,
                 generate_kwargs={"language": language.lower(), "task": "transcribe"})
    return (result.get("text") or "").strip()


def narrate_seconds(jobs, model, temperature, xvec_only, ref_path, ref_text, check, language="English"):
    return N.gpu_estimate_seconds(jobs, check)


@spaces.GPU(duration=narrate_seconds)
def narrate_gpu(jobs, model, temperature, xvec_only, ref_path, ref_text, check, language="English"):
    """Speak each chunk with its seed. With the check on, Whisper listens back; a chunk that doesn't match
    gets one retry with another seed, and the better take is kept."""
    engine = get_engine(model)
    out, prompt = [], None
    try:
        for j in jobs:
            best = None
            for seed in ([j["seed"], j["seed"] + 7919] if check else [j["seed"]]):
                seed_everything(seed)
                if DRY_RUN:
                    sr = engine.sample_rate
                    n = int(sr * max(0.8, len(j["say"].split()) / 2.5))
                    wav = 0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / sr)
                    heard = "something else entirely" if "FLAGME" in j["say"] else j["say"]
                else:
                    if prompt is None:
                        prompt = engine.prompt(ref_path, ref_text, xvec_only)
                    wav, sr = engine.speak(j["say"], prompt, seed, float(temperature), language=language,
                                           max_seconds=N.speech_cap(j["say"]))
                    heard = whisper_text(wav, sr, language) if check else ""
                score = N.heard_score(j["say"], heard) if check else None
                take = (np.asarray(wav, dtype=np.float32).reshape(-1), int(sr), seed, score, heard)
                if best is None or (score or 0) > (best[3] or 0):
                    best = take
                if not check or score >= N.CHECK_THRESHOLD:
                    break
            out.append(best)
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"{type(exc).__name__}: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def show_narrate_controls():
    mine = signed_in()
    return (gr.update(visible=mine), gr.update(visible=mine, value=mine), gr.update(visible=mine),
            gr.update(visible=not mine), gr.Radio(choices=["Upload", "Library"] if mine else ["Upload"]))


def narr_books(selected=None):
    try:
        books = N.list_books() if signed_in() else []
    except Exception:
        books = []
    choices = [(b["name"], b["slug"]) for b in books]
    return gr.Dropdown(choices=choices, value=selected if selected in {c[1] for c in choices} else None)


def narr_chapters(book_slug):
    try:
        choices = N.unfinished_chapters(book_slug or UNSORTED) if signed_in() else []
    except Exception:
        choices = []
    return gr.Dropdown(choices=choices, value=choices[0][1] if choices else None)


def narr_from_library(slug):
    if not slug:
        return gr.update(), gr.update(), gr.update()
    wav, meta = LIBRARY.get(slug)
    clean, info = prepare_reference(wav)
    return clean, f"{info} **{meta['name']}** from the Library.", meta["transcript"]


def narr_settings(model, temperature, xvec_only, seed, para_gap, check, pronunciations, ref_text):
    return {"model": model, "temperature": float(temperature), "xvec_only": bool(xvec_only), "seed": int(seed),
            "paragraph_gap": float(para_gap), "check": bool(check), "pronunciations": pronunciations or "",
            "narrator_text": (ref_text or "").strip()}


def save_narr_book(name, ref_path, ref_text, model, temperature, xvec_only, seed, para_gap, check, pronunciations):
    if not ref_path:
        raise gr.Error("Pick or upload the narrator's voice first.")
    if needs_transcript(model, xvec_only) and not (ref_text or "").strip():
        raise gr.Error("The narrator's transcript is empty. Wait for Whisper or type it in.")
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    meta = N.save_book(name, ref_path, narr_settings(model, temperature, xvec_only, seed, para_gap, check,
                                                     pronunciations, ref_text))
    return narr_books(meta["slug"]), seed, f"Saved **{meta['name']}** with seed {seed}. Every chapter of it will use these settings.", ""


def load_narr_book(slug):
    if not slug:
        return [gr.update()] * 7 + ["", narr_chapters(None)]
    meta, wav = N.load_book(slug)
    clean, info = prepare_reference(wav)
    note = (f"**{meta['name']}** uses {get_engine(meta['model']).name}, temperature {meta['temperature']} and seed "
            f"{meta['seed']} for every chapter, whatever the Settings panel says. Save the book again to change them.")
    return (clean, f"{info} Narrator for **{meta['name']}**.", meta.get("narrator_text", ""), meta["seed"],
            meta["paragraph_gap"], meta["check"], meta.get("pronunciations", ""), note, narr_chapters(slug))


def narr_estimate(title, body, check):
    return N.estimate(title, body, check, ON_SPACE)


def narr_load_file(file):
    if not file:
        return gr.update(), gr.update()
    title, body = N.read_text_file(file)
    return (title or gr.update()), body


# A chapter is narrated one batch per request. ZeroGPU checks a short-lived token from the browser each time
# it hands out a GPU, and a single long request keeps re-using the token it started with, so long chapters
# failed halfway with "Expired ZeroGPU proxy token". Instead, each finished batch bumps narr_tick, and the
# page sends the next batch as a new request with fresh headers.
def finish_chapter(run):
    m, d = run["manifest"], Path(run["dir"])
    audio, files, dur = N.build_chapter(m, d / "chunks", d / "out")
    files = files + run.get("extra_files", [])
    flagged = sum(c["flag"] for c in m["chunks"])
    took = (time.time() - run.get("started", time.time())) / 60
    status = (f"**Done.** {dur / 60:.1f} min of audio, {len(m['chunks'])} chunks, seed {m['seed']}, in {took:.1f} min."
              + (f" **{flagged} chunk{'s' if flagged != 1 else ''} flagged** below: have a listen and redo any that are off."
                 if flagged else " Whisper heard every chunk as written." if m["check"] else ""))
    return status, audio, files


def narr_step(run, tick, halt):
    """Narrate the next batch of unfinished chunks, then ask the page for another round (or finish)."""
    if not run:
        return gr.update(), gr.update(), gr.update(), run, gr.update()
    m, d = run["manifest"], Path(run["dir"])
    total = len(m["chunks"])
    pending = [c for c in m["chunks"] if not c["done"]]
    saved = (" Progress is saved: press **Resume** to carry on." if run["save"]
             else " Progress isn't saved, so starting again begins from the top.")
    if halt and pending:
        yield f"**Stopped** with {N.progress_line(m)}.{saved}", gr.update(), gr.update(), run, gr.update()
        return
    if not pending:
        status, audio, files = finish_chapter(run)
        yield status, audio, files, run, gr.update()
        return
    batch = N.batches([{"i": c["i"], "say": c["say"], "seed": m["seed"]} for c in pending], m["check"])[0]
    first = batch[0]["i"]
    yield (f"Narrating chunks {first} to {batch[-1]['i']} of {total}... ({N.progress_line(m)})",
           gr.update(), gr.update(), run, gr.update())
    try:
        results = narrate_gpu(batch, m["model"], m["temperature"], m["xvec_only"], run["ref_path"],
                              m.get("narrator_text", ""), m["check"], m.get("language", "English"))
    except gr.Error as exc:
        reason = getattr(exc, "message", None) or str(exc)
        yield f"**Stopped at chunk {first} of {total}.** {reason}{saved}", gr.update(), gr.update(), run, gr.update()
        return
    new_files = []
    for job, (wav, sr, seed, score, heard) in zip(batch, results):
        c = m["chunks"][job["i"] - 1]
        sf.write(d / "chunks" / c["file"], N.level_chunk(wav), sr, subtype="PCM_16")
        m["sr"] = sr
        c.update(done=True, seed=seed, score=None if score is None else round(score, 3), heard=heard,
                 flag=score is not None and score < N.CHECK_THRESHOLD)
        new_files.append(c["file"])
    if run["save"]:
        try:
            N.save_progress(m, d / "chunks", new_files)
        except Exception as exc:
            traceback.print_exc()
            run["save"] = False
            gr.Warning(f"Couldn't save progress ({type(exc).__name__}), so Resume won't be available for this run.")
    if any(not c["done"] for c in m["chunks"]):
        yield f"Narrated {N.progress_line(m)}. Carrying on...", gr.update(), gr.update(), run, (tick or 0) + 1
        return
    status, audio, files = finish_chapter(run)
    yield status, audio, files, run, gr.update()


def start_chapter(book_slug, title, body, ref_path, ref_text, model, temperature, xvec_only, seed, para_gap,
                  check, pronunciations, save, tick):
    if book_slug:  # a book fixes the voice: model, temperature, speaker-embedding mode and seed
        meta, _ = N.load_book(book_slug)
        model, temperature, xvec_only, seed = meta["model"], meta["temperature"], meta["xvec_only"], meta["seed"]
    if not ref_path:
        raise gr.Error("Pick or upload the narrator's voice first.")
    if needs_transcript(model, xvec_only) and not (ref_text or "").strip():
        raise gr.Error("The narrator's transcript is empty. Wait for Whisper or type it in.")
    if not (body or "").strip():
        raise gr.Error("Paste or upload the chapter text first.")
    if len(body) > N.MAX_CHAPTER_CHARS:
        raise gr.Error(f"That's {len(body):,} characters. Split it into chapters of up to {N.MAX_CHAPTER_CHARS:,}.")
    chunks = N.chapter_chunks(title, body, para_gap, pronunciations)
    if not chunks:
        raise gr.Error("There's nothing to read in that text.")
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    save = bool(save) and signed_in()
    m = N.new_manifest(book_slug or UNSORTED, (title or "").strip(), chunks,
                       narr_settings(model, temperature, xvec_only, seed, para_gap, check, pronunciations, ref_text))
    d = N.work_dir()
    run = {"manifest": m, "dir": str(d), "save": save, "ref_path": ref_path, "started": time.time()}
    if save:
        base = f"{N.book_dir(m['book'])}/chapters/{m['chapter']}"
        LIBRARY.put({f"{base}/manifest.json": json.dumps(m, indent=2).encode(), f"{base}/narrator.wav": ref_path},
                    f"Start narrating: {m['title'] or m['chapter']}")
    return (f"Starting: {len(chunks)} chunks, seed {seed}.", gr.update(value=None), gr.update(value=None), run,
            (tick or 0) + 1, False)


def resume_chapter(book_slug, chapter_slug, tick):
    if not chapter_slug:
        raise gr.Error("Pick a chapter with saved progress first.")
    d = N.work_dir()
    m = N.load_progress(book_slug or UNSORTED, chapter_slug, d / "chunks")
    narrator = LIBRARY.fetch(f"{N.book_dir(m['book'])}/chapters/{m['chapter']}/narrator.wav")
    if not narrator:
        raise gr.Error("This chapter's narrator clip is missing, so it can't be resumed.")
    run = {"manifest": m, "dir": str(d), "save": True, "ref_path": narrator, "started": time.time()}
    return (f"Resuming **{m['title'] or m['chapter']}**: {N.progress_line(m)}.", gr.update(value=None),
            gr.update(value=None), run, (tick or 0) + 1, False)


def flagged_rows(run, run_state, status, out, files):
    """Inside a gr.render: the chunks Whisper flagged, each with a player, Redo and Keep."""
    chunks = ((run or {}).get("manifest") or {}).get("chunks", [])
    flagged = [c for c in chunks if c.get("flag")]
    if not flagged:
        return
    gr.Markdown("Flagged chunks", elem_classes="section-title")
    for c in flagged:
        with gr.Row(equal_height=True, elem_classes="line-row"):
            gr.Markdown(f"**{c['i']:03d}** · Whisper heard {c['score']:.0%} of it  \n{c['text']}  \n"
                        f"*Heard:* {c['heard'] or '(nothing)'}", elem_classes="line-text")
            gr.Audio(str(Path(run["dir"]) / "chunks" / c["file"]), show_label=False, interactive=False,
                     type="filepath", elem_classes="line-audio")
            redo = gr.Button("Redo", size="sm", variant="secondary", elem_classes="line-redo")
            keep = gr.Button("Keep", size="sm", variant="secondary", elem_classes="line-redo")
            redo.click(lambda r, i=c["i"]: redo_chunk(r, i), run_state, [status, out, files, run_state])
            keep.click(lambda r, i=c["i"]: keep_chunk(r, i), run_state, [status, run_state])


def redo_chunk(run, i):
    """A fresh take of one chunk with a new seed, then rebuild the chapter."""
    if not run:
        raise gr.Error("Narrate a chapter first.")
    m, d = run["manifest"], Path(run["dir"])
    c = m["chunks"][i - 1]
    seed = int(np.random.randint(0, 2**31 - 1))
    (wav, sr, seed, score, heard), = narrate_gpu([{"i": i, "say": c["say"], "seed": seed}], m["model"],
                                                 m["temperature"], m["xvec_only"], run["ref_path"],
                                                 m.get("narrator_text", ""), m["check"], m.get("language", "English"))
    sf.write(d / "chunks" / c["file"], N.level_chunk(wav), sr, subtype="PCM_16")
    c.update(done=True, seed=seed, score=None if score is None else round(score, 3), heard=heard,
             flag=score is not None and score < N.CHECK_THRESHOLD)
    if run["save"]:
        N.save_progress(m, d / "chunks", [c["file"]])
    audio, files, dur = N.build_chapter(m, d / "chunks", d / "out")
    files = files + run.get("extra_files", [])
    verdict = "now passes Whisper's check" if not c["flag"] else "still doesn't match; try again or keep it"
    return f"Chunk {i} redone with seed {seed}: {verdict}.", audio, files, run


def keep_chunk(run, i):
    if not run:
        raise gr.Error("Narrate a chapter first.")
    run["manifest"]["chunks"][i - 1]["flag"] = False
    if run["save"]:
        N.save_progress(run["manifest"], Path(run["dir"]) / "chunks", [])
    return f"Chunk {i} kept as it is.", run



# --------------------------------------------------------------------------------------
# Translate: speech in one language becomes subtitles and speech in another, in the same voice
# --------------------------------------------------------------------------------------
import translate as T  # noqa: E402


def listen_seconds(path, language):
    try:
        dur = sf.info(path).duration
    except Exception:
        dur = 60
    return int(min(max(20 + 0.05 * dur, 30), 170))


def spoken_language(audio, sr=16000):
    """Whisper's own language detection on up to three 30 s windows spread through the clip, majority vote.
    Chunked transcription doesn't report the language in this transformers version, so this asks directly."""
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
    win = 30 * sr
    starts = sorted({int(f * max(0, len(audio) - win)) for f in (0.0, 0.5, 1.0)})
    windows = [audio[a:a + win] for a in starts]
    loud = [w for w in windows if len(w) and float(np.sqrt(np.mean(w ** 2))) > 0.005] or windows[:1]
    feats = ASR.feature_extractor(loud, sampling_rate=sr, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = ASR.model.detect_language(feats.to("cuda", ASR.model.dtype))
    codes = [t.strip("<|>") for t in ASR.tokenizer.convert_ids_to_tokens(ids.view(-1).tolist())]
    names = [LANGUAGES[c] for c in codes if c in LANGUAGES]
    return Counter(names).most_common(1)[0][0].title() if names else None


@spaces.GPU(duration=listen_seconds)
def tr_listen_gpu(path, language):
    """Whisper's timestamped transcript of the whole upload, and the language it's in."""
    if DRY_RUN:
        dur = sf.info(path).duration
        return [{"timestamp": (i * 4.0, min(dur, (i + 1) * 4.0)), "text": f"This is line {i + 1} of the dry-run clip."}
                for i in range(max(1, int(dur // 4)))], (language if language != T.AUTO else "English")
    audio, _ = librosa.load(path, sr=16000, mono=True)
    try:
        if not language or language == T.AUTO:
            language = spoken_language(audio)
            if not language:
                raise gr.Error("Whisper couldn't tell which language this is. Set it under Spoken in.")
        # Transcribe with the language fixed, so it can't drift into English partway through a long clip.
        out = ASR({"raw": audio, "sampling_rate": 16000}, chunk_length_s=30, batch_size=8, return_timestamps=True,
                  generate_kwargs={"task": "transcribe", "language": language.lower()})
    except gr.Error:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"{type(exc).__name__}: {exc}")
    return out.get("chunks") or [], language


def translate_seconds(lines, source, target, context):
    return int(min(max(15 + sum(len(l) for l in lines) / 10, 30), 170))


@spaces.GPU(duration=translate_seconds)
def tr_translate_gpu(lines, source, target, context):
    """Translate a batch of lines with the ones before as context. Lines the reply misses get a second go alone."""
    if DRY_RUN:
        return [f"[{target}] {line}" for line in lines]
    if source.lower() == target.lower():
        return list(lines)

    def run(batch):
        ids = TRANSLATOR_TOK.apply_chat_template(T.translation_messages(batch, source, target, context),
                                                 add_generation_prompt=True, return_tensors="pt").to("cuda")
        budget = min(4096, 64 + 3 * len(TRANSLATOR_TOK(" ".join(batch))["input_ids"]))
        with torch.inference_mode():
            out = TRANSLATOR.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                                      do_sample=False, repetition_penalty=1.05)
        return T.parse_numbered(TRANSLATOR_TOK.decode(out[0][ids.shape[1]:], skip_special_tokens=True), len(batch))

    try:
        result = run(lines)
        for i, r in enumerate(result):
            if r is None:
                result[i] = run([lines[i]])[0] or lines[i]
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"{type(exc).__name__}: {exc}")
    return result


def show_translate_controls():
    return gr.Radio(choices=["Speaker in the upload", "Library"] if signed_in() else ["Speaker in the upload"])


def tr_start(path, source, target, tick):
    if not path:
        raise gr.Error("Upload or record the audio to translate first.")
    wav, sr = librosa.load(path, sr=None, mono=True)
    dur = len(wav) / sr
    limit = T.MAX_SOURCE_MIN[ON_SPACE]
    if dur > limit * 60:
        raise gr.Error(f"That's {dur / 60:.0f} min. Keep it under {limit} min per run"
                       f"{' on the Space' if ON_SPACE else ''}, or split it.")
    if dur < 1:
        raise gr.Error("That clip is too short to translate.")
    d = N.work_dir()
    src = d / "source.wav"
    sf.write(src, wav, sr, subtype="PCM_16")
    job = {"dir": str(d), "source_path": str(src), "duration": dur, "source": source, "target": target,
           "segments": None, "translations": [], "detected": None}
    return f"Listening to {dur / 60:.1f} min of audio...", [], gr.update(value=None), job, (tick or 0) + 1


def tr_step(job, tick):
    """One request at a time: first Whisper's transcript, then a batch of translated lines per request."""
    if not job:
        return gr.update(), gr.update(), gr.update(), job, gr.update()
    if job["segments"] is None:
        yield "Transcribing...", gr.update(), gr.update(), job, gr.update()
        try:
            chunks, heard_language = tr_listen_gpu(job["source_path"], job["source"])
        except gr.Error as exc:
            yield f"**Stopped.** {getattr(exc, 'message', None) or exc}", gr.update(), gr.update(), job, gr.update()
            return
        segs = T.segments_from_whisper(chunks, job["duration"])
        if not segs:
            yield "Whisper heard no speech in that audio.", gr.update(), gr.update(), job, gr.update()
            return
        job["segments"] = segs
        job["detected"] = heard_language
        same = heard_language.lower() == job["target"].lower()
        if same:
            job["translations"] = [s["text"] for s in segs]
            files = T.text_files(segs, job["translations"], heard_language, job["target"], Path(job["dir"]) / "text")
            how = "Whisper heard" if job["source"] == T.AUTO else "You set"
            yield (f"{how} **{heard_language}**, the same as the target, so nothing was translated. If that's wrong, "
                   f"set **Spoken in** and run it again; otherwise pick another **Translate into**.",
                   T.table_rows(segs, job["translations"]), files, job, gr.update())
            return
        how = "detected" if job["source"] == T.AUTO else "set"
        yield (f"Heard **{len(segs)} lines** of {heard_language} ({how}). Translating into {job['target']}...",
               T.table_rows(segs, []), gr.update(), job, (tick or 0) + 1)
        return
    segs, done = job["segments"], len(job["translations"])
    batch = [s["text"] for s in segs[done:done + T.LINES_PER_BATCH]]
    context = [s["text"] for s in segs[max(0, done - T.CONTEXT_LINES):done]]
    yield f"Translating lines {done + 1} to {done + len(batch)} of {len(segs)}...", gr.update(), gr.update(), job, gr.update()
    try:
        job["translations"] += tr_translate_gpu(batch, job["detected"], job["target"], context)
    except gr.Error as exc:
        yield (f"**Stopped at line {done + 1}.** {getattr(exc, 'message', None) or exc} Press Transcribe and "
               f"translate to start again.", gr.update(), gr.update(), job, gr.update())
        return
    rows = T.table_rows(segs, job["translations"])
    if len(job["translations"]) < len(segs):
        yield f"Translated {len(job['translations'])} of {len(segs)} lines...", rows, gr.update(), job, (tick or 0) + 1
        return
    files = T.text_files(segs, job["translations"], job["detected"], job["target"], Path(job["dir"]) / "text")
    yield (f"**Translated {len(segs)} lines** from {job['detected']} into {job['target']}. Check the Translation "
           f"column and edit anything that's off, then press **Speak translation**. "
           f"{T.estimate(job['duration'], ON_SPACE)}", rows, files, job, gr.update())


def tr_speak_start(job, rows, voice, lib_slug, temperature, seed, check, tick):
    if not job or not job.get("segments") or len(job["translations"]) < len(job["segments"]):
        raise gr.Error("Transcribe and translate something first.")
    segs = job["segments"]
    translations = T.translations_from_table(rows, len(segs))
    if not any(translations):
        raise gr.Error("The Translation column is empty.")
    d = Path(job["dir"])
    if voice == "Library":
        if not lib_slug:
            raise gr.Error("Pick a voice from your Library.")
        wav, meta = LIBRARY.get(lib_slug)
        ref_path, _ = prepare_reference(wav)
        ref_text, note = meta["transcript"], f"Voice: **{meta['name']}** from your Library."
    else:
        ref = T.pick_reference(segs)
        if ref is None:
            raise gr.Error("There's no speech in the upload to copy the voice from.")
        start, end, ref_text = ref
        raw = T.cut(job["source_path"], start, end, d / f"ref-{uuid.uuid4().hex[:6]}.wav")
        ref_path, _ = prepare_reference(raw)  # refuses under 3 s of speech
        note = f"Voice copied from {T.clock(start)} to {T.clock(end)} of the upload."
    chunks = T.speech_chunks(segs, translations)
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    m = N.new_manifest("_translate", f"{job['target']} translation", chunks, {
        "model": "qwen", "temperature": float(temperature), "xvec_only": False, "seed": seed, "paragraph_gap": 0.0,
        "check": bool(check), "pronunciations": "", "narrator_text": ref_text})
    m["language"] = job["target"]
    extra = T.text_files(segs, translations, job["detected"], job["target"], d / "text")  # includes any edits
    run = {"manifest": m, "dir": str(N.work_dir()), "save": False, "ref_path": ref_path, "started": time.time(),
           "extra_files": extra}
    return (f"{note} Speaking {len(chunks)} chunks in {job['target']}, seed {seed}.", gr.update(value=None),
            gr.update(value=None), run, (tick or 0) + 1, False)


# --------------------------------------------------------------------------------------
# Mix: blend two speakers' voice fingerprints (speaker embeddings) into a new voice
# --------------------------------------------------------------------------------------
def mix_side_upload(path, side):
    if not path:
        return None, ""
    clean, info = prepare_reference(path)
    return {"path": clean, "name": f"upload {side}"}, info


def mix_side_library(slug):
    if not slug:
        return gr.update(), gr.update()
    wav, meta = LIBRARY.get(slug)
    clean, info = prepare_reference(wav)
    return {"path": clean, "name": meta["name"]}, f"{info} **{meta['name']}** from the Library."


def validate_mix(a, b, sample_text):
    if not a or not b:
        raise gr.Error("Load both Voice A and Voice B first.")
    if not (sample_text or "").strip():
        raise gr.Error("Give the mixed voice a sample line to say.")
    if len(sample_text) > MAX_SAMPLE_CHARS:
        raise gr.Error(f"Sample line is {len(sample_text)} characters. Keep it under {MAX_SAMPLE_CHARS}.")


def mix_gpu_seconds(model, a, b, blend, sample_text, *_):
    return min(speech_seconds(sample_text) + 10, 180)


@spaces.GPU(duration=mix_gpu_seconds)
def mix_voice(model, a, b, blend, sample_text, seed, temperature):
    """Speak the sample line with a blend of Voice A and Voice B."""
    w = float(blend) / 100.0
    engine = get_engine(model)
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    seed_everything(seed)
    t0 = time.time()
    try:
        if DRY_RUN:
            sr = engine.sample_rate
            freq = 180 * (1 - w) + 300 * w
            wav = 0.2 * np.sin(2 * np.pi * freq * np.linspace(0, 5.0, 5 * sr, endpoint=False))
        else:
            prompt = engine.mix_prompt(a["path"], b["path"], w)
            wav, sr = engine.speak(sample_text.strip(), prompt, seed, float(temperature))
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Mix failed: {type(exc).__name__}: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    path = Path(tempfile.gettempdir()) / f"mix-{uuid.uuid4().hex[:10]}.wav"
    sf.write(path, wav, int(sr), subtype="PCM_16")
    recipe = f"{100 - int(blend)}% {a['name']} + {int(blend)}% {b['name']}"
    status = (f"{engine.name} · {recipe} · seed **{seed}** · {len(wav) / sr:.1f} s in {time.time() - t0:.1f} s. "
              "Like it? Save it, so this take becomes the voice's reference.")
    return (int(sr), to_int16(wav)), {"path": str(path), "text": sample_text.strip(), "recipe": recipe}, status


def save_from_mix(name, mix):
    if not mix:
        raise gr.Error("Mix a voice first.")
    clean, _ = prepare_reference(mix["path"])
    meta = LIBRARY.save(name, clean, mix["text"], "mix", f"Mix: {mix['recipe']}")
    return library_choices(meta["slug"]), f"Saved **{meta['name']}** to the Library.", ""


def example_script(*names):
    a, b = (names[0] or default_name(0)), (names[1] or default_name(1))
    return (f"[{a}] Right then. Are we doing this or not?\n"
            f"[{b}] Aye, but quietly. The neighbours are in.\n"
            "[pause 1s]\n"
            f"[{a}] Quietly. Got it.\n"
            "[2] I mean it this time.")


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
def pick_model(model):
    """What changes on the page with the model: its description, usual temperature, and Qwen's own setting."""
    engine = get_engine(model)
    return engine.summary, engine.temperature, gr.update(visible=engine.uses_transcript)


EXAMPLES = [
    "Right, here's the thing. I never meant to start a band, but the amp was free and the neighbours were out.",
    "Welcome back to the workshop. Today we're building a tiny box that does one very specific, slightly naughty job.",
    "The fog rolled in off the firth just after midnight, and by one o'clock nobody in Corbie Bay was sleeping.",
    "Ladies and gentlemen, please remain seated. The captain has asked me to tell you that everything is absolutely fine.",
]

with gr.Blocks(title="Voice Clone Lab") as demo:
    ref_state = gr.State(None)
    design_state = gr.State(None)
    last_seed = gr.State(None)

    with gr.Row(elem_id="top"):
        gr.Markdown("# Voice Clone Lab", elem_id="title")
        with gr.Row(elem_id="openers"):
            openers = {name: gr.Button(label, size="sm", min_width=0, elem_id=f"open-{name}")
                       for name, label in (("models", "Models"), ("settings", "Settings"))}
    with gr.Row(elem_id="page"):
        with gr.Column(scale=1, min_width=0, elem_id="main"):
            with gr.Row(elem_id="model-bar"):
                model = gr.Dropdown([(e.name, key) for key, e in ENGINES.items()], value=DEFAULT_ENGINE,
                                    label="Voice model", info="For Clone, Mix and Dialogue", scale=2, elem_id="model")
                model_note = gr.Markdown(get_engine(DEFAULT_ENGINE).summary, elem_id="model-note")
            with gr.Tabs(elem_id="tabs") as tabs:
                # ---------------- Clone ----------------
                with gr.Tab("Clone", id="clone"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1):
                            gr.Markdown("Reference voice", elem_classes="section-title")
                            ref_audio = gr.Audio(
                                label="Upload or record 10 to 20 s of clean speech",
                                sources=["upload", "microphone"], type="filepath",
                            )
                            ref_info = gr.Markdown(elem_classes="hint")
                            ref_text = gr.Textbox(
                                label="Exact transcript of the reference", lines=3,
                                placeholder="Filled in by Whisper after upload. Fix any misheard words: accuracy matters.",
                            )
                            retranscribe = gr.Button("Re-run Whisper", size="sm", variant="secondary")
                            with gr.Accordion("Voice pack", open=False, elem_id="pack-box"):
                                gr.Markdown(
                                    "Keep a voice without signing in: download the reference and its transcript as "
                                    "one small file, and load it back any time.",
                                    elem_classes="hint",
                                )
                                pack_name = gr.Textbox(label="Pack name", placeholder="e.g. Narrator", max_lines=1)
                                with gr.Row(equal_height=True):
                                    pack_load = gr.UploadButton("Load voice pack", file_types=[".zip"],
                                                                size="sm", variant="secondary")
                                    pack_save = gr.Button("Download voice pack", size="sm", variant="secondary")
                                pack_file = gr.File(label="Your voice pack", interactive=False, visible=False)
                        with gr.Column(scale=1):
                            gr.Markdown("Script", elem_classes="section-title")
                            text = gr.Textbox(label="What the cloned voice should say", lines=7, max_length=MAX_CHARS,
                                              placeholder="Type or paste up to 1,200 characters.")
                            gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[text], label="Try a line")
                            with gr.Row(equal_height=True):
                                seed = gr.Number(value=-1, precision=0, label="Seed", scale=3, elem_id="seed-box",
                                                 info="-1 = random")
                                keep_seed = gr.Button("Keep last seed", size="sm", variant="secondary", scale=1)
                            generate = gr.Button("Generate", variant="primary", elem_id="generate", elem_classes="go")

                    status = gr.Markdown(elem_id="status", elem_classes="status")
                    output = gr.Audio(label="Cloned voice", type="numpy", format="wav", interactive=False)

                # ---------------- Design ----------------
                with gr.Tab("Design", id="design"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1):
                            gr.Markdown("Describe the voice", elem_classes="section-title")
                            description = gr.Textbox(
                                label="Voice description", lines=4,
                                placeholder="Age, gender, pitch, pace, texture and mood. e.g. 'Gravelly older man, slow and warm, dry humour.'",
                            )
                            gr.Markdown("Try a voice", elem_classes="hint")
                            with gr.Row(elem_classes="chips"):
                                chips = [(gr.Button(label, size="sm", variant="secondary", elem_classes="chip"), desc)
                                         for label, desc in DESIGN_EXAMPLES]
                            gr.Markdown(
                                "Always uses Qwen3-TTS VoiceDesign, whichever voice model is picked above. Describe how the voice *sounds* (age, pitch, pace, texture, mood). "
                                "Accents are hit and miss.",
                                elem_classes="hint",
                            )
                        with gr.Column(scale=1):
                            gr.Markdown("Audition it", elem_classes="section-title")
                            sample_text = gr.Textbox(
                                label="Sample line", lines=4, value=DESIGN_SAMPLE, max_length=MAX_SAMPLE_CHARS,
                                info="About 10 to 15 s of speech. This clip becomes the clone reference.",
                            )
                            design_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)",
                                                    info="Random gives a new take each time; note the seed of one you like.")
                            design_btn = gr.Button("Design voice", variant="primary", elem_id="design-btn", elem_classes="go")

                    design_status = gr.Markdown(elem_id="design-status", elem_classes="status")
                    design_output = gr.Audio(label="Designed voice", type="numpy", format="wav", interactive=False)
                    to_clone = gr.Button("Use this voice in Clone", variant="secondary")
                    gr.Markdown(
                        "Sends this clip and its exact transcript to the Clone tab as the reference, "
                        "so every line you generate there keeps this voice.",
                        elem_classes="hint",
                    )
                    with gr.Row(equal_height=True, visible=False) as design_save_row:
                        design_name = gr.Textbox(show_label=False, placeholder="Name this voice, e.g. Old Tam",
                                                 scale=3, container=False)
                        save_design_btn = gr.Button("Save to Library", variant="secondary", scale=1)
                    design_save_status = gr.Markdown(elem_classes="hint")

                # ---------------- Mix ----------------
                with gr.Tab("Mix", id="mix") as mix_tab:
                    mix_sides = []  # (source radio, audio, library dropdown, info, state)
                    with gr.Row(equal_height=False):
                        for side in ("A", "B"):
                            with gr.Column(scale=1, elem_classes="speaker-slot"):
                                gr.Markdown(f"Voice {side}", elem_classes="section-title")
                                m_source = gr.Radio(["Upload"], value="Upload", show_label=False,
                                                    container=False)
                                m_audio = gr.Audio(label="10 to 20 s of clean speech", sources=["upload", "microphone"],
                                                   type="filepath")
                                m_lib = gr.Dropdown(choices=[], label="Voice from your Library", visible=False)
                                m_info = gr.Markdown(elem_classes="hint")
                                mix_sides.append((m_source, m_audio, m_lib, m_info, gr.State(None)))
                    mix_blend = gr.Slider(0, 100, value=50, step=5, label="Blend",
                                          info="0 = all Voice A, 100 = all Voice B. Similar voices blend most convincingly.")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=2):
                            mix_text = gr.Textbox(label="Sample line", lines=3, value=DESIGN_SAMPLE,
                                                  max_length=MAX_SAMPLE_CHARS,
                                                  info="About 10 to 15 s of speech. A take you save becomes the voice's reference.")
                        with gr.Column(scale=1):
                            mix_seed = gr.Number(value=-1, precision=0, label="Seed", info="-1 = random")
                            mix_btn = gr.Button("Mix voices", variant="primary", elem_id="mix-btn", elem_classes="go")
                    gr.Markdown(
                        "Mixing blends the two voices' fingerprints, so pitch and tone carry over well, "
                        "but accent and delivery mostly don't.",
                        elem_classes="hint",
                    )
                    mix_status = gr.Markdown(elem_id="mix-status", elem_classes="status")
                    mix_output = gr.Audio(label="Mixed voice", type="numpy", format="wav", interactive=False)
                    mix_state = gr.State(None)
                    mix_to_clone = gr.Button("Use in Clone", variant="secondary")
                    with gr.Row(equal_height=True, visible=False) as mix_save_row:
                        mix_name = gr.Textbox(show_label=False, placeholder="Name this voice, e.g. Tam and Effie's kid",
                                              scale=3, container=False)
                        save_mix_btn = gr.Button("Save to Library", variant="secondary", scale=1)
                    mix_save_status = gr.Markdown(elem_classes="hint")

                # ---------------- Dialogue ----------------
                with gr.Tab("Dialogue", id="dialogue") as dialogue_tab:
                    n_speakers = gr.State(2)
                    slot_boxes, slot_names, slot_sources, slot_audios, slot_libs = [], [], [], [], []
                    slot_infos, slot_texts, slot_states = [], [], []
                    gr.Markdown("Speakers", elem_classes="section-title")
                    for row in range(MAX_SPEAKERS // 2):
                        with gr.Row(equal_height=False):
                            for i in (2 * row, 2 * row + 1):
                                with gr.Column(visible=i < 2, elem_classes="speaker-slot") as box:
                                    name = gr.Textbox(value=default_name(i), label="Name (use it in the script)",
                                                      max_lines=1)
                                    source = gr.Radio(["Upload"], value="Upload", show_label=False,
                                                      container=False)
                                    audio = gr.Audio(label="10 to 20 s of clean speech", sources=["upload", "microphone"],
                                                     type="filepath")
                                    lib = gr.Dropdown(choices=[], label="Voice from your Library", visible=False)
                                    info = gr.Markdown(elem_classes="hint")
                                    transcript = gr.Textbox(label="Exact transcript", lines=2,
                                                            placeholder="Filled in automatically. Fix any misheard words.")
                                slot_boxes.append(box); slot_names.append(name); slot_sources.append(source)
                                slot_audios.append(audio); slot_libs.append(lib); slot_infos.append(info)
                                slot_texts.append(transcript); slot_states.append(gr.State(None))
                    with gr.Row():
                        add_speaker = gr.Button("+ Add speaker", size="sm", variant="secondary")
                        remove_speaker = gr.Button("- Remove speaker", size="sm", variant="secondary")

                    gr.Markdown("Script", elem_classes="section-title")
                    dlg_script = gr.Textbox(
                        label="Dialogue script", lines=10, max_length=MAX_DIALOGUE_CHARS,
                        placeholder="[Voice 1] Right then. Are we doing this or not?\n[Voice 2] Aye, but quietly.\n[pause 1s]\n[1] Quietly. Got it.",
                    )
                    gr.Markdown(
                        "Start each line with a speaker tag: their name, like `[Voice 1]`, or their number, like `[1]`. "
                        "A line with no tag carries on with the last speaker. `[pause 2s]` adds a gap.",
                        elem_classes="hint",
                    )
                    dlg_example = gr.Button("Insert an example script", size="sm", variant="secondary")
                    with gr.Row(equal_height=True):
                        dlg_gap = gr.Slider(0.0, 2.0, value=0.4, step=0.05, label="Gap between lines (s)")
                        dlg_seed = gr.Number(value=-1, precision=0, label="Seed", info="-1 = random")
                        dlg_format = gr.Radio([FORMAT_WAV, FORMAT_ZIP], value=FORMAT_WAV, label="Download as")
                    dlg_generate = gr.Button("Generate scene", variant="primary", elem_id="dlg-generate", elem_classes="go")
                    dlg_status = gr.Markdown(elem_id="dlg-status", elem_classes="status")
                    dlg_audio = gr.Audio(label="Scene", type="filepath", interactive=False)
                    dlg_file = gr.File(label="Download", interactive=False)
                    scene_state = gr.State(None)
                    dlg_job = gr.State(None)   # the scene being generated, until it is finished
                    dlg_tick = gr.State(0)     # bumped after each batch so the page sends the next one

                    gr.Markdown("Lines", elem_classes="section-title")

                    @gr.render(inputs=scene_state)
                    def render_lines(scene):
                        if not scene:
                            gr.Markdown("Each line appears here after you generate, with its own Redo button.",
                                        elem_classes="hint")
                            return
                        for seg in scene["segments"]:
                            if seg["type"] != "line":
                                continue
                            with gr.Row(equal_height=True, elem_classes="line-row"):
                                gr.Markdown(f"**{seg['n']:02d} · {seg['speaker']}**  \n{seg['text']}", elem_classes="line-text")
                                gr.Audio(seg["path"], show_label=False, interactive=False, type="filepath",
                                         elem_classes="line-audio")
                                redo = gr.Button("Redo", size="sm", variant="secondary", elem_classes="line-redo")
                                redo.click(
                                    lambda sc, t, x, f, n=seg["n"]: redo_line(sc, n, t, x, f),
                                    [scene_state, temperature, xvec_only, dlg_format],
                                    [scene_state, dlg_audio, dlg_file, dlg_status],
                                )

                # ---------------- Narrate ----------------
                with gr.Tab("Narrate", id="narrate") as narrate_tab:
                    narr_state = gr.State(None)  # the narrator's cleaned reference clip
                    narr_run = gr.State(None)    # the chapter being made: manifest, folder, save flag
                    narr_tick = gr.State(0)      # bumped after each batch so the page sends the next one
                    narr_halt = gr.State(False)  # set by Stop, checked before each batch
                    narr_signed_out = gr.Markdown(
                        "Narrating works without signing in. **Sign in on the Library tab** to save books (narrator, "
                        "seed and settings, reused for every chapter) and to **Resume** a chapter that runs out of GPU time.",
                        elem_classes="hint", visible=False,
                    )
                    with gr.Row(equal_height=True, visible=False) as narr_book_row:
                        narr_book = gr.Dropdown(choices=[], label="Book", scale=3,
                                                info="Loads its narrator, seed and settings")
                        narr_book_name = gr.Textbox(label="Save these settings as a book", scale=3,
                                                    placeholder="e.g. The Dead Set")
                        narr_book_save = gr.Button("Save book", size="sm", variant="secondary", scale=1)
                    narr_book_status = gr.Markdown(elem_classes="hint")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1, elem_classes="speaker-slot"):
                            gr.Markdown("Narrator", elem_classes="section-title")
                            narr_source = gr.Radio(["Upload"], value="Upload", show_label=False, container=False)
                            narr_audio = gr.Audio(label="10 to 20 s of clean speech", sources=["upload", "microphone"],
                                                  type="filepath", elem_id="narr-audio")
                            narr_lib = gr.Dropdown(choices=[], label="Voice from your Library", visible=False)
                            narr_info = gr.Markdown(elem_classes="hint")
                            narr_text = gr.Textbox(label="Exact transcript", lines=2, elem_id="narr-text",
                                                   placeholder="Filled in automatically. Fix any misheard words.")
                        with gr.Column(scale=1):
                            gr.Markdown("Settings", elem_classes="section-title")
                            narr_seed = gr.Number(value=-1, precision=0, label="Seed", elem_id="narr-seed",
                                                  info="Used for every chunk. -1 picks one at random and shows it; a saved book keeps one fixed.")
                            narr_gap = gr.Slider(0.3, 2.0, value=0.8, step=0.1, label="Pause between paragraphs (s)")
                            narr_check = gr.Checkbox(value=True, label="Check every chunk with Whisper",
                                                     info="Retries a chunk once if words are skipped or garbled, then flags it. Uses a little more GPU.")
                            narr_save = gr.Checkbox(value=False, visible=False, label="Save progress so I can Resume",
                                                    info="Saved to your Library as it goes.")
                            with gr.Accordion("Pronunciations", open=False):
                                narr_pron = gr.Textbox(show_label=False, lines=4,
                                                       placeholder="One per line: written = how to say it\nCorbie Bay = Corby Bay")
                    gr.Markdown("Chapter", elem_classes="section-title")
                    with gr.Row(equal_height=True):
                        narr_title = gr.Textbox(label="Chapter title", scale=4,
                                                placeholder="e.g. Chapter 1: The Fog. Read out first; leave blank to skip.")
                        narr_upload = gr.UploadButton("Load .txt / .md", file_types=[".txt", ".md"], size="sm",
                                                      variant="secondary", scale=1)
                    narr_body = gr.Textbox(label="Chapter text", lines=14, max_length=N.MAX_CHAPTER_CHARS,
                                           placeholder="Paste the chapter. Blank lines separate paragraphs; *** marks a scene break.")
                    narr_est = gr.Markdown(elem_classes="hint")
                    with gr.Row(equal_height=True):
                        narr_go = gr.Button("Narrate chapter", variant="primary", elem_id="narr-go", elem_classes="go",
                                            scale=5)
                        narr_stop = gr.Button("Stop", variant="secondary", scale=1)
                    with gr.Row(equal_height=True, visible=False) as narr_resume_row:
                        narr_chapter = gr.Dropdown(choices=[], label="Chapters with saved progress", scale=4)
                        narr_resume = gr.Button("Resume", variant="secondary", scale=1)
                    narr_status = gr.Markdown(elem_id="narr-status", elem_classes="status")
                    narr_out = gr.Audio(label="Chapter", type="filepath", interactive=False)
                    narr_files = gr.File(label="Downloads: WAV, MP3 and subtitles (SRT)", file_count="multiple",
                                         interactive=False)

                    @gr.render(inputs=narr_run)
                    def render_flagged(run):
                        flagged_rows(run, narr_run, narr_status, narr_out, narr_files)

                # ---------------- Translate ----------------
                with gr.Tab("Translate", id="translate") as translate_tab:
                    tr_job = gr.State(None)    # transcript and translation so far
                    tr_tick = gr.State(0)      # next transcribe/translate request
                    tr_run = gr.State(None)    # the translated speech being made (Narrate's format)
                    tr_tick2 = gr.State(0)     # next speaking request
                    tr_halt = gr.State(False)
                    gr.Markdown(
                        "Upload speech in one language and get it back as subtitles and as speech in another, in the "
                        "same voice. One speaker per clip. Qwen3-TTS does the speaking, whichever voice model is "
                        "picked above.", elem_classes="hint")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3):
                            tr_audio = gr.Audio(label=f"Audio to translate (up to {T.MAX_SOURCE_MIN[ON_SPACE]} min)",
                                                sources=["upload", "microphone"], type="filepath", elem_id="tr-audio")
                        with gr.Column(scale=2):
                            tr_src = gr.Dropdown(T.SOURCE_CHOICES, value=T.AUTO, label="Spoken in")
                            tr_tgt = gr.Dropdown(SPOKEN_LANGUAGES, value="English", label="Translate into",
                                                 info="The languages Qwen3-TTS can speak")
                    tr_go = gr.Button("Transcribe and translate", variant="primary", elem_id="tr-go", elem_classes="go")
                    tr_status = gr.Markdown(elem_id="tr-status", elem_classes="status")
                    tr_table = gr.Dataframe(
                        headers=["#", "Time", "Original", "Translation"], datatype=["number", "str", "str", "str"],
                        type="array", interactive=True, wrap=True, elem_id="tr-table",
                        label="Check the translation. Edit the Translation column if anything is off.",
                        column_widths=["5%", "8%", "43%", "44%"])
                    tr_text_files = gr.File(
                        label="Text downloads: original subtitles, translated subtitles on the original timing, transcript",
                        file_count="multiple", interactive=False)
                    gr.Markdown("Speak it", elem_classes="section-title")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1):
                            tr_voice = gr.Radio(["Speaker in the upload"], value="Speaker in the upload", label="Voice")
                            tr_lib = gr.Dropdown(choices=[], label="Voice from your Library", visible=False)
                        with gr.Column(scale=1):
                            tr_seed = gr.Number(value=-1, precision=0, label="Seed", info="-1 = random",
                                                elem_id="tr-seed")
                            tr_check = gr.Checkbox(value=True, label="Check every chunk with Whisper",
                                                   info="Retries a chunk once if words are skipped or garbled, then flags it.")
                    with gr.Row(equal_height=True):
                        tr_speak = gr.Button("Speak translation", variant="primary", elem_id="tr-speak", elem_classes="go",
                                             scale=5)
                        tr_stop = gr.Button("Stop", variant="secondary", scale=1)
                    tr_status2 = gr.Markdown(elem_id="tr-status2", elem_classes="status")
                    tr_out = gr.Audio(label="Translated speech", type="filepath", interactive=False)
                    tr_files = gr.File(label="Downloads: WAV, MP3, subtitles and transcript", file_count="multiple",
                                       interactive=False)

                    @gr.render(inputs=tr_run)
                    def render_tr_flagged(run):
                        flagged_rows(run, tr_run, tr_status2, tr_out, tr_files)

                # ---------------- Library ----------------
                with gr.Tab("Library", id="library"):
                    lib_locked = gr.Markdown(
                        "**Keep your own Library of voices.** Sign in with Hugging Face and your saved voices go in a "
                        "private dataset in *your* account (`your-name/voice-clone-lab-library`), which only you can "
                        "see. This Space can create and use that one dataset, and nothing else in your account.\n\n"
                        "Rather not sign in? Clone, Design, Mix and Dialogue all work with your own clips, and the "
                        "Clone tab's **Voice pack** lets you download a voice and load it back later.",
                        elem_classes="hint",
                    )
                    with gr.Column(visible=False) as lib_panel:
                        lib_status = gr.Markdown(elem_classes="hint")
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3):
                                gr.Markdown("Your voices", elem_classes="section-title")
                                with gr.Row(equal_height=True):
                                    voice_pick = gr.Dropdown(choices=[], label="Saved voice", scale=4)
                                    lib_refresh_btn = gr.Button("Refresh", size="sm", variant="secondary", scale=1)
                                lib_preview = gr.Audio(label="Reference clip", type="filepath", interactive=False)
                                lib_details = gr.Markdown(elem_classes="hint")
                                load_btn = gr.Button("Load into Clone", variant="primary", elem_id="load-btn", elem_classes="go")
                                with gr.Row(equal_height=True):
                                    lib_pack_btn = gr.Button("Download as voice pack", size="sm", variant="secondary")
                                lib_pack_file = gr.File(label="Voice pack", interactive=False, visible=False)
                                with gr.Row(equal_height=True):
                                    del_confirm = gr.Checkbox(label="Yes, delete this voice", value=False, scale=2)
                                    del_btn = gr.Button("Delete", variant="stop", size="sm", scale=1)
                            with gr.Column(scale=2):
                                gr.Markdown("Save a voice", elem_classes="section-title")
                                clone_save_name = gr.Textbox(label="Name", placeholder="e.g. Narrator, Effie, Old Tam")
                                save_clone_btn = gr.Button("Save the Clone tab's current reference", variant="secondary")
                                gr.Markdown(
                                    "Saves the reference clip and transcript that are loaded in the Clone tab right now. "
                                    "Designed voices can be saved straight from the Design tab.",
                                    elem_classes="hint",
                                )
                                gr.Markdown("Import a voice pack", elem_classes="section-title")
                                lib_import = gr.UploadButton("Add a voice pack to the Library", file_types=[".zip"],
                                                             size="sm", variant="secondary")
                    if ON_SPACE:
                        gr.LoginButton("Sign in with Hugging Face", size="sm", variant="secondary")

            gr.Markdown("A Space for voice experiments. Only clone voices you own or have permission to use.",
                        elem_classes="hint")

        with gr.Column(scale=0, min_width=0, elem_id="side"):
            close_button = gr.Button("Close panel", size="sm", elem_id="close-panel")
            with gr.Column(elem_id="models-panel", elem_classes="side-panel"):
                gr.Markdown("## Models")
                gr.HTML(models_html(), padding=False)
            with gr.Column(elem_id="settings-panel", elem_classes="side-panel"):
                gr.Markdown("## Settings")
                temperature = gr.Slider(0.1, 1.2, value=get_engine(DEFAULT_ENGINE).temperature, step=0.05, label="Temperature",
                                        info="Lower is steadier, higher is more expressive. Used on every tab. "
                                             "Changing the model sets it to that model's usual value.")
                xvec_only = gr.Checkbox(
                    value=False, label="Speaker embedding only",
                    info="Ignores the transcript. More forgiving of a bad transcript, but a looser clone.",
                )

    # Clean the reference, then transcribe the cleaned clip so the transcript matches the audio.
    for trigger in (ref_audio.upload, ref_audio.stop_recording):
        trigger(prepare_reference, ref_audio, [ref_state, ref_info]).success(transcribe, ref_state, ref_text)
    ref_audio.clear(lambda: (None, "", ""), None, [ref_state, ref_info, ref_text])
    retranscribe.click(transcribe, ref_state, ref_text)

    for name, button in openers.items():
        button.click(None, js=f"() => window.voiceLabPanel('{name}')")
    close_button.click(None, js="() => window.voiceLabPanel('')")
    model.change(pick_model, model, [model_note, temperature, xvec_only], show_progress="hidden")

    generate.click(validate, [model, text, ref_state, ref_text, xvec_only], None).success(
        synthesise, [model, text, ref_state, ref_text, seed, xvec_only, temperature], [output, status, last_seed]
    )
    keep_seed.click(keep_last_seed, last_seed, seed, show_progress="hidden")

    design_btn.click(validate_design, [description, sample_text], None).success(
        design_voice, [description, sample_text, design_seed, temperature],
        [design_output, design_state, design_status],
    )
    for chip, desc in chips:
        chip.click(lambda d=desc: d, None, description, queue=False)

    # Library (quick actions: no loading overlay, which Gradio can leave stuck after an error)
    quiet = dict(show_progress="hidden")
    demo.load(show_library_controls, None,
              [lib_locked, lib_panel, design_save_row, mix_save_row, *slot_sources, *(m[0] for m in mix_sides)],
              **quiet)
    demo.load(library_refresh, None, [voice_pick, lib_status], **quiet)
    lib_refresh_btn.click(library_refresh, voice_pick, [voice_pick, lib_status], **quiet)
    voice_pick.change(library_show, voice_pick, [lib_preview, lib_details], **quiet)
    save_clone_btn.click(save_from_clone, [clone_save_name, ref_state, ref_text],
                         [voice_pick, lib_status, clone_save_name], **quiet)
    save_design_btn.click(save_from_design, [design_name, design_state, description],
                          [voice_pick, design_save_status, design_name], **quiet)
    load_btn.click(load_into_clone, voice_pick, [ref_audio, ref_state, ref_info, ref_text, tabs], **quiet)
    del_btn.click(delete_voice, [voice_pick, del_confirm], [voice_pick, lib_status, del_confirm], **quiet)
    lib_pack_btn.click(pack_from_library, voice_pick, lib_pack_file, **quiet)
    lib_import.upload(pack_into_library, lib_import, [voice_pick, lib_status], **quiet)
    pack_save.click(pack_from_clone, [pack_name, ref_state, ref_text], pack_file, **quiet)
    pack_load.upload(pack_into_clone, pack_load, [ref_audio, ref_state, ref_info, ref_text, pack_name], **quiet)
    to_clone.click(
        send_design_to_clone, design_state, [ref_audio, ref_state, ref_info, ref_text, tabs],
        show_progress="hidden",
    )

    # Dialogue
    for i in range(MAX_SPEAKERS):
        for trigger in (slot_audios[i].upload, slot_audios[i].stop_recording):
            trigger(prepare_reference, slot_audios[i], [slot_states[i], slot_infos[i]]).success(
                transcribe, slot_states[i], slot_texts[i])
        slot_audios[i].clear(lambda: (None, "", ""), None, [slot_states[i], slot_infos[i], slot_texts[i]])
        slot_sources[i].change(
            lambda s: (gr.update(visible=s == "Upload"),
                       slot_library_choices()[0] if s == "Library" else gr.update(visible=False)),
            slot_sources[i], [slot_audios[i], slot_libs[i]], **quiet)
        slot_libs[i].change(
            lambda slug, name, i=i: slot_from_library(slug, name, i), [slot_libs[i], slot_names[i]],
            [slot_states[i], slot_infos[i], slot_texts[i], slot_names[i]], **quiet)
    add_speaker.click(lambda n: set_speaker_count(n + 1), n_speakers, [n_speakers, *slot_boxes], queue=False)
    remove_speaker.click(lambda n: set_speaker_count(n - 1), n_speakers, [n_speakers, *slot_boxes], queue=False)
    dlg_example.click(example_script, slot_names, dlg_script, queue=False)
    dlg_generate.click(
        make_scene,
        [model, dlg_script, dlg_gap, dlg_seed, dlg_format, temperature, xvec_only, dlg_tick, n_speakers,
         *slot_names, *slot_states, *slot_texts],
        [dlg_status, dlg_audio, dlg_file, scene_state, dlg_job, dlg_tick],
    )
    dlg_tick.change(scene_step, [dlg_job, dlg_tick, dlg_format],
                    [dlg_status, dlg_audio, dlg_file, scene_state, dlg_job, dlg_tick])
    dlg_format.change(rebuild_download, [scene_state, dlg_format], dlg_file, **quiet)

    # Mix
    for side, (m_source, m_audio, m_lib, m_info, m_state) in zip(("A", "B"), mix_sides):
        for trigger in (m_audio.upload, m_audio.stop_recording):
            trigger(lambda p, s=side: mix_side_upload(p, s), m_audio, [m_state, m_info])
        m_audio.clear(lambda: (None, ""), None, [m_state, m_info])
        m_source.change(
            lambda s: (gr.update(visible=s == "Upload"),
                       slot_library_choices()[0] if s == "Library" else gr.update(visible=False),
                       None, ""),
            m_source, [m_audio, m_lib, m_state, m_info], **quiet)
        m_lib.change(mix_side_library, m_lib, [m_state, m_info], **quiet)
    mix_btn.click(validate_mix, [mix_sides[0][4], mix_sides[1][4], mix_text], None).success(
        mix_voice, [model, mix_sides[0][4], mix_sides[1][4], mix_blend, mix_text, mix_seed, temperature],
        [mix_output, mix_state, mix_status],
    )
    save_mix_btn.click(save_from_mix, [mix_name, mix_state], [voice_pick, mix_save_status, mix_name], **quiet)
    mix_to_clone.click(send_design_to_clone, mix_state, [ref_audio, ref_state, ref_info, ref_text, tabs], **quiet)
    mix_libs = [mix_sides[0][2], mix_sides[1][2]]
    demo.load(library_dropdowns_keep, mix_libs, mix_libs, **quiet)
    mix_tab.select(library_dropdowns_keep, mix_libs, mix_libs, **quiet)
    dialogue_tab.select(library_dropdowns_keep, slot_libs, slot_libs, **quiet)

    # Narrate
    demo.load(show_narrate_controls, None, [narr_book_row, narr_save, narr_resume_row, narr_signed_out, narr_source],
              **quiet)
    narrate_tab.select(narr_books, narr_book, narr_book, **quiet)
    narrate_tab.select(library_dropdowns_keep, narr_lib, narr_lib, **quiet)
    narrate_tab.select(narr_chapters, narr_book, narr_chapter, **quiet)
    for trigger in (narr_audio.upload, narr_audio.stop_recording):
        trigger(prepare_reference, narr_audio, [narr_state, narr_info]).success(transcribe, narr_state, narr_text)
    narr_audio.clear(lambda: (None, "", ""), None, [narr_state, narr_info, narr_text])
    narr_source.change(
        lambda s: (gr.update(visible=s == "Upload"),
                   slot_library_choices()[0] if s == "Library" else gr.update(visible=False)),
        narr_source, [narr_audio, narr_lib], **quiet)
    narr_lib.change(narr_from_library, narr_lib, [narr_state, narr_info, narr_text], **quiet)
    narr_book.change(load_narr_book, narr_book,
                     [narr_state, narr_info, narr_text, narr_seed, narr_gap, narr_check, narr_pron, narr_book_status,
                      narr_chapter], **quiet)
    narr_book_save.click(save_narr_book,
                         [narr_book_name, narr_state, narr_text, model, temperature, xvec_only, narr_seed, narr_gap,
                          narr_check, narr_pron],
                         [narr_book, narr_seed, narr_book_status, narr_book_name], **quiet)
    for comp in (narr_title, narr_body, narr_check):
        comp.change(narr_estimate, [narr_title, narr_body, narr_check], narr_est, **quiet)
    narr_upload.upload(narr_load_file, narr_upload, [narr_title, narr_body], **quiet)
    narr_outputs = [narr_status, narr_out, narr_files, narr_run, narr_tick, narr_halt]
    narr_go.click(start_chapter,
                  [narr_book, narr_title, narr_body, narr_state, narr_text, model, temperature, xvec_only, narr_seed,
                   narr_gap, narr_check, narr_pron, narr_save, narr_tick], narr_outputs)
    narr_resume.click(resume_chapter, [narr_book, narr_chapter, narr_tick], narr_outputs)
    narr_tick.change(narr_step, [narr_run, narr_tick, narr_halt], [narr_status, narr_out, narr_files, narr_run, narr_tick])
    narr_stop.click(lambda: (True, "Stopping after the current batch..."), None, [narr_halt, narr_status], **quiet)

    # Translate
    demo.load(show_translate_controls, None, tr_voice, **quiet)
    translate_tab.select(library_dropdowns_keep, tr_lib, tr_lib, **quiet)
    tr_voice.change(lambda v: slot_library_choices()[0] if v == "Library" else gr.update(visible=False),
                    tr_voice, tr_lib, **quiet)
    tr_go.click(tr_start, [tr_audio, tr_src, tr_tgt, tr_tick], [tr_status, tr_table, tr_text_files, tr_job, tr_tick])
    tr_tick.change(tr_step, [tr_job, tr_tick], [tr_status, tr_table, tr_text_files, tr_job, tr_tick])
    tr_speak.click(tr_speak_start, [tr_job, tr_table, tr_voice, tr_lib, temperature, tr_seed, tr_check, tr_tick2],
                   [tr_status2, tr_out, tr_files, tr_run, tr_tick2, tr_halt])
    tr_tick2.change(narr_step, [tr_run, tr_tick2, tr_halt], [tr_status2, tr_out, tr_files, tr_run, tr_tick2])
    tr_stop.click(lambda: (True, "Stopping after the current batch..."), None, [tr_halt, tr_status2], **quiet)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD)
