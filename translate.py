"""Translate: speech in one language becomes speech (and subtitles) in another, in the same voice.

1. Whisper transcribes the upload with timestamps and spots the language.
2. Qwen3-4B-Instruct translates it a batch of lines at a time, with the lines before as context. Whisper turbo
   can't do this step itself: it was trained on transcription only.
3. You check and edit the translation in a table.
4. Qwen3-TTS speaks it in the same voice, using Narrate's batching (one GPU request per batch), with the pauses
   of the original between lines.

Everything in this file runs on the CPU; the GPU calls are in app.py.
"""

import re
from collections import Counter
from pathlib import Path

import soundfile as sf

import narrate as N

try:
    from transformers.models.whisper.tokenization_whisper import LANGUAGES  # code -> lower-case name
except Exception:  # pragma: no cover
    LANGUAGES = {"en": "english"}

AUTO = "Auto-detect"
SOURCE_CHOICES = [AUTO] + sorted({name.title() for name in LANGUAGES.values()})
MAX_SOURCE_MIN = {True: 30, False: 180}   # on the Space / anywhere else
LINES_PER_BATCH = 25
CONTEXT_LINES = 4
REF_MIN_S, REF_MAX_S = 8.0, 20.0
GAP_MIN, GAP_MAX = 0.2, 1.5


# --------------------------------------------------------------------------------------
# Whisper's output
# --------------------------------------------------------------------------------------
def detected_language(chunks) -> str:
    langs = [c.get("language") for c in chunks if c.get("language")]
    return Counter(langs).most_common(1)[0][0].title() if langs else "English"


def segments_from_whisper(chunks, total_s: float):
    """[{start, end, text}] from Whisper's timestamped chunks, with tiny fragments folded into the line before."""
    segs = []
    for c in chunks:
        text = (c.get("text") or "").strip()
        if not text:
            continue
        start, end = c.get("timestamp") or (None, None)
        start = float(start or (segs[-1]["end"] if segs else 0.0))
        end = float(end if end is not None else total_s)
        if segs and len(text) < 15 and start - segs[-1]["end"] < 0.6:
            segs[-1]["text"] = f"{segs[-1]['text']} {text}"
            segs[-1]["end"] = max(segs[-1]["end"], end)
            continue
        segs.append({"start": start, "end": max(end, start + 0.1), "text": text})
    return segs


def pick_reference(segs):
    """The stretch of consecutive lines closest to 8 to 20 s, for cloning the speaker. (start, end, text)"""
    best, best_score = None, -1.0
    for i in range(len(segs)):
        for j in range(i, len(segs)):
            dur = segs[j]["end"] - segs[i]["start"]
            if dur > REF_MAX_S and j > i:
                break
            score = min(dur, REF_MAX_S) + (5 if dur >= REF_MIN_S else 0)
            if score > best_score:
                best, best_score = (i, j), score
    if best is None:
        return None
    i, j = best
    # Never cut mid-line: the transcript has to match the audio exactly. Whisper lines are 30 s at most.
    return segs[i]["start"], segs[j]["end"], " ".join(s["text"] for s in segs[i:j + 1])


def cut(path, start: float, end: float, dest: Path) -> str:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    sf.write(dest, wav[int(start * sr):int(end * sr)].mean(axis=1), sr, subtype="PCM_16")
    return str(dest)


# --------------------------------------------------------------------------------------
# Translation prompts
# --------------------------------------------------------------------------------------
def translation_messages(lines, source: str, target: str, context):
    system = (f"You translate {source} into {target} for a voice-over. Translate each numbered line into natural, "
              f"spoken {target}, keeping the meaning, tone and any names. Reply with exactly the same numbers, one "
              f"line each, written as `N. translation`, and nothing else.")
    parts = []
    if context:
        parts.append("Earlier lines, for context only (don't translate these):\n" + "\n".join(context))
    parts.append("Lines to translate:\n" + "\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1)))
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def parse_numbered(text: str, n: int):
    """The model's reply as a list of n translations (None where a number is missing)."""
    out = [None] * n
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(\d+)\s*[.)：:]\s*(.*\S)\s*$", line)
        if m and 1 <= int(m.group(1)) <= n and out[int(m.group(1)) - 1] is None:
            out[int(m.group(1)) - 1] = m.group(2)
    return out


# --------------------------------------------------------------------------------------
# Table, subtitles and speech
# --------------------------------------------------------------------------------------
def clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m}:{s:02d}"


def table_rows(segs, translations):
    return [[i + 1, clock(s["start"]), s["text"], translations[i] if i < len(translations) else ""]
            for i, s in enumerate(segs)]


def translations_from_table(rows, n: int):
    """Read the (possibly edited) Translation column back, one entry per line."""
    out = []
    for i in range(n):
        value = rows[i][3] if rows is not None and i < len(rows) and len(rows[i]) > 3 else ""
        out.append(str(value or "").strip())
    return out


def srt(segs, texts) -> str:
    return "\n".join(f"{i}\n{N.srt_time(s['start'])} --> {N.srt_time(s['end'])}\n{N.wrap_cue(t)}\n"
                     for i, (s, t) in enumerate(zip(segs, texts), 1) if t)


def transcript(segs, translations, source: str, target: str) -> str:
    lines = [f"Transcript ({source}) and translation ({target})", ""]
    for s, t in zip(segs, translations):
        lines += [f"[{clock(s['start'])}] {s['text']}", f"        {t}", ""]
    return "\n".join(lines)


def text_files(segs, translations, source, target, out_dir: Path):
    """Original subtitles, translated subtitles (on the original timing) and a side-by-side transcript."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src_code = next((k for k, v in LANGUAGES.items() if v == source.lower()), "src")
    tgt_code = next((k for k, v in LANGUAGES.items() if v == target.lower()), "tgt")
    files = {f"original-{src_code}.srt": srt(segs, [s["text"] for s in segs]),
             f"translation-{tgt_code}-original-timing.srt": srt(segs, translations),
             "transcript.txt": transcript(segs, translations, source, target)}
    paths = []
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8")
        paths.append(str(out_dir / name))
    return paths


def speech_chunks(segs, translations):
    """Narrate-style chunks for the translated speech, keeping the original's pauses between lines."""
    chunks = []
    for i, (s, t) in enumerate(zip(segs, translations)):
        if not t:
            continue
        gap = 0.0 if i == len(segs) - 1 else min(max(segs[i + 1]["start"] - s["end"], GAP_MIN), GAP_MAX)
        chunks += N.chapter_chunks("", t, gap)
    return chunks


def estimate(total_s: float, on_space: bool) -> str:
    minutes = total_s / 60
    gpu = 0.5 + minutes * 0.15 + minutes * (N.GPU_PER_AUDIO + N.CHECK_PER_AUDIO)
    line = (f"About **{minutes:.1f} min** of speech. Transcribing and translating takes a minute or two of GPU; "
            f"speaking it takes roughly **{gpu:.0f} min** more.")
    return f"{line} {N.QUOTA_NOTE}" if on_space else line
