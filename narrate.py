"""Narrate: one narrator reads a whole chapter. Everything here runs on the CPU; the GPU part is in app.py.

A chapter becomes a list of chunks (a sentence or a few, never more than CHUNK_CHARS), each with the pause
that follows it. Every chunk is spoken with the same seed, so the narrator sounds the same from start to
finish and from one chapter to the next. Whisper listens back to each chunk; ones that don't match the
text are retried once, then flagged for you to redo.

Books (narrator, seed, model and settings, saved once) and chapter progress (for Resume) live in the
signed-in person's own Library dataset, under books/<book>/.
"""

import datetime
import difflib
import json
import math
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

from library import LIBRARY, slugify

CHUNK_CHARS = 260            # about 15 s of speech: long enough to flow, short enough not to drift
DENSE_CHUNK_CHARS = 90       # Chinese, Japanese and Korean pack far more speech into a character: about 20 s
DENSE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")
SENTENCE_GAP = 0.30          # seconds between chunks inside a paragraph
SCENE_GAP = 2.0              # for *** and similar breaks
TITLE_GAP = 1.5
TARGET_LUFS = -16            # a usual level for spoken word; YouTube turns it down to -14 at most
CHECK_THRESHOLD = 0.80       # share of words Whisper must hear for a chunk to pass
CUE_CHARS = 84               # two subtitle lines of 42
WORDS_PER_MIN = 150
GPU_PER_AUDIO = 0.8          # rough GPU seconds for each second of speech (same guess as the other tabs)
CHECK_PER_AUDIO = 0.1        # extra for Whisper's check
BATCH_OVERHEAD_S = 20        # each GPU call's start-up
MAX_CHAPTER_CHARS = 60_000   # about 10,000 words, roughly an hour of audio
QUOTA_NOTE = ("ZeroGPU gives about **40 min** of GPU a day on a PRO account and **5 min** on a free one, "
              "shared with anything else you do on ZeroGPU.")

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "mt", "no", "fig", "vol",
                 "e.g", "i.e", "approx", "dept", "est", "capt", "col", "gen", "lt", "sgt", "rev"}
SCENE_BREAK_RE = re.compile(r"^\s*(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:~\s*){3,}|#)\s*$")
SENTENCE_RE = re.compile(r".+?(?:[.!?…]+[\"'”’)\]]*(?=\s|$)|[。！？]+[」』”’）)]*|$)", re.DOTALL)
CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:–—])\s+")


# --------------------------------------------------------------------------------------
# Text to chunks
# --------------------------------------------------------------------------------------
def clean_markdown(text: str) -> str:
    """Strip the bits of Markdown that would otherwise be read out."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)  # headings
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)                     # bold
    text = re.sub(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])", r"\2", text)  # italics
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)                # links
    return text


def split_sentences(paragraph: str):
    parts = [m.group(0).strip() for m in SENTENCE_RE.finditer(paragraph) if m.group(0).strip()]
    merged = []
    for part in parts:
        if merged:
            last_word = merged[-1].split()[-1].lower().rstrip(".").lstrip("(\"'“‘")
            if last_word in ABBREVIATIONS or re.fullmatch(r"[a-z]", last_word):
                merged[-1] = f"{merged[-1]} {part}"
                continue
        merged.append(part)
    return merged


def split_long(sentence: str, limit: int):
    """A sentence longer than the limit: break at commas, semicolons and dashes, then between words."""
    pieces, cur = [], ""
    for clause in CLAUSE_SPLIT_RE.split(sentence):
        for word in clause.split():
            if cur and len(cur) + 1 + len(word) > limit:
                pieces.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip()
        if cur and len(cur) > limit * 0.6:
            pieces.append(cur)
            cur = ""
    if cur:
        pieces.append(cur)
    # Languages without spaces (Chinese, Japanese) can leave one long piece: cut it by length.
    return [p[i:i + limit] for p in pieces for i in range(0, len(p), limit)]


def parse_pronunciations(text: str):
    """Lines like 'Corbie Bay = Corby Bay'. Returns [(compiled pattern, replacement)]."""
    rules = []
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        written, said = (s.strip() for s in line.split("=", 1))
        if written and said:
            rules.append((re.compile(rf"(?<!\w){re.escape(written)}(?!\w)", re.IGNORECASE), said))
    return rules


def apply_pronunciations(text: str, rules) -> str:
    for pattern, said in rules:
        text = pattern.sub(said, text)
    return text


def is_dense(text: str) -> bool:
    """Mostly Chinese, Japanese or Korean, where one character is a syllable or a whole word."""
    letters = [c for c in text or "" if not c.isspace()]
    return bool(letters) and sum(bool(DENSE_RE.match(c)) for c in letters) / len(letters) > 0.3


def speech_cap(text: str) -> float:
    """The most seconds a chunk may take before it counts as running on: well over twice the usual pace."""
    expected = len([c for c in text if not c.isspace()]) / (5 if is_dense(text) else 14)
    return min(160.0, 8 + 2.5 * expected)


def chapter_chunks(title: str, body: str, paragraph_gap: float, pronunciations: str = "", limit: int = CHUNK_CHARS):
    """The chapter as chunks: {"text": what the subtitles show, "say": what is spoken, "pause": seconds after}."""
    if limit == CHUNK_CHARS and is_dense(f"{title} {body}"):
        limit = DENSE_CHUNK_CHARS
    rules = parse_pronunciations(pronunciations)
    chunks = []

    def add(text, pause):
        chunks.append({"text": text, "say": apply_pronunciations(text, rules), "pause": pause})

    if (title or "").strip():
        add(title.strip(), TITLE_GAP)
    # Scene breaks are spotted before Markdown is cleaned, since *** looks like emphasis to the cleaner.
    blocks = re.split(r"\n\s*\n", (body or "").replace("\r\n", "\n").replace("\r", "\n"))
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        if all(SCENE_BREAK_RE.match(ln) for ln in lines):
            if chunks:
                chunks[-1]["pause"] = max(chunks[-1]["pause"], SCENE_GAP)
            continue
        paragraph = " ".join(clean_markdown(ln).strip() for ln in lines if not SCENE_BREAK_RE.match(ln))
        if not paragraph.strip():
            continue
        cur = ""
        para_start = len(chunks)
        for sentence in split_sentences(paragraph):
            for piece in ([sentence] if len(sentence) <= limit else split_long(sentence, limit)):
                if cur and len(cur) + 1 + len(piece) > limit:
                    add(cur, SENTENCE_GAP)
                    cur = piece
                else:
                    cur = f"{cur} {piece}".strip()
        if cur:
            add(cur, SENTENCE_GAP)
        if len(chunks) > para_start:
            chunks[-1]["pause"] = float(paragraph_gap)
    return chunks


def read_text_file(path) -> tuple:
    """(title, body) from an uploaded .txt or .md. A first-line Markdown heading becomes the title."""
    raw = Path(path).read_bytes()[: MAX_CHAPTER_CHARS * 4]
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    first, _, rest = text.lstrip().partition("\n")
    if first.startswith("#"):
        return first.lstrip("#").strip(), rest.strip()
    return "", text.strip()


# --------------------------------------------------------------------------------------
# Estimates (shown before starting, so nobody gets surprised by the daily GPU allowance)
# --------------------------------------------------------------------------------------
def estimate(title, body, check: bool, on_space: bool) -> str:
    words = len(f"{title or ''} {body or ''}".split())
    if not words:
        return ""
    audio_min = words / WORDS_PER_MIN
    gpu_s = audio_min * 60 * (GPU_PER_AUDIO + (CHECK_PER_AUDIO if check else 0))
    gpu_min = (gpu_s + BATCH_OVERHEAD_S * max(1, math.ceil(gpu_s / 130))) / 60
    line = f"**{words:,} words**, about **{audio_min:.0f} min** of audio and roughly **{gpu_min:.0f} min** of GPU time."
    if not on_space:
        return line
    if gpu_min > 40:
        tail = " That's more than a whole day's PRO allowance, so it will take Resume over several days."
    elif gpu_min > 5:
        tail = " Fits in a PRO day if you haven't used much yet; a free account will need Resume."
    else:
        tail = " Should fit in one go."
    return f"{line} {QUOTA_NOTE}{tail}"


def gpu_estimate_seconds(jobs, check: bool) -> int:
    audio_s = sum(max(1.5, len(j["say"].split()) / (WORDS_PER_MIN / 60)) for j in jobs)
    per = GPU_PER_AUDIO + (CHECK_PER_AUDIO if check else 0)
    return int(min(max(BATCH_OVERHEAD_S + per * audio_s + 2 * len(jobs), 30), 180))


def batches(jobs, check: bool, budget: int = 150):
    """Group chunks so each GPU call stays inside its time budget."""
    out, cur = [], []
    for j in jobs:
        if cur and gpu_estimate_seconds(cur + [j], check) > budget:
            out.append(cur)
            cur = []
        cur.append(j)
    if cur:
        out.append(cur)
    return out


# --------------------------------------------------------------------------------------
# Whisper check
# --------------------------------------------------------------------------------------
NUMBER_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
                "7": "seven", "8": "eight", "9": "nine", "10": "ten"}


def words_of(text: str):
    text = text.lower().replace("’", "'")
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)  # letters and digits in any script
    return [NUMBER_WORDS.get(t, t).strip("'") for t in tokens if t.strip("'")]


def heard_score(expected: str, heard: str) -> float:
    """Share of the expected letters that Whisper heard, in order (1.0 = all of it). Comparing letters,
    not words, means "o'clock" and "o clock" match. Repeated or invented speech counts against it."""
    a, b = "".join(words_of(expected)).replace("'", ""), "".join(words_of(heard)).replace("'", "")
    if not a:
        return 1.0
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    extra = max(0, len(b) - len(a)) / len(a)
    return max(0.0, matched / len(a) - 0.5 * extra)


# --------------------------------------------------------------------------------------
# Building the chapter files
# --------------------------------------------------------------------------------------
def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def cues_for(text: str, start: float, dur: float):
    """Split a chunk's text into subtitle-sized cues, timed by their share of the characters."""
    words, cues, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > CUE_CHARS:
            cues.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        cues.append(cur)
    total = sum(len(c) for c in cues) or 1
    out, t = [], start
    for c in cues:
        d = dur * len(c) / total
        out.append((t, t + d, wrap_cue(c)))
        t += d
    return out


def wrap_cue(text: str) -> str:
    if len(text) <= 42:
        return text
    mid = len(text) // 2
    left, right = text.rfind(" ", 0, mid + 1), text.find(" ", mid)
    cut = left if left != -1 and (right == -1 or mid - left <= right - mid) else right
    return text if cut == -1 else f"{text[:cut]}\n{text[cut + 1:]}"


def level_chunk(wav, target_rms=0.1):
    """Even out each chunk so the narrator doesn't drift louder or quieter across a chapter."""
    import librosa

    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    trimmed, _ = librosa.effects.trim(wav, top_db=40)
    wav = trimmed if len(trimmed) else wav
    rms = float(np.sqrt(np.mean(wav ** 2))) or 1e-6
    wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav))) or 1.0
    return wav * (0.95 / peak) if peak > 0.95 else wav


def loudnorm(src: Path, dest: Path, mp3: bool = False) -> bool:
    """Bring the chapter to TARGET_LUFS with ffmpeg. False if ffmpeg isn't available."""
    if not shutil.which("ffmpeg"):
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
           "-af", f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11"]
    cmd += ["-codec:a", "libmp3lame", "-b:a", "128k"] if mp3 else ["-ar", "48000", "-c:a", "pcm_s16le"]
    return subprocess.run(cmd + [str(dest)], capture_output=True).returncode == 0


def build_chapter(manifest: dict, chunk_dir: Path, out_dir: Path):
    """Join the finished chunks with their pauses. Returns (path to play, [wav, mp3, srt], duration)."""
    sr = int(manifest["sr"])
    pieces, cues, t = [], [], 0.0
    for c in manifest["chunks"]:
        if not c.get("done"):
            continue
        wav, _ = sf.read(chunk_dir / c["file"], dtype="float32")
        dur = len(wav) / sr
        cues.extend(cues_for(c["text"], t, dur))
        pieces += [wav, np.zeros(int(c["pause"] * sr), dtype=np.float32)]
        t += dur + c["pause"]
    if not pieces:
        raise gr.Error("No chunks are finished yet.")
    full = np.concatenate(pieces[:-1])  # no silence after the last chunk
    name = slugify(manifest.get("title") or "") or "chapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / f"{name}-raw.wav"
    sf.write(raw, full, sr, subtype="PCM_16")
    wav_path, mp3_path, srt_path = out_dir / f"{name}.wav", out_dir / f"{name}.mp3", out_dir / f"{name}.srt"
    if not loudnorm(raw, wav_path):
        shutil.copy(raw, wav_path)
    files = [wav_path]
    if loudnorm(wav_path, mp3_path, mp3=True):
        files.append(mp3_path)
    srt_path.write_text("\n".join(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n"
                                  for i, (a, b, text) in enumerate(cues, 1)), encoding="utf-8")
    files.append(srt_path)
    preview = mp3_path if mp3_path in files else wav_path  # the MP3 loads far quicker in the player
    return str(preview), [str(f) for f in files], len(full) / sr


# --------------------------------------------------------------------------------------
# Manifests, books and progress
# --------------------------------------------------------------------------------------
def new_manifest(book: str, title: str, chunks, settings: dict) -> dict:
    return {
        "version": 1, "book": book, "title": title, "chapter": slugify(title) or "chapter",
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        **settings, "sr": None,
        "chunks": [dict(c, i=i, file=f"{i:04d}.wav", done=False, seed=None, score=None, heard="", flag=False)
                   for i, c in enumerate(chunks, 1)],
    }


def progress_line(m: dict, plain: bool = False) -> str:
    done = sum(c["done"] for c in m["chunks"])
    flagged = sum(c["flag"] for c in m["chunks"])
    text = f"{done} of {len(m['chunks'])} chunks done"
    if not flagged:
        return text
    return text + (f", {flagged} flagged" if plain else f", **{flagged} flagged** to check")


def book_dir(book_slug: str) -> str:
    return f"books/{book_slug}"


def list_books():
    metas = []
    for name in LIBRARY.files("books/"):
        if name.count("/") == 2 and name.endswith("/book.json"):
            path = LIBRARY.fetch(name)
            if path:
                metas.append(json.loads(Path(path).read_text()))
    return sorted(metas, key=lambda m: m["name"].lower())


def save_book(name: str, narrator_wav: str, settings: dict) -> dict:
    slug = slugify(name)
    if not slug:
        raise gr.Error("Give the book a name (letters or numbers).")
    meta = {"name": name.strip(), "slug": slug, **settings,
            "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    LIBRARY.put({f"{book_dir(slug)}/book.json": json.dumps(meta, indent=2).encode(),
                 f"{book_dir(slug)}/narrator.wav": narrator_wav}, f"Save book: {meta['name']}")
    return meta


def load_book(slug: str):
    """(meta, narrator wav path)"""
    meta_path = LIBRARY.fetch(f"{book_dir(slug)}/book.json")
    wav = LIBRARY.fetch(f"{book_dir(slug)}/narrator.wav")
    if not meta_path or not wav:
        raise gr.Error("That book couldn't be found in your Library.")
    return json.loads(Path(meta_path).read_text()), wav


def save_progress(manifest: dict, chunk_dir: Path, new_files):
    """Commit the manifest and any newly finished chunk files in one go."""
    base = f"{book_dir(manifest['book'])}/chapters/{manifest['chapter']}"
    files = {f"{base}/manifest.json": json.dumps(manifest, indent=2).encode()}
    for f in new_files:
        files[f"{base}/chunks/{f}"] = str(chunk_dir / f)
    LIBRARY.put(files, f"Narration progress: {manifest['title'] or manifest['chapter']} ({progress_line(manifest, plain=True)})")


def unfinished_chapters(book_slug: str):
    """[(label, chapter slug)] for chapters with saved progress."""
    out = []
    for name in LIBRARY.files(f"{book_dir(book_slug)}/chapters/"):
        if name.endswith("/manifest.json"):
            path = LIBRARY.fetch(name)
            if path:
                m = json.loads(Path(path).read_text())
                out.append((f"{m.get('title') or m['chapter']} · {progress_line(m, plain=True)}", m["chapter"]))
    return out


def load_progress(book_slug: str, chapter_slug: str, chunk_dir: Path) -> dict:
    """Fetch a chapter's manifest and its finished chunks into chunk_dir."""
    base = f"{book_dir(book_slug)}/chapters/{chapter_slug}"
    path = LIBRARY.fetch(f"{base}/manifest.json")
    if not path:
        raise gr.Error("No saved progress for that chapter.")
    m = json.loads(Path(path).read_text())
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for c in m["chunks"]:
        if c["done"]:
            src = LIBRARY.fetch(f"{base}/chunks/{c['file']}")
            if src:
                shutil.copy(src, chunk_dir / c["file"])
            else:
                c["done"] = False  # file missing: make it again
    return m


def work_dir() -> Path:
    d = Path(tempfile.gettempdir()) / f"narrate-{uuid.uuid4().hex[:10]}"
    (d / "chunks").mkdir(parents=True)
    return d
