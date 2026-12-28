"""Downloads from Hugging Face, and what the page should say while they run. The display comes from Fluxxen.

Used when the app runs on your own or a rented machine. On the Space every model is loaded before the page opens.
Files go in Hugging Face's own cache (move it with HF_HOME), so other programs on the machine can share them.
"""

import os
import shutil
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from threading import Lock, RLock

SPEED_SECONDS = 10  # speed is the average over this long, so that it doesn't jump about
SPARE_BYTES = 2e9  # disk space to leave free

_shown = []  # what is going on now, oldest first
_lock = Lock()
_one_at_a_time = RLock()


class Task:
    """Something worth waiting for."""

    fraction = None  # how much is done, if known

    def __init__(self, text):
        self.text = text

    def describe(self):
        return self.text


class Download(Task):
    """One or more files, counted together by looking at how much of them is on the disk."""

    def __init__(self, name, files):
        super().__init__(f"Downloading {name}")
        self.files = files  # [(path once complete, bytes)]
        self.total = sum(size for _, size in files)
        self.samples = deque()

    @property
    def done(self):
        return sum(min(_size_so_far(path), size) for path, size in self.files)

    @property
    def fraction(self):
        return min(self.done / self.total, 1) if self.total else None

    def describe(self):
        now, done = time.monotonic(), self.done
        with _lock:  # several pages may ask at once
            if not self.samples or now - self.samples[-1][0] > 0.4:
                self.samples.append((now, done))
            while len(self.samples) > 2 and now - self.samples[0][0] > SPEED_SECONDS:
                self.samples.popleft()
            (start, before), (end, after) = self.samples[0], self.samples[-1]
        unit, size = ("GB", 1e9) if self.total >= 1e9 else ("MB", 1e6)
        digits = 1 if unit == "GB" else 0
        parts = [self.text, f"{done / size:.{digits}f} of {self.total / size:.{digits}f} {unit}"]
        if end - start > 1 and after > before:
            speed = (after - before) / (end - start)
            parts.append(f"{speed / 1e6:.0f} MB/s" if speed >= 1e6 else f"{speed / 1e3:.0f} kB/s")
            parts.append(time_left((self.total - done) / speed))
        return " · ".join(parts)


def _size_so_far(path):
    for candidate in (path, path.with_name(path.name + ".incomplete")):
        try:
            return candidate.stat().st_size
        except FileNotFoundError:
            continue
    return 0


def time_left(seconds):
    if seconds < 60:
        return "less than a minute left"
    minutes = round(seconds / 60)
    return f"about {minutes} min left" if minutes < 90 else f"about {round(minutes / 60)} hours left"


def current():
    """What to show on the page, or None."""
    with _lock:
        return _shown[0] if _shown else None


@contextmanager
def show(task):
    with _lock:
        _shown.append(task)
    try:
        yield task
    finally:
        with _lock:
            _shown.remove(task)


def working(text):
    """Show a message while something without a known length happens."""
    return show(Task(text))


def path_of(repo, name, revision=None):
    """Where a downloaded file is, or None."""
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo, name, revision=revision)
    return Path(found) if isinstance(found, str) and Path(found).is_file() else None


def is_here(model):
    """`weights` are downloaded last, so if they are here then so is everything else."""
    return all(path_of(model.repo, name, model.revision) for name in model.weights)


def fetch(model):
    """Download what the model still needs. `only_weights` is for repos that hold many other models."""
    if is_here(model):
        return
    # The other way Hugging Face downloads doesn't leave its progress where it can be seen.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, constants, hf_hub_download
    from huggingface_hub.file_download import repo_folder_name

    constants.HF_HUB_DISABLE_XET = True
    with _one_at_a_time:
        with working(f"Looking for {model.name}"):
            info = HfApi().model_info(model.repo, revision=model.revision, files_metadata=True)
        wanted = [s for s in info.siblings if s.rfilename in model.weights or not model.only_weights]
        missing = [s for s in wanted if not path_of(model.repo, s.rfilename, model.revision)]
        missing.sort(key=lambda s: s.rfilename in model.weights)
        cache = Path(constants.HF_HUB_CACHE)
        blobs = cache / repo_folder_name(repo_id=model.repo, repo_type="model") / "blobs"
        files = [(blobs / (s.lfs.sha256 if s.lfs else s.blob_id), s.size or 0) for s in missing]
        download = Download(model.name, files)
        cache.mkdir(parents=True, exist_ok=True)
        needed, free = download.total - download.done, shutil.disk_usage(cache).free
        if needed + SPARE_BYTES > free:
            raise RuntimeError(f"{model.name} needs {needed / 1e9:.1f} GB more disk space, plus a little spare, "
                               f"and only {free / 1e9:.1f} GB is free. Delete a model you don't use, or set HF_HOME to a bigger disk.")
        with show(download):
            for s in missing:
                hf_hub_download(model.repo, s.rfilename, revision=model.revision)


def remove(model):
    """Delete the weights, which are nearly all of a model. The few small files left behind do no harm."""
    with _one_at_a_time:
        for name in model.weights:
            if link := path_of(model.repo, name, model.revision):
                link.resolve().unlink(missing_ok=True)
                link.unlink(missing_ok=True)
