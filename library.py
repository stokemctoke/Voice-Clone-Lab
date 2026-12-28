"""Voice Clone Lab library: named voices kept in an HF dataset (or a local folder without a token).

On a Space, only the owner, signed in with Hugging Face, can list, load, save or delete voices.
"""

import datetime
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import librosa
from gradio.context import LocalContext

# --------------------------------------------------------------------------------------
LIBRARY_REPO = "stokemctoke/voice-clone-lab-library"
ON_SPACE = bool(os.environ.get("SPACE_ID"))
OWNER = os.environ.get("SPACE_AUTHOR_NAME") or "stokemctoke"


def is_owner() -> bool:
    """True if the current request comes from the signed-in Space owner. Anything unclear counts as no."""
    if not ON_SPACE:
        return True  # running on your own computer
    try:
        request = LocalContext.request.get(None)
        session = getattr(getattr(request, "request", None) or request, "session", None) or {}
        info = session["oauth_info"]
        if (info.get("expires_at") or 0) < time.time():
            return False
        return info["userinfo"]["preferred_username"].lower() == OWNER.lower()
    except Exception:
        return False


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:60]


class VoiceLibrary:
    """Each voice is a folder: voices/<slug>/ref.wav (cleaned reference) + meta.json."""

    def __init__(self):
        self.token = os.environ.get("HF_TOKEN")
        self.remote = bool(self.token)
        self.error = None
        self.local_dir = Path(tempfile.gettempdir()) / "voice-library" if ON_SPACE else Path(__file__).parent / "voices"
        if self.remote:
            from huggingface_hub import HfApi

            self.api = HfApi(token=self.token)
            try:
                self.api.create_repo(LIBRARY_REPO, repo_type="dataset", private=True, exist_ok=True)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"[library] offline: {self.error}", flush=True)
        else:
            self.local_dir.mkdir(parents=True, exist_ok=True)

    @property
    def where(self) -> str:
        if self.remote:
            return f"Saved to the dataset `{LIBRARY_REPO}`."
        if not ON_SPACE:
            return f"Saved in `{self.local_dir}`. Set `HF_TOKEN` to use the dataset `{LIBRARY_REPO}` instead."
        return "No `HF_TOKEN` secret, so voices are kept on this Space's disk and vanish on restart."

    def _check(self):
        """Every read and write goes through here, so direct API calls are covered too."""
        if not is_owner():
            raise gr.Error("The Library is only for this Space's owner. Sign in on the Library tab.")
        if self.error:
            raise gr.Error(f"Library is offline ({self.error}). Check the HF_TOKEN secret has write access.")

    def list(self):
        self._check()
        metas = []
        if self.remote:
            from huggingface_hub import hf_hub_download

            files = self.api.list_repo_files(LIBRARY_REPO, repo_type="dataset")
            for f in files:
                if f.startswith("voices/") and f.endswith("/meta.json"):
                    p = hf_hub_download(LIBRARY_REPO, f, repo_type="dataset", token=self.token)
                    metas.append(json.loads(Path(p).read_text()))
        else:
            for p in self.local_dir.glob("voices/*/meta.json"):
                metas.append(json.loads(p.read_text()))
        return sorted(metas, key=lambda m: m["name"].lower())

    def exists(self, slug):
        return any(m["slug"] == slug for m in self.list())

    def save(self, name, wav_path, transcript, source, description=""):
        self._check()
        slug = slugify(name)
        if not slug:
            raise gr.Error("Give the voice a name (letters or numbers).")
        if self.exists(slug):
            raise gr.Error(f"A voice called '{name}' already exists. Pick another name or delete it first.")
        dur = librosa.get_duration(path=wav_path)
        meta = {
            "name": name.strip(), "slug": slug, "source": source, "transcript": transcript.strip(),
            "description": (description or "").strip(), "duration": round(dur, 1),
            "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        if self.remote:
            from huggingface_hub import CommitOperationAdd

            self.api.create_commit(
                LIBRARY_REPO, repo_type="dataset", commit_message=f"Add voice: {meta['name']}",
                operations=[
                    CommitOperationAdd(f"voices/{slug}/ref.wav", wav_path),
                    CommitOperationAdd(f"voices/{slug}/meta.json", json.dumps(meta, indent=2).encode()),
                ],
            )
        else:
            d = self.local_dir / "voices" / slug
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(wav_path, d / "ref.wav")
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def get(self, slug):
        """Returns (local wav path, meta)."""
        self._check()
        if self.remote:
            from huggingface_hub import hf_hub_download

            wav = hf_hub_download(LIBRARY_REPO, f"voices/{slug}/ref.wav", repo_type="dataset", token=self.token)
            meta = hf_hub_download(LIBRARY_REPO, f"voices/{slug}/meta.json", repo_type="dataset", token=self.token)
            return wav, json.loads(Path(meta).read_text())
        d = self.local_dir / "voices" / slug
        return str(d / "ref.wav"), json.loads((d / "meta.json").read_text())

    def delete(self, slug):
        self._check()
        if self.remote:
            self.api.delete_folder(f"voices/{slug}", repo_id=LIBRARY_REPO, repo_type="dataset",
                                   commit_message=f"Delete voice: {slug}")
        else:
            shutil.rmtree(self.local_dir / "voices" / slug, ignore_errors=True)


LIBRARY = VoiceLibrary()
