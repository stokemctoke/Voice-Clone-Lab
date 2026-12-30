"""Voice Clone Lab library: everyone's saved voices live in their own private Hugging Face dataset.

Who gets which library:
- Anyone signed in with Hugging Face gets `<their username>/voice-clone-lab-library`, a private dataset in
  their own account, created and written with their own sign-in token. The Space only asks for the
  `contribute-repos` permission, so it can create that dataset and use it, and nothing else in their account.
- The Space owner uses the `HF_TOKEN` secret instead, if it is set. That keeps a library made before
  sign-in libraries existed working, since `contribute-repos` only reaches datasets this Space created.
- On your own computer: `HF_TOKEN` gives you your own dataset; with no token, voices go in a folder on disk.

Voice packs (one voice as a small .zip: the reference clip plus meta.json) need no sign-in at all.
"""

import datetime
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import librosa
from gradio.context import LocalContext

# --------------------------------------------------------------------------------------
REPO_NAME = "voice-clone-lab-library"
ON_SPACE = bool(os.environ.get("SPACE_ID"))
OWNER = (os.environ.get("SPACE_AUTHOR_NAME") or "").strip()
OWNER_TOKEN = os.environ.get("HF_TOKEN")
LOCAL_ROOT = Path(tempfile.gettempdir()) / "voice-library"

PACK_SUFFIX = ".voice.zip"
PACK_MAX_BYTES = 25 * 1024 * 1024
PACK_MAX_TRANSCRIPT = 2000


@dataclass(frozen=True)
class Account:
    username: str
    token: str | None  # None = keep voices in a local folder (local runs without HF_TOKEN)

    @property
    def repo(self) -> str:
        return f"{self.username}/{REPO_NAME}"


_LOCAL_USER: dict = {}


def _local_account() -> Account:
    """Running on your own computer: your HF_TOKEN's account, or a plain folder."""
    if not OWNER_TOKEN:
        return Account("local", None)
    if "name" not in _LOCAL_USER:
        from huggingface_hub import whoami

        _LOCAL_USER["name"] = whoami(token=OWNER_TOKEN)["name"]
    return Account(_LOCAL_USER["name"], OWNER_TOKEN)


def current_account() -> Account | None:
    """Who is asking, and which token to use for their library. None if nobody is signed in."""
    if not ON_SPACE:
        return _local_account()
    try:
        request = LocalContext.request.get(None)
        session = getattr(getattr(request, "request", None) or request, "session", None) or {}
        info = session["oauth_info"]
        if (info.get("expires_at") or 0) < time.time():
            return None
        username = info["userinfo"]["preferred_username"]
    except Exception:
        return None
    if OWNER and OWNER_TOKEN and username.lower() == OWNER.lower():
        return Account(username, OWNER_TOKEN)
    token = info.get("access_token")
    return Account(username, token) if token else None


def signed_in() -> bool:
    return current_account() is not None


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:60]


def _explain(exc: Exception, account: Account) -> str:
    """Turn Hub errors into something a person can act on."""
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code in (401, 403):
        return (f"Hugging Face refused access to `{account.repo}`. Sign out and back in on the Library tab. "
                f"If you made a dataset with that name yourself, this Space can't open it (it can only use "
                f"libraries it created), so rename or delete that one first.")
    return f"{type(exc).__name__}: {exc}"


class VoiceLibrary:
    """Each voice is a folder: voices/<slug>/ref.wav (cleaned reference) + meta.json."""

    def __init__(self):
        self._ready: set = set()  # repos already created or confirmed this run

    # ---- plumbing -------------------------------------------------------------------
    def _account(self) -> Account:
        """Every read and write goes through here, so direct API calls are covered too."""
        account = current_account()
        if account is None:
            raise gr.Error("Sign in with Hugging Face on the Library tab to use your own Library.")
        if account.token and account.repo not in self._ready:
            from huggingface_hub import HfApi

            try:
                HfApi(token=account.token).create_repo(account.repo, repo_type="dataset", private=True,
                                                       exist_ok=True)
            except Exception as exc:
                raise gr.Error(f"Library offline. {_explain(exc, account)}")
            self._ready.add(account.repo)
        return account

    @staticmethod
    def _local_dir(account: Account) -> Path:
        d = LOCAL_ROOT / account.username
        d.mkdir(parents=True, exist_ok=True)
        return d

    def where(self) -> str:
        account = current_account()
        if account is None:
            return ""
        if account.token:
            return f"Saved to your private dataset `{account.repo}`."
        return "No `HF_TOKEN`, so voices are kept in a folder on this computer and vanish when it is cleared."

    # ---- voices ---------------------------------------------------------------------
    def list(self):
        account = self._account()
        metas = []
        if account.token:
            from huggingface_hub import HfApi, hf_hub_download

            try:
                files = HfApi(token=account.token).list_repo_files(account.repo, repo_type="dataset")
                for f in files:
                    if f.startswith("voices/") and f.endswith("/meta.json"):
                        p = hf_hub_download(account.repo, f, repo_type="dataset", token=account.token)
                        metas.append(json.loads(Path(p).read_text()))
            except gr.Error:
                raise
            except Exception as exc:
                raise gr.Error(f"Library offline. {_explain(exc, account)}")
        else:
            for p in self._local_dir(account).glob("voices/*/meta.json"):
                metas.append(json.loads(p.read_text()))
        return sorted(metas, key=lambda m: m["name"].lower())

    def exists(self, slug):
        return any(m["slug"] == slug for m in self.list())

    def save(self, name, wav_path, transcript, source, description=""):
        account = self._account()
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
        if account.token:
            from huggingface_hub import CommitOperationAdd, HfApi

            HfApi(token=account.token).create_commit(
                account.repo, repo_type="dataset", commit_message=f"Add voice: {meta['name']}",
                operations=[
                    CommitOperationAdd(f"voices/{slug}/ref.wav", wav_path),
                    CommitOperationAdd(f"voices/{slug}/meta.json", json.dumps(meta, indent=2).encode()),
                ],
            )
        else:
            d = self._local_dir(account) / "voices" / slug
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(wav_path, d / "ref.wav")
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def get(self, slug):
        """Returns (local wav path, meta)."""
        account = self._account()
        if account.token:
            from huggingface_hub import hf_hub_download

            wav = hf_hub_download(account.repo, f"voices/{slug}/ref.wav", repo_type="dataset", token=account.token)
            meta = hf_hub_download(account.repo, f"voices/{slug}/meta.json", repo_type="dataset",
                                   token=account.token)
            return wav, json.loads(Path(meta).read_text())
        d = self._local_dir(account) / "voices" / slug
        return str(d / "ref.wav"), json.loads((d / "meta.json").read_text())

    def delete(self, slug):
        account = self._account()
        if account.token:
            from huggingface_hub import HfApi

            HfApi(token=account.token).delete_folder(f"voices/{slug}", repo_id=account.repo, repo_type="dataset",
                                                     commit_message=f"Delete voice: {slug}")
        else:
            shutil.rmtree(self._local_dir(account) / "voices" / slug, ignore_errors=True)

    # ---- any file (books and narration progress use these) --------------------------
    def put(self, files: dict, message: str):
        """Write several files in one commit. files = {path in the library: local path or bytes}."""
        account = self._account()
        if account.token:
            from huggingface_hub import CommitOperationAdd, HfApi

            HfApi(token=account.token).create_commit(
                account.repo, repo_type="dataset", commit_message=message,
                operations=[CommitOperationAdd(name, data) for name, data in files.items()],
            )
            return
        root = self._local_dir(account)
        for name, data in files.items():
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(data, (bytes, bytearray)):
                dest.write_bytes(data)
            else:
                shutil.copy(data, dest)

    def fetch(self, name: str):
        """Local path of one library file, or None if it isn't there."""
        account = self._account()
        if account.token:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import EntryNotFoundError

            try:
                return hf_hub_download(account.repo, name, repo_type="dataset", token=account.token)
            except EntryNotFoundError:
                return None
        path = self._local_dir(account) / name
        return str(path) if path.is_file() else None

    def files(self, prefix: str):
        """Paths of every library file under a folder."""
        account = self._account()
        if account.token:
            from huggingface_hub import HfApi

            return [f for f in HfApi(token=account.token).list_repo_files(account.repo, repo_type="dataset")
                    if f.startswith(prefix)]
        root = self._local_dir(account)
        return [str(p.relative_to(root)) for p in (root / prefix).rglob("*") if p.is_file()] \
            if (root / prefix).exists() else []

    def remove(self, folder: str, message: str):
        account = self._account()
        if account.token:
            from huggingface_hub import HfApi

            HfApi(token=account.token).delete_folder(folder, repo_id=account.repo, repo_type="dataset",
                                                     commit_message=message)
        else:
            shutil.rmtree(self._local_dir(account) / folder, ignore_errors=True)


LIBRARY = VoiceLibrary()


# --------------------------------------------------------------------------------------
# Voice packs: one voice in a small zip, no sign-in needed
# --------------------------------------------------------------------------------------
def make_pack(wav_path, name, transcript, source="clone", description="") -> str:
    """Zip a reference clip and its transcript. Returns the path of the .voice.zip."""
    name = (name or "").strip() or "My voice"
    slug = slugify(name) or "voice"
    meta = {
        "name": name, "slug": slug, "source": source, "transcript": (transcript or "").strip(),
        "description": (description or "").strip(), "duration": round(librosa.get_duration(path=wav_path), 1),
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "format": "voice-clone-lab/1",
    }
    out_dir = Path(tempfile.gettempdir()) / f"pack-{uuid.uuid4().hex[:10]}"
    out_dir.mkdir(parents=True)
    out = out_dir / f"{slug}{PACK_SUFFIX}"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(wav_path, "ref.wav")
        z.writestr("meta.json", json.dumps(meta, indent=2))
    return str(out)


def read_pack(zip_path):
    """Open a voice pack safely. Returns (wav path, meta). Only ref.wav and meta.json are read."""
    if not zip_path:
        raise gr.Error("Pick a voice pack file first.")
    if os.path.getsize(zip_path) > PACK_MAX_BYTES:
        raise gr.Error("That file is too big to be a voice pack.")
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = set(z.namelist())
            if not {"ref.wav", "meta.json"} <= names:
                raise gr.Error("That zip isn't a Voice Clone Lab voice pack (it needs ref.wav and meta.json).")
            if sum(i.file_size for i in z.infolist() if i.filename in ("ref.wav", "meta.json")) > PACK_MAX_BYTES * 2:
                raise gr.Error("That voice pack is too big.")
            meta = json.loads(z.read("meta.json").decode("utf-8"))
            wav_bytes = z.read("ref.wav")
    except zipfile.BadZipFile:
        raise gr.Error("That file isn't a valid zip.")
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise gr.Error("The voice pack's meta.json is damaged.")
    if not isinstance(meta, dict):
        raise gr.Error("The voice pack's meta.json is damaged.")
    transcript = str(meta.get("transcript") or "").strip()[:PACK_MAX_TRANSCRIPT]
    name = str(meta.get("name") or "Imported voice").strip()[:60]
    try:
        librosa.load(io.BytesIO(wav_bytes), sr=None, mono=True, duration=1.0)
    except Exception:
        raise gr.Error("The voice pack's audio couldn't be read.")
    out = Path(tempfile.gettempdir()) / f"pack-{uuid.uuid4().hex[:10]}.wav"
    out.write_bytes(wav_bytes)
    clean = {"name": name, "transcript": transcript, "source": str(meta.get("source") or "pack")[:20],
             "description": str(meta.get("description") or "")[:500]}
    return str(out), clean
