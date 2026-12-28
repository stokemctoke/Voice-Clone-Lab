"""Voice models that run in audio.cpp (https://github.com/0xShug0/audio.cpp), a separate program without Python.

Each model gets its own audiocpp_server, on a port that only this computer can reach. Stopping the server is what
frees the GPU memory. `setup_local.sh` builds the program. Only for your own or a rented machine, never the Space.
"""

import atexit
import io
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import downloads

START_SECONDS = 15 * 60  # loading 25 GB from a slow disk takes a while
SPEAK_SECONDS = 60 * 60
_local = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy


def find_program():
    """The audiocpp_server to run: AUDIOCPP_SERVER, the one setup_local.sh built, or one on the PATH."""
    if chosen := os.environ.get("AUDIOCPP_SERVER"):
        return chosen if Path(chosen).is_file() else None
    built = sorted((Path(__file__).parent / "audio.cpp" / "build").glob("*/bin/audiocpp_server"))
    return str(built[0]) if built else shutil.which("audiocpp_server")


class Server:
    """One running audiocpp_server with one model."""

    def __init__(self, family, model_path, backend, session_options):
        program = find_program()
        if not program:
            raise RuntimeError("audio.cpp isn't installed. Run setup_local.sh, or set AUDIOCPP_SERVER to your audiocpp_server.")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.folder = Path(tempfile.mkdtemp(prefix="audiocpp-"))
        config = {
            "host": "127.0.0.1", "port": port, "backend": backend, "threads": min(os.cpu_count() or 4, 8),
            "lazy_load": False,
            "models": [{"id": "voice", "family": family, "path": str(model_path), "task": "tts", "mode": "offline",
                        "session_options": session_options}],
        }
        (self.folder / "server.json").write_text(json.dumps(config))
        self.log = self.folder / "server.log"
        with self.log.open("wb") as log:
            self.process = subprocess.Popen([program, "--config", str(self.folder / "server.json"), "--no-ui"],
                                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        atexit.register(self.stop)
        try:
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise

    def _wait_until_ready(self):
        deadline = time.monotonic() + START_SECONDS
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"audio.cpp stopped while loading the model. {self.last_words()}")
            try:
                with _local.open(self.url + "/health", timeout=5):
                    return
            except OSError:
                time.sleep(0.3)
        raise RuntimeError(f"audio.cpp took too long to load the model. {self.last_words()}")

    def last_words(self):
        try:
            return self.log.read_text(errors="replace").strip()[-600:]
        except OSError:
            return ""

    def running(self):
        return self.process.poll() is None

    def speak(self, request):
        """Returns (samples, sample rate)."""
        import soundfile as sf

        body = json.dumps({"model": "voice", **request}).encode()
        post = urllib.request.Request(self.url + "/v1/audio/speech", body, {"Content-Type": "application/json"})
        try:
            with _local.open(post, timeout=SPEAK_SECONDS) as reply:
                return sf.read(io.BytesIO(reply.read()), dtype="float32")
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            try:
                text = json.loads(text)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            raise RuntimeError(text) from None
        except OSError as error:
            if self.running():
                raise
            raise RuntimeError(f"audio.cpp stopped, perhaps out of memory. {self.last_words()}") from error

    def stop(self):
        atexit.unregister(self.stop)
        if self.running():
            self.process.terminate()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        shutil.rmtree(self.folder, ignore_errors=True)


class AudioCpp:
    """What the models below have in common. A voice prompt is the part of the request that describes the voice."""

    only_weights = True  # their repos hold many versions, so only take the one that is used
    uses_transcript = True
    transcript_optional = True
    can_mix = False
    reads_directions = False
    temperature = None  # not a setting that this model has, or not one that means the same
    extra = {}  # sent with every request
    server = None

    def session_options(self, total_gb):
        return {}

    def load(self, device="cuda", total_gb=0):
        path = downloads.path_of(self.repo, self.weights[0], self.revision)
        self.server = Server(self.family, path, device, self.session_options(total_gb))

    def unload(self):
        if self.server:
            self.server.stop()
        self.server = None

    @property
    def loaded(self):
        return bool(self.server and self.server.running())

    def prompt(self, ref_path, ref_text, xvec_only):
        voice = {"voice_ref": str(Path(ref_path).resolve())}
        if ref_text and not (xvec_only and self.transcript_optional):
            voice["reference_text"] = ref_text
        return voice

    def mix_prompt(self, path_a, path_b, w):
        raise RuntimeError(f"{self.name} can't mix voices.")

    def speak(self, text, prompt, seed, temperature):
        request = {"input": text, "seed": int(seed), **self.extra, **prompt}
        if self.temperature is not None:
            request["temperature"] = float(temperature)
        return self.server.speak(request)


class VoxCPM2(AudioCpp):
    name = "VoxCPM2"
    family = "voxcpm2"
    repo = "audio-cpp/audio.cpp-gguf"
    revision = "b0cc520b36ebcf0434a97184224a670677379895"
    weights = ("VoxCPM2-GGUF/voxcpm2-bf16.gguf",)
    licence = "Apache-2.0"
    size_gb = 4.8
    vram_gb = 9
    sample_rate = 48000
    summary = ("48 kHz sound. Copies the clip itself, using its transcript. Ignores the temperature setting. "
               "Takes vary, so try a few seeds.")


class Ming(AudioCpp):
    name = "Ming 3.0 TTS 0.5B"
    family = "ming3_tts"
    repo = "audio-cpp/Ming-3.0-TTS-0.5B-GGUF"
    revision = "2eb8d37c7f10672e69c8aa33091baa04c461b66c"
    weights = ("ming-3.0-tts-0.5b-bf16.gguf",)
    licence = "MIT"
    size_gb = 3.0
    vram_gb = 6
    sample_rate = 44100
    can_mix = True
    reads_directions = True
    extra = {"language": "en"}
    summary = ("Small, with 44.1 kHz sound. Can act out `[Laughter]`, `[Sigh]`, `[Breathing]`, `[Cough]` and `[Uhm]` in the script. "
               "Ignores the temperature setting.")

    def mix_prompt(self, path_a, path_b, w):
        """audio.cpp only hands over a voice's fingerprint while it speaks, so have each voice say a word."""
        from safetensors.torch import load_file, save_file

        from engines import blend_embeddings

        fingerprints = []
        for ref in (path_a, path_b):
            file = Path(tempfile.gettempdir()) / f"ming-{uuid.uuid4().hex[:10]}.safetensors"
            try:
                self.speak("Hello.", {**self.prompt(ref, None, True), "options": {"export_speaker_embedding_file": str(file)}}, 0, None)
                fingerprints.append(load_file(file))
            finally:
                file.unlink(missing_ok=True)
        a, b = fingerprints
        mixed = Path(tempfile.gettempdir()) / f"ming-mix-{uuid.uuid4().hex[:10]}.safetensors"
        save_file({key: blend_embeddings(a[key], b[key], w).contiguous() for key in a}, mixed)
        return {"options": {"speaker_embedding_file": str(mixed)}}


class Drama3(AudioCpp):
    name = "Drama 3 (Q4)"
    family = "fish_drama3"
    repo = "Jmica/Drama-3-GGUF"  # unofficial, from fishaudio/drama-3
    revision = "060acc8e5d9e5d16baf647c775dfe1a1438f5f35"
    weights = ("drama-3-backbone-8bit-experts-Q4_K_S.gguf",)
    licence = "Fish Audio Community"
    size_gb = 24.6
    vram_gb = 28
    sample_rate = 44100
    transcript_optional = False
    reads_directions = True
    temperature = 1.0
    summary = ("The best actor, and by far the biggest. Takes directions like `[sighs]` or `[whispering]` in the script. "
               "Built with Fish Audio: free for commercial use under US$500k yearly revenue, never as a hosted service, "
               "and only clone people who have agreed.")

    def cpu_layers(self, total_gb):
        """How many of the 40 expert layers to keep in ordinary memory, by audio.cpp's own advice per card size."""
        return 0 if total_gb >= 31 else 4 if total_gb >= 23 else 24 if total_gb >= 15 else 40

    def session_options(self, total_gb):
        layers = self.cpu_layers(total_gb)
        options = {"moe_cpu_expert_layers": layers}
        if layers == 40:
            options["moe_cpu_expert_mmap"] = True
        if total_gb:  # an NVIDIA card
            options["fish_drama3.perf_mode"] = "cuda_perf"
        return options
