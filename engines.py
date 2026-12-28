"""The voice models, behind one small interface, so that every tab can use whichever one is picked.

To add a model: write a class like the ones below, or in audiocpp.py, and list it in ENGINES. app.py needs no changes.

On the Space every model is loaded at the start and stays. Anywhere else a model is downloaded and loaded when it is
first used, and the ones used longest ago make way when the GPU runs out of room. `using` takes care of both.
"""

import gc
import os
from contextlib import contextmanager
from html import escape
from threading import RLock

import torch

import downloads

DRY_RUN = os.environ.get("VOICE_LAB_DRY_RUN") == "1"  # UI work without weights or GPU
ON_SPACE = bool(os.environ.get("SPACE_ID"))
DEVICE = os.environ.get("VOICE_LAB_DEVICE", "cuda")  # "cpu" works too, for testing. It is very slow.


def blend_embeddings(ea, eb, w):
    """Blend the two directions evenly (so neither voice dominates just by having a bigger vector),
    then give the result the in-between length, so a 50/50 mix isn't flatter than either voice."""
    fa, fb = ea.float(), eb.float()
    na, nb = fa.norm().clamp_min(1e-6), fb.norm().clamp_min(1e-6)
    mixed = (1 - w) * fa / na + w * fb / nb
    target = (1 - w) * na + w * nb
    mixed = mixed * (target / mixed.norm().clamp_min(1e-6))
    return mixed.to(dtype=ea.dtype, device=ea.device)


class TorchModel:
    """What the models that run in this program have in common."""

    revision = None
    only_weights = False
    transcript_optional = True
    can_mix = True
    reads_directions = False
    model = None

    @property
    def loaded(self):
        return self.model is not None

    def unload(self):
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Qwen(TorchModel):
    name = "Qwen3-TTS 1.7B"
    repo = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    weights = ("speech_tokenizer/model.safetensors", "model.safetensors")
    licence = "Apache-2.0"
    size_gb = 4.5
    vram_gb = 8
    sample_rate = 24000
    temperature = 0.9
    uses_transcript = True
    summary = "Copies the clip itself, using its transcript, so accent and delivery carry over best."

    def load(self, device="cuda", total_gb=0):
        from huggingface_hub import snapshot_download
        from qwen_tts import Qwen3TTSModel

        self.model = Qwen3TTSModel.from_pretrained(
            snapshot_download(self.repo), device_map=device, dtype=torch.bfloat16, attn_implementation="sdpa",
        )

    def prompt(self, ref_path, ref_text, xvec_only):
        """What the model needs to know about a voice. Make it once and reuse it for every line."""
        return self.model.create_voice_clone_prompt(
            ref_audio=ref_path, ref_text=None if xvec_only else ref_text, x_vector_only_mode=bool(xvec_only),
        )[0]

    def mix_prompt(self, path_a, path_b, w):
        from qwen_tts import VoiceClonePromptItem

        a, b = self.model.create_voice_clone_prompt(ref_audio=[path_a, path_b], x_vector_only_mode=True)
        return VoiceClonePromptItem(
            ref_code=None, ref_spk_embedding=blend_embeddings(a.ref_spk_embedding, b.ref_spk_embedding, w),
            x_vector_only_mode=True, icl_mode=False, ref_text=None,
        )

    def speak(self, text, prompt, seed, temperature):
        """Returns (samples, sample rate). The caller has already seeded torch, which is what Qwen uses."""
        wavs, sr = self.model.generate_voice_clone(
            text=text, language="English", voice_clone_prompt=[prompt], temperature=temperature, max_new_tokens=2048,
        )
        return wavs[0], int(sr)


class ZonosMini(TorchModel):
    name = "ZONOS3-Mini"
    repo = "Zyphra/ZONOS3-Mini-hf"
    # This repo brings its own Python code, so it stays on a version that has been read and tested.
    revision = "e39d30df560125d9c434acd5cb0e83e4c2d64e0d"
    weights = ("model.safetensors",)
    licence = "Apache-2.0"
    size_gb = 2.4
    vram_gb = 4
    sample_rate = 44100
    temperature = 0.75
    uses_transcript = False
    summary = "Small and quick, with 44.1 kHz sound. Works from a voice fingerprint, so tone carries over better than accent."
    language = "en_gb"  # only decides how numbers, dates and money are read out
    max_frames = 15 * 165  # 15 a second, so about as long as Qwen's limit

    def load(self, device="cuda", total_gb=0):
        from huggingface_hub import snapshot_download
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            snapshot_download(self.repo, revision=self.revision), trust_remote_code=True, dtype=torch.bfloat16,
        ).eval().to(device)
        # Builds the number and date rules now. Otherwise every new GPU worker would spend quota on it.
        self.model.normalize_text("Ready in 5 minutes.", language=self.language)

    def prompt(self, ref_path, ref_text=None, xvec_only=True):
        import soundfile as sf

        wav, sr = sf.read(ref_path, dtype="float32", always_2d=True)
        return self.model.embed_speaker(wav.T, sr)

    def mix_prompt(self, path_a, path_b, w):
        return blend_embeddings(self.prompt(path_a), self.prompt(path_b), w)

    def speak(self, text, prompt, seed, temperature):
        out = self.model.generate(
            text, language=self.language, speaker_embedding=prompt, seed=seed, temperature=temperature,
            max_new_frames=self.max_frames,
        )
        return out.waveform.numpy(), int(out.sampling_rate)


class Designer(TorchModel):
    name = "Qwen3-TTS VoiceDesign"
    repo = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    weights = Qwen.weights
    licence = "Apache-2.0"
    size_gb = 4.5
    vram_gb = 8
    summary = "Invents the voices on the Design tab."

    load = Qwen.load

    def design(self, text, description, temperature):
        wavs, sr = self.model.generate_voice_design(
            text=text, instruct=description, language="English", temperature=temperature, max_new_tokens=2048,
        )
        return wavs[0], int(sr)


class Whisper(TorchModel):
    name = "Whisper large-v3-turbo"
    repo = "openai/whisper-large-v3-turbo"
    weights = ("model.safetensors",)
    licence = "MIT"
    size_gb = 1.6
    vram_gb = 3
    summary = "Writes the transcript of your clip."

    def load(self, device="cuda", total_gb=0):
        from transformers import pipeline

        self.model = pipeline("automatic-speech-recognition", model=self.repo, device=device,
                              torch_dtype=torch.float16 if device != "cpu" else torch.float32)

    def transcribe(self, audio):
        """`audio` is 16 kHz mono."""
        result = self.model({"raw": audio, "sampling_rate": 16000},
                            generate_kwargs={"language": "english", "task": "transcribe"})
        return (result.get("text") or "").strip()


ENGINES = {"qwen": Qwen(), "zonos3-mini": ZonosMini()}
DEFAULT_ENGINE = "qwen"
if not ON_SPACE:
    from audiocpp import Drama3, Ming, VoxCPM2

    # Not for the Space: ZeroGPU can't run a separate program, and Drama 3's licence forbids hosting it for others.
    ENGINES |= {"voxcpm2": VoxCPM2(), "ming3": Ming(), "drama3": Drama3()}

DESIGNER, WHISPER = Designer(), Whisper()
MODELS = {**ENGINES, "design": DESIGNER, "whisper": WHISPER}

_gpu = RLock()  # one job at a time, so that nothing is unloaded while it is speaking
_recent = []  # loaded models, the one used longest ago first


def load_all():
    """For the Space, where ZeroGPU wants everything loaded before the page opens."""
    for model in MODELS.values():
        model.load()


@contextmanager
def using(model):
    """Have a model downloaded, loaded and to yourself. On the Space it always is, and ZeroGPU does the queueing."""
    if ON_SPACE or DRY_RUN:
        yield model
        return
    downloads.fetch(model)  # before waiting for the GPU, so that others can work during a long download
    with _gpu:
        if not model.loaded:
            with downloads.working(f"Loading {model.name}"):
                total = make_room(model)
                model.load(DEVICE, total)
        if model in _recent:
            _recent.remove(model)
        _recent.append(model)
        yield model


def make_room(model):
    """Unload models until this one fits. Returns the size of the GPU in GiB, or 0 without one."""
    if DEVICE == "cpu":
        needed, free, total = model.vram_gb, lambda: 0, 0  # keep only one
    elif not torch.cuda.is_available():
        raise RuntimeError("PyTorch can't find an NVIDIA GPU. If there is one, its driver may be too old.")
    else:
        total = torch.cuda.mem_get_info()[1] / 2**30
        needed = min(model.vram_gb, total * 0.9)  # the big one adapts to the card
        free = lambda: torch.cuda.mem_get_info()[0] / 2**30
    while _recent and free() < needed:
        _recent.pop(0).unload()
    return total


def delete(model):
    with _gpu:
        if model in _recent:
            _recent.remove(model)
        model.unload()
        downloads.remove(model)


def get_engine(key):
    if key not in ENGINES:
        raise ValueError(f"Unknown model {key!r}. Use one of: {', '.join(ENGINES)}.")
    return ENGINES[key]


def needs_transcript(key, xvec_only):
    engine = get_engine(key)
    return engine.uses_transcript and not (xvec_only and engine.transcript_optional)


def model_html(model):
    """One model in the Models panel."""
    if ON_SPACE or model.loaded:
        state = "Loaded"
    else:
        state = "Downloaded" if downloads.is_here(model) else "Not downloaded"
    what = escape(model.summary).replace("`", "")
    return (
        f'<div class="model"><a class="name" href="https://huggingface.co/{model.repo}" target="_blank">{escape(model.name)}</a>'
        f'<div class="state">{model.size_gb:.1f} GB · {escape(model.licence)} · {state}</div><div class="state">{what}</div></div>'
    )
