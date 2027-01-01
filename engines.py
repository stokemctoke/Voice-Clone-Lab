"""The voice models, behind one small interface, so that every tab can use whichever one is picked.

To add a model: write a class like the two below and list it in ENGINES. app.py needs no changes.
"""

import os
from html import escape

import torch

DRY_RUN = os.environ.get("VOICE_LAB_DRY_RUN") == "1"  # UI work without weights or GPU

DESIGN_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
WHISPER_ID = "openai/whisper-large-v3-turbo"
TRANSLATOR_ID = "Qwen/Qwen3-4B-Instruct-2507"

# The languages Qwen3-TTS can speak (Translate tab targets).
SPOKEN_LANGUAGES = ["English", "Chinese", "Japanese", "Korean", "German", "French", "Russian", "Portuguese",
                    "Spanish", "Italian"]


def blend_embeddings(ea, eb, w):
    """Blend the two directions evenly (so neither voice dominates just by having a bigger vector),
    then give the result the in-between length, so a 50/50 mix isn't flatter than either voice."""
    fa, fb = ea.float(), eb.float()
    na, nb = fa.norm().clamp_min(1e-6), fb.norm().clamp_min(1e-6)
    mixed = (1 - w) * fa / na + w * fb / nb
    target = (1 - w) * na + w * nb
    mixed = mixed * (target / mixed.norm().clamp_min(1e-6))
    return mixed.to(dtype=ea.dtype, device=ea.device)


class Qwen:
    name = "Qwen3-TTS 1.7B"
    repo = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    licence = "Apache-2.0"
    size_gb = 4.5
    sample_rate = 24000
    temperature = 0.9
    uses_transcript = True
    summary = "Copies the clip itself, using its transcript, so accent and delivery carry over best."

    def load(self):
        from huggingface_hub import snapshot_download
        from qwen_tts import Qwen3TTSModel

        self.model = Qwen3TTSModel.from_pretrained(
            snapshot_download(self.repo), device_map="cuda", dtype=torch.bfloat16, attn_implementation="sdpa",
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

    def speak(self, text, prompt, seed, temperature, language="English", max_seconds=None):
        """Returns (samples, sample rate). The caller has already seeded torch, which is what Qwen uses.
        max_seconds stops a take that runs on past the text (12 tokens a second)."""
        tokens = 2048 if not max_seconds else int(min(2048, max(96, max_seconds * 12)))
        wavs, sr = self.model.generate_voice_clone(
            text=text, language=language, voice_clone_prompt=[prompt], temperature=temperature, max_new_tokens=tokens,
        )
        return wavs[0], int(sr)


class ZonosMini:
    name = "ZONOS3-Mini"
    repo = "Zyphra/ZONOS3-Mini-hf"
    # This repo brings its own Python code, so it stays on a version that has been read and tested.
    revision = "e39d30df560125d9c434acd5cb0e83e4c2d64e0d"
    licence = "Apache-2.0"
    size_gb = 2.4
    sample_rate = 44100
    temperature = 0.75
    uses_transcript = False
    summary = "Small and quick, with 44.1 kHz sound. Works from a voice fingerprint, so tone carries over better than accent."
    language = "en_gb"  # only decides how numbers, dates and money are read out
    max_frames = 15 * 165  # 15 a second, so about as long as Qwen's limit

    def load(self, device="cuda"):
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

    def speak(self, text, prompt, seed, temperature, language="English", max_seconds=None):  # English only
        frames = self.max_frames if not max_seconds else int(min(self.max_frames, max(120, max_seconds * 15)))
        out = self.model.generate(
            text, language=self.language, speaker_embedding=prompt, seed=seed, temperature=temperature,
            max_new_frames=frames,
        )
        return out.waveform.numpy(), int(out.sampling_rate)


ENGINES = {"qwen": Qwen(), "zonos3-mini": ZonosMini()}
DEFAULT_ENGINE = "qwen"

# The other models the Space loads: (name, repo, licence, GB, what it does)
HELPERS = [
    ("Qwen3-TTS VoiceDesign", DESIGN_ID, "Apache-2.0", 4.5, "Invents the voices on the Design tab."),
    ("Whisper large-v3-turbo", WHISPER_ID, "MIT", 1.6, "Writes the transcript of your clip."),
    ("Qwen3-4B-Instruct-2507", TRANSLATOR_ID, "Apache-2.0", 8.0, "Translates text on the Translate tab."),
]


def get_engine(key):
    if key not in ENGINES:
        raise ValueError(f"Unknown model {key!r}. Use one of: {', '.join(ENGINES)}.")
    return ENGINES[key]


def needs_transcript(key, xvec_only):
    return get_engine(key).uses_transcript and not xvec_only


def models_html():
    """The list in the Models panel."""
    rows = [(e.name, e.repo, e.licence, e.size_gb, e.summary) for e in ENGINES.values()] + HELPERS
    return "".join(
        f'<div class="model"><a class="name" href="https://huggingface.co/{repo}" target="_blank">{escape(name)}</a>'
        f'<div class="state">{size:.1f} GB · {escape(licence)} · Loaded</div><div class="state">{escape(what)}</div></div>'
        for name, repo, licence, size, what in rows
    )
