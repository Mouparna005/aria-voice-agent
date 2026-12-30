"""
Rule-based Prosody Controller for Piper TTS.

Maps conversational intent and sentence punctuation to Piper's SynthesisConfig
parameters (length_scale, noise_scale, noise_w_scale, volume) and cleans
punctuation spacing for natural phrasing.
"""
import os
import re
from dataclasses import dataclass
from typing import Optional

from .local_speech import PIPER_LENGTH_SCALE


PROSODY_ENABLED = os.getenv("AGENT_PROSODY", "on").strip().lower() not in ("off", "0", "false", "no")

_PROFILES = {
    "greeting":    {"rate": 0.97, "noise_scale": 0.72, "noise_w_scale": 0.85, "volume": 1.00},
    "question":    {"rate": 0.97, "noise_scale": 0.72, "noise_w_scale": 0.85, "volume": 1.00},
    "upsell":      {"rate": 0.98, "noise_scale": 0.70, "noise_w_scale": 0.84, "volume": 1.00},
    "excited":     {"rate": 0.98, "noise_scale": 0.74, "noise_w_scale": 0.86, "volume": 1.00},
    "calm":        {"rate": 1.04, "noise_scale": 0.58, "noise_w_scale": 0.72, "volume": 0.96},
    "long_answer": {"rate": 1.02, "noise_scale": 0.64, "noise_w_scale": 0.78, "volume": 1.00},
    "answer":      {"rate": 1.00, "noise_scale": 0.667, "noise_w_scale": 0.80, "volume": 1.00},
}

_CALM_INTENTS = {"goodbye", "ended", "handoff", "retry", "apology", "declined", "calm"}


@dataclass(frozen=True)
class ProsodyConfig:
    length_scale: float
    noise_scale: Optional[float] = None
    noise_w_scale: Optional[float] = None
    volume: float = 1.0
    profile: str = "neutral"

    def cache_tag(self) -> str:
        ns = "none" if self.noise_scale is None else f"{self.noise_scale:.3f}"
        nws = "none" if self.noise_w_scale is None else f"{self.noise_w_scale:.3f}"
        return f"{self.length_scale:.3f}:{ns}:{nws}:{self.volume:.2f}"


class ProsodyController:
    """Chooses Piper prosody parameters per spoken chunk based on intent and punctuation."""

    def __init__(self, enabled: bool = PROSODY_ENABLED, base_length_scale: float = PIPER_LENGTH_SCALE):
        self.enabled = enabled
        self.base_length_scale = float(base_length_scale)

    def prepare_text(self, text: str) -> str:
        """Normalizes whitespace around punctuation for cleaner Piper pauses."""
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        cleaned = re.sub(r"\s+([,.;:!?।])", r"\1", cleaned)
        return cleaned

    def resolve(self, text: str, lang: str = "en-IN", intent: str = "answer") -> ProsodyConfig:
        if not self.enabled:
            return ProsodyConfig(length_scale=self.base_length_scale, profile="neutral")

        norm_intent = (intent or "answer").strip().lower()
        stripped = (text or "").strip()

        if norm_intent in _CALM_INTENTS:
            profile = "calm"
        elif stripped.endswith("?"):
            profile = "question"
        elif norm_intent in ("greeting", "upsell"):
            profile = norm_intent
        elif stripped.endswith("!"):
            profile = "excited"
        elif len(stripped) >= 120:
            profile = "long_answer"
        else:
            profile = "answer"

        cfg = _PROFILES[profile]
        return ProsodyConfig(
            length_scale=round(self.base_length_scale * cfg["rate"], 3),
            noise_scale=cfg["noise_scale"],
            noise_w_scale=cfg["noise_w_scale"],
            volume=cfg["volume"],
            profile=profile,
        )

