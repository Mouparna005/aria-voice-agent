"""
Shared basics for the local voice agent:
    - loads the settings from D:\\Agent_AI\\.env (every other module reads them with os.getenv)
    - the temp_audio folder the ear uses for a moment while transcribing
    - detect_language(): Bengali / Hindi / English from the letters of a sentence
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

AUDIO_TEMP_DIR = BASE_DIR / "temp_audio"
AUDIO_TEMP_DIR.mkdir(exist_ok=True, parents=True)


def detect_language(text: str, default: str = "en-IN") -> str:
    """'bn-IN' for Bengali letters, 'hi-IN' for Devanagari, 'en-IN' for Latin letters, else default."""
    for char in text or "":
        code = ord(char)
        if 0x0980 <= code <= 0x09FF:
            return "bn-IN"
        if 0x0900 <= code <= 0x097F:
            return "hi-IN"
    if any(c.isalpha() for c in text or ""):
        return "en-IN"
    return default
