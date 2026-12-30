"""
Local voice agent (Bengali / Hindi / English), fully on this machine.

Entry points:
    ws_server.py   -> agent.realtime_pipeline.RealtimeVoicePipeline
    voice_chat.py  -> talks to ws_server.py over WebSocket
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from . import config  # noqa: E402,F401  loads .env before any module reads its settings
