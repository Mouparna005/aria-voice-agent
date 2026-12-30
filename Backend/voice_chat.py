"""
Live voice chat with the agent.

Hands-free by default: just speak. Recording starts when you start talking and stops
by itself when you pause. No keys to press.

    python voice_chat.py --ws              hands-free, through the WebSocket server
    python voice_chat.py --ws --push       old style: press ENTER to start and stop
    python voice_chat.py --mic-test        shows your microphone level for a few seconds
    python voice_chat.py --ws --silence 1.2    wait longer before deciding you have finished

How a conversation goes:
    1. The agent greets you and asks you to choose a language: say "Bengali", "Hindi" or "English"
       (in any language). You have 8 seconds to start answering; it asks twice.
    2. From then on it replies in that language. Speak another language, or ask ("speak in English"),
       and it switches straight away.
    3. If it cannot answer, it asks you to say it in other words. After two unanswered questions in
       a row it forwards the call to the support team.

Say "bye" / "বিদায়" / "अलविदा" or press Ctrl+C to end the session.
"""

import os
import sys
import io
import json
import time
import queue
import base64
import asyncio
from collections import deque
from typing import Optional, Union

# Configure UTF-8 encoding for Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000  # 16 kHz for speech-to-text
DEFAULT_WS_URI = "ws://127.0.0.1:8765/ws/voice-agent"

# Words that end the session when they are the whole utterance
# Sent to the pipeline when the caller did not answer the hand-off offer
SILENCE_TOKEN = "__silence__"

GOODBYE_WORDS = {"bye", "bye bye", "goodbye", "good bye", "exit", "quit", "stop",
                 "বিদায়", "বাই", "টাটা", "अलविदा", "बाय"}


class SpeechSegmenter:
    """
    Decides when someone has started and finished speaking, from microphone loudness.

    - It keeps measuring the room's background noise while waiting, so the trigger level
      adapts to a quiet office or a noisy one.
    - A short stretch of audio from just before the trigger is kept, so the first syllable is not lost.
    - Recording ends after `silence_sec` of quiet. Very short noises (a click, a cough) are ignored.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, block_sec: float = 0.03, silence_sec: float = 0.9,
                 pre_roll_sec: float = 0.3, min_speech_sec: float = 0.3, max_sec: float = 20.0,
                 min_threshold: float = 0.01, noise_factor: float = 3.0, fixed_threshold: Optional[float] = None):
        self.sample_rate = sample_rate
        self.block_sec = block_sec
        self.block_size = int(sample_rate * block_sec)
        self.silence_sec = silence_sec
        self.min_speech_sec = min_speech_sec
        self.max_sec = max_sec
        self.min_threshold = min_threshold
        self.noise_factor = noise_factor
        self.fixed_threshold = fixed_threshold
        self._pre_roll = deque(maxlen=max(1, int(pre_roll_sec / block_sec)))
        self._noise = deque(maxlen=max(1, int(3.0 / block_sec)))
        self._recent_loud = deque(maxlen=6)
        self._vad_stream = None
        if os.getenv("AGENT_VAD", "on").strip().lower() not in ("off", "0", "false", "no"):
            try:
                from agent.silero_vad import SileroVAD
                self._vad_stream = SileroVAD.get_instance().create_stream(sample_rate=sample_rate)
            except Exception:
                self._vad_stream = None
        try:
            import scipy.signal as signal
            self._sos = signal.butter(2, [80.0, 7500.0], btype='bandpass', fs=sample_rate, output='sos')
            self._zi = signal.sosfilt_zi(self._sos)
        except Exception:
            self._sos = None
            self._zi = None
        self.reset()

    def reset(self):
        self.recording = False
        self._blocks = []
        self._voiced_sec = 0.0
        self._silent_sec = 0.0
        self._recent_loud.clear()
        if self._vad_stream is not None:
            self._vad_stream.reset()
        if self._sos is not None:
            try:
                import scipy.signal as signal
                self._zi = signal.sosfilt_zi(self._sos)
            except Exception:
                pass

    @property
    def threshold(self) -> float:
        if self.fixed_threshold:
            return self.fixed_threshold
        # The quietest moments of the last few seconds are the room's background level,
        # even if someone was already talking during part of that time.
        noise = float(np.percentile(self._noise, 15)) if self._noise else 0.0
        return max(self.min_threshold, noise * self.noise_factor)

    def feed(self, block: np.ndarray) -> Optional[str]:
        """Give it one audio block. Returns 'started', 'finished', 'discarded' or None."""
        if self._sos is not None and len(block):
            try:
                import scipy.signal as signal
                speech_band, self._zi = signal.sosfilt(self._sos, block, zi=self._zi)
                level = float(np.sqrt(np.mean(np.square(speech_band))))
            except Exception:
                level = float(np.sqrt(np.mean(np.square(block)))) if len(block) else 0.0
        else:
            level = float(np.sqrt(np.mean(np.square(block)))) if len(block) else 0.0
        threshold = self.threshold
        vad_speech = None
        if self._vad_stream is not None and len(block):
            try:
                probs = self._vad_stream.process_chunk(block)
                if probs:
                    vad_speech = any(p >= 0.45 for p in probs)
            except Exception:
                vad_speech = None

        if not self.recording:
            self._noise.append(level)
            self._pre_roll.append(block)
            if len(self._noise) < 8:             # first quarter second: only measure the room
                return None
            loud = vad_speech if vad_speech is not None else (level >= threshold)
            self._recent_loud.append(loud)
            if sum(self._recent_loud) >= 4:      # about 0.12 s of sound within the last 0.18 s
                self.recording = True
                self._blocks = list(self._pre_roll)
                self._voiced_sec = 4 * self.block_sec
                self._silent_sec = 0.0
                return "started"
            return None

        self._blocks.append(block)
        is_voiced = vad_speech if vad_speech is not None else (level >= threshold * 0.6)
        if is_voiced:
            self._voiced_sec += self.block_sec
            self._silent_sec = 0.0
        else:
            self._silent_sec += self.block_sec

        too_long = len(self._blocks) * self.block_sec >= self.max_sec
        if self._silent_sec >= self.silence_sec or too_long:
            if self._voiced_sec >= self.min_speech_sec:
                return "finished"
            self.reset()
            self._pre_roll.clear()
            return "discarded"
        return None

    def audio(self) -> np.ndarray:
        """The recorded speech, with most of the trailing silence removed."""
        if not self._blocks:
            return np.zeros(0, dtype=np.float32)
        keep_tail = int(0.25 / self.block_sec)
        silent_blocks = int(self._silent_sec / self.block_sec)
        drop = max(0, silent_blocks - keep_tail)
        blocks = self._blocks[:len(self._blocks) - drop] if drop else self._blocks
        return np.concatenate(blocks).astype(np.float32)


class LiveVoiceAgent:
    def __init__(self, language_code: str = "auto", speaker: str = "piper", stream_mode: bool = True,
                 ws_url: Optional[str] = None, hands_free: bool = True, silence_sec: float = 0.9,
                 threshold: Optional[float] = None):
        self.language_code = language_code
        self.speaker = speaker
        self.stream_mode = stream_mode
        self.ws_url = ws_url
        self.hands_free = hands_free
        self.silence_sec = silence_sec
        self.threshold = threshold
        self.last_transcript = ""
        self.call_action = None      # what the pipeline asked the phone side to do after the last turn
        self.chosen_language = None

        if self.ws_url:
            print(f"🔌 Voice agent in WebSocket mode (server: {self.ws_url})")
        else:
            print("⚡ Starting the voice pipeline in this window ...")
            from agent.realtime_pipeline import RealtimeVoicePipeline
            self.stream_pipeline = RealtimeVoicePipeline(auto_load_llm=True)
            print("✅ Ready!\n")

    # ---------------------------------------------------------------- recording
    @staticmethod
    def _to_wav_bytes(audio_data: np.ndarray) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, audio_data, SAMPLE_RATE, format='WAV', subtype='PCM_16')
        buf.seek(0)
        return buf.read()

    def record_hands_free(self, wait_sec: Optional[float] = None) -> bytes:
        """
        Listens until you speak, records, and stops by itself when you pause.
        With wait_sec, gives up and returns b"" if nobody starts speaking within that time.
        """
        segmenter = SpeechSegmenter(silence_sec=self.silence_sec, fixed_threshold=self.threshold)
        blocks: "queue.Queue[np.ndarray]" = queue.Queue()

        def callback(indata, frames, time_info, status):
            blocks.put(indata[:, 0].copy())

        if wait_sec:
            print(f"🎤 Listening for your answer ({wait_sec:g} seconds)...")
        else:
            print("🎤 Listening... just speak.")
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                            blocksize=segmenter.block_size, callback=callback):
            skip_until = time.time() + 0.25   # ignore the tail of the agent's own voice from the speakers
            deadline = skip_until + wait_sec if wait_sec else None
            while True:
                try:
                    block = blocks.get(timeout=0.2)
                except queue.Empty:
                    block = None
                if deadline and not segmenter.recording and time.time() >= deadline:
                    print("🔇 No answer.\n")
                    return b""
                if block is None or time.time() < skip_until:
                    continue
                event = segmenter.feed(block)
                if event == "started":
                    print("🔴 Hearing you...")
                elif event == "discarded":
                    print("   (that was too short to be speech, still listening)")
                elif event == "finished":
                    break

        audio_data = segmenter.audio()
        print(f"⏹️ Got it ({len(audio_data) / SAMPLE_RATE:.1f}s). Processing...\n")
        return self._to_wav_bytes(audio_data)

    def record_push_to_talk(self) -> bytes:
        """Press ENTER to start recording, and ENTER again to stop."""
        input("🎤 Press [ENTER] to START recording your voice...")
        print("🔴 RECORDING... Speak now! (Press [ENTER] when finished)")
        recording = []

        def callback(indata, frames, time_info, status):
            recording.append(indata.copy())

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', callback=callback):
            input()
        print("⏹️ Recording stopped. Thinking...\n")
        if not recording:
            print("⚠️ No audio captured.")
            return b""
        return self._to_wav_bytes(np.concatenate(recording, axis=0))

    def record_microphone(self, wait_sec: Optional[float] = None) -> bytes:
        if self.hands_free:
            return self.record_hands_free(wait_sec=wait_sec)
        return self.record_push_to_talk()

    def play_audio(self, audio_source: Union[str, bytes]):
        """Plays synthesized audio through the speakers and waits until it has finished."""
        try:
            if isinstance(audio_source, bytes):
                data, fs = sf.read(io.BytesIO(audio_source), dtype='float32')
            else:
                data, fs = sf.read(audio_source, dtype='float32')
            sd.play(data, fs)
            sd.wait()
        except Exception as e:
            print(f"⚠️ Audio playback error: {e}")

    # -------------------------------------------------------------------- turns
    def _show_event(self, data: dict) -> bool:
        """Prints one pipeline event. Returns True when the turn is over."""
        kind = data.get("type")
        if kind == "stt_done":
            self.last_transcript = data.get("transcript") or ""
            details = data.get("ear_details") or {}
            log_lines = details.get("log_lines") or []
            if self.ws_url:
                if log_lines:
                    for line in log_lines:
                        print(line)
                elif details:
                    from datetime import datetime
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    vox = details.get("voxlingua")
                    if vox:
                        vox_str = ", ".join(f"{k}={v:.2f}" for k, v in vox.items())
                        print(f"[{ts}] [Ear] [Step 1: VoxLingua] Sound check: {vox_str}")
                    for lang_code, info in details.get("transcripts", {}).items():
                        dur_str = f" [{info.get('duration_sec')}s]" if "duration_sec" in info else ""
                        print(f"[{ts}] [Ear] [Step 2: {info.get('model')}] ({lang_code}) output: \"{info.get('text')}\" | Word score: {info.get('score', 0):.2f}{dur_str}")
                    print(f"[{ts}] [Ear] [Step 3: Decision] Final selection: {details.get('selected_language')} -> \"{details.get('selected_text')}\"")
            print(f"🗣️ You   : {self.last_transcript or '(silent)'}")
        elif kind == "brain_step":
            if self.ws_url:
                for line in data.get("log_lines", []):
                    print(line)
        elif kind in ("audio_chunk", "sentence_chunk"):
            if self.ws_url and data.get("log_line"):
                print(data["log_line"])
            print(f"🤖 Agent : {data.get('text')}")
            if data.get("audio_base64"):
                self.play_audio(base64.b64decode(data["audio_base64"]))
            elif data.get("audio_bytes"):                 # in-window mode (no --ws): audio in memory
                self.play_audio(data["audio_bytes"])
            elif data.get("audio_filepath") and os.path.exists(data["audio_filepath"]):
                self.play_audio(data["audio_filepath"])
        elif kind == "turn_done":
            self.call_action = data.get("call_action")
            if data.get("language"):
                self.chosen_language = data["language"]
            if self.ws_url and data.get("log_line"):
                print(data["log_line"])
            elif not self.ws_url and not data.get("log_line"):
                source = {"dataset": "stored answer", "brain": "brain", "declined": "not known",
                          "retry": "not known, asked again", "forward": "forwarding",
                          "disconnect": "ending the chat", "ended": "ending the chat", "greeting": "greeting",
                          "language_question": "asked for the language",
                          "language_chosen": "language chosen", "language_switched": "language switched"}.get(
                    data.get("answer_source"), data.get("answer_source") or "")
                print(f"   ({data.get('total_latency_sec')}s, {source})")
            print("-" * 60)
            return True
        elif kind == "error":
            from datetime import datetime
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"[{ts}] [Error] ❌ {data.get('error')}")
            print("-" * 60)
            return True
        return False

    async def run_turn_ws(self, audio_bytes: bytes, text: Optional[str] = None, start: bool = False):
        import websockets
        if start:
            message = {"type": "start_session", "speaker": self.speaker}
        else:
            message = {
                "audio_base64": base64.b64encode(audio_bytes).decode("utf-8") if audio_bytes else None,
                "text": text,
                "language_code": self.language_code,
                "speaker": self.speaker,
            }
        try:
            async with websockets.connect(self.ws_url, ping_interval=None, ping_timeout=None, close_timeout=30, max_size=32 * 1024 * 1024) as ws:
                await ws.send(json.dumps(message))
                while True:
                    if self._show_event(json.loads(await ws.recv())):
                        break
        except Exception as e:
            print(f"❌ Could not reach the server: {e}")
            print("💡 Make sure it is running in another window:  python ws_server.py")
            raise KeyboardInterrupt

    def run_turn_stream(self, audio_bytes: bytes, text: Optional[str] = None):
        for event in self.stream_pipeline.stream_turn(audio_input=audio_bytes or None, text_input=text,
                                                      language_code=self.language_code, speaker=self.speaker):
            self._show_event(event)

    def start_session(self):
        """Greeting and language question, at the start of the conversation."""
        if self.ws_url:
            asyncio.run(self.run_turn_ws(b"", start=True))
        else:
            for event in self.stream_pipeline.start_session(speaker=self.speaker):
                self._show_event(event)

    def run_turn(self):
        self.last_transcript = ""
        # After a question from the agent (which language? / forward the call?) the caller has a few
        # seconds to start answering; silence is sent as SILENCE_TOKEN.
        waiting = self.call_action if (self.call_action or {}).get("action") in ("await_confirmation",
                                                                                 "await_language") else None
        self.call_action = None
        wait_sec = float(waiting.get("timeout_sec") or 3) if waiting and self.hands_free else None

        audio_bytes = self.record_microphone(wait_sec=wait_sec)
        text = None
        if not audio_bytes:
            if not waiting:
                return
            text = SILENCE_TOKEN
        if self.ws_url:
            asyncio.run(self.run_turn_ws(audio_bytes, text))
        else:
            self.run_turn_stream(audio_bytes, text)

    def _handle_call_action(self) -> bool:
        """Carries out what the pipeline decided. Returns True when the session is over."""
        action = (self.call_action or {}).get("action")
        if action == "forward":
            self.forward_call(self.call_action.get("number", ""))
            return True
        if action == "disconnect":
            why = {"silence": "no answer", "no": "caller said no",
                   "caller_request": "you asked to end the chat"}.get(self.call_action.get("reason"), "")
            print(f"📴 Chat ended{' (' + why + ')' if why else ''}.")
            return True
        return False

    @staticmethod
    def forward_call(number: str):
        """
        Hand the caller over to the support team.
        On this laptop there is no phone line, so this only reports the transfer.
        When the agent is connected to a telephone system, put that system's transfer call here.
        """
        # The number is used for the transfer only; it is never shown on screen.
        print("📞 Forwarding the call to the support team.")

    def _said_goodbye(self) -> bool:
        text = self.last_transcript.lower().strip(" .!?।,")
        return text in GOODBYE_WORDS

    def start_loop(self):
        mode = "WebSocket" if self.ws_url else "local streaming"
        talk = "hands-free (just speak)" if self.hands_free else "push-to-talk (ENTER to start and stop)"
        print("=" * 60)
        print(" 🎙️ VOICE CHAT  |  Bengali / Hindi / English")
        print(f" Mode: {mode} | {talk}")
        print(" Say 'bye' or press Ctrl+C to finish.")
        print("=" * 60 + "\n")

        try:
            self.start_session()
        except KeyboardInterrupt:
            print("\n👋 Session ended.")
            return
        print()

        while True:
            try:
                self.run_turn()
                if self._handle_call_action():
                    break
                if self._said_goodbye():
                    print("👋 Session ended.")
                    break
                if not self.hands_free:
                    choice = input("Press [ENTER] for the next turn, or type 'exit' to quit: ").strip()
                    if choice.lower() in ["exit", "quit", "q"]:
                        print("👋 Session ended.")
                        break
                print()
            except KeyboardInterrupt:
                print("\n👋 Session ended.")
                break


def mic_test(seconds: float = 6.0):
    """Shows the microphone level so you can see whether your voice clears the trigger level."""
    segmenter = SpeechSegmenter()
    blocks: "queue.Queue[np.ndarray]" = queue.Queue()
    print(f"Microphone test for {seconds:.0f} seconds: stay quiet for a moment, then speak normally.\n")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', blocksize=segmenter.block_size,
                        callback=lambda indata, frames, t, status: blocks.put(indata[:, 0].copy())):
        end = time.time() + seconds
        peak, shown = 0.0, 0.0
        while time.time() < end:
            block = blocks.get()
            level = float(np.sqrt(np.mean(np.square(block))))
            segmenter.feed(block)
            if segmenter.recording:
                segmenter.reset()
            peak = max(peak, level)
            if time.time() - shown > 0.15:
                shown = time.time()
                bar = "#" * min(50, int(level * 400))
                print(f"\r level {level:.3f}  trigger {segmenter.threshold:.3f}  {bar:<50}", end="", flush=True)
    print(f"\n\nLoudest level: {peak:.3f} | trigger level in this room: {segmenter.threshold:.3f}")
    if peak < segmenter.threshold * 1.5:
        print("Your voice barely reaches the trigger level. Move closer to the microphone or raise its volume in Windows.")
    else:
        print("Your voice is clearly above the trigger level. Hands-free mode should work here.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Voice chat with the agent")
    parser.add_argument("language", nargs="?", default="auto", help="Language code (default 'auto' = detect Bengali/Hindi/English)")
    parser.add_argument("--ws", action="store_true", help="Talk to the running WebSocket server (recommended)")
    parser.add_argument("--ws-url", type=str, default=DEFAULT_WS_URI, help="WebSocket server address")
    parser.add_argument("--push", action="store_true", help="Press ENTER to start and stop, instead of hands-free")
    parser.add_argument("--silence", type=float, default=0.9, help="Seconds of quiet that end your turn (default 0.9)")
    parser.add_argument("--threshold", type=float, default=None, help="Fixed trigger level, if the automatic one misbehaves")
    parser.add_argument("--mic-test", action="store_true", help="Show the microphone level and exit")
    args = parser.parse_args()

    if args.mic_test:
        mic_test()
        sys.exit(0)

    agent = LiveVoiceAgent(
        language_code=args.language,
        stream_mode=True,
        ws_url=args.ws_url if args.ws else None,
        hands_free=not args.push,
        silence_sec=args.silence,
        threshold=args.threshold,
    )
    agent.start_loop()
