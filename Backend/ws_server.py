"""
WebSocket Real-Time Voice Agent Server (FastAPI + WebSockets):
Receives streaming audio or text -> Yields real-time sentence audio chunks over WebSocket.

    python ws_server.py

Everything runs on this machine (ear, search, brain, voice); settings are in .env.

Messages from the client (JSON):
    {"type": "start_session"}                      new conversation: greeting (+ language question if on)
    {"audio_base64": "...", "text": null, .
    ..}     one turn of speech
    {"text": "..."}                                one turn of text ("__silence__" = no answer)
"""

import sys
import json
import os
import base64
import queue
import threading
import asyncio
from typing import Optional, Any
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# Configure UTF-8 encoding for Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from agent.server_logger import setup_server_logging
from agent.realtime_pipeline import RealtimeVoicePipeline

_log_path = setup_server_logging()
if _log_path:
    print(f"📝 Server logging enabled -> {_log_path}")

# Global streaming pipeline (created once; the local ear alone needs about 2.7 GB of RAM).
# Each WebSocket connection talks through pipeline.new_session(): its own conversation, shared models.
pipeline = RealtimeVoicePipeline(auto_load_llm=False)


@asynccontextmanager
async def lifespan(_app):
    print("⚡ Loading the brain and the speech models ...")
    pipeline.brain.brain.load_model()
    pipeline.preload_speech()
    print("✅ WebSocket Server is ready!")
    yield


app = FastAPI(title="Real-Time Voice Agent WebSocket Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
@app.get("/ws/voice-agent/api/health")
async def api_health():
    """Health check endpoint expected by the Next.js frontend VoiceAssistant component."""
    port = int(os.getenv("PORT", "8765"))
    return {
        "status": "ok",
        "available": True,
        "ws_server_running": True,
        "ws_url": f"ws://127.0.0.1:{port}/ws/voice-agent",
        "service": "Real-Time Voice Agent & Knowledge Base Server"
    }

DEFAULT_REDIRECT_RULES = [
    {"target": "xpath://strong[normalize-space()='Augmenting Teams to Accelerate Growth']", "tab": "professional-services"},
    {"target": "xpath://h1[normalize-space()='Our World Class Services']", "tab": "home"},
    {"target": "xpath://h2[normalize-space()='Mission']", "tab": "about"},
    {"target": "xpath://h2[normalize-space()='Corporate Strategy']", "tab": "about"},
    {"target": "xpath://h2[normalize-space()='Portfolio That Speaks!']", "tab": "home"},    
    {"target": "xpath://p[contains(text(),'To be a world-class provider of IT services and IT')]", "tab": "about"},
    {"target": "xpath://h2[normalize-space()='About Us']", "tab": "home"},
    {"target": "xpath://h2[normalize-space()='Why Choose Us']", "tab": "home"},
    {"target": "xpath://a[@href='/casestudy?id=kolkata-municipal-corporation-kmc']", "tab": "industries"},
    {"target": "xpath://h2[normalize-space()='Portfolio That Speaks!']", "tab": "home"},
    {"target": "xpath://div[@class='col']//li[1]//a[1]//img[1]", "tab": "home"},
    {"target": "xpath://h2[normalize-space()='Latest Blogs']", "tab": "home"},
    {"target": "xpath:(//div[@class='pageTitle'])[1]", "tab": "va-iq"},
    {"target": "xpath://button[normalize-space()='Cloud Consulting']", "tab": "projects"},
    {"target": "xpath://h3[contains(normalize-space(), 'IoT Smart Metering')]/..//button[contains(normalize-space(), 'View Case Details')]", "tab": "cases"},
    {"target": "xpath://div[@class='mx-auto my-2 my-lg-0 navbar-nav navbar-nav-scroll']//a[@class='nav-link'][normalize-space()='Case Studies']", "tab": "cases"},
    {"target": "/casestudy", "tab": "cases"},
    {"target": "/blogs", "tab": "blogs"},
    {"target": "/services", "tab": "services"},
    {"target": "/services/digital-transformation", "tab": "digital-transformation"},
    {"target": "/services/application-development", "tab": "application-development"},
    {"target": "/services/application-maintenance", "tab": "application-maintenance"},
    {"target": "/services/analytics-and-ai", "tab": "analytics-and-ai"},
    {"target": "/services/cloud-and-devops-services", "tab": "cloud-and-devops-services"},
    {"target": "/services/cybersecurity-services", "tab": "cybersecurity-services"},
    {"target": "/services/ui-ux", "tab": "ui-ux"},
    {"target": "/services/professional-services", "tab": "professional-services"},
    {"target": "/", "tab": "home"},
    {"target": "/about", "tab": "about"},
    {"target": "/contact", "tab": "contact"},
    {"target": "/skills", "tab": "skills"},
    {"target": "/industries", "tab": "industries"},
    {"target": "/industries/healthcare-and-wellness", "tab": "healthcare-and-wellness"},
    {"target": "/industries/e-business", "tab": "e-business"},
    {"target": "/industries/media-and-entertainment", "tab": "media-and-entertainment"},
    {"target": "/industries/banking-insurance-and-finance", "tab": "banking-insurance-and-finance"},
    {"target": "/industries/government", "tab": "government"},
    {"target": "/industries/manufacturing", "tab": "manufacturing"},
    {"target": "/career", "tab": "career"},
    {"target": "action:add_employee", "tab": "employees"},
    {"target": "action:cases", "tab": "cases"},
    {"target": "action:careers", "tab": "career"},
    {"target": "action:industries", "tab": "industries"},
    {"target": "/casestudy/va-iq", "tab": "va-iq"},
    {"target": "/casestudy/lender1", "tab": "lender1"},
    {"target": "/casestudy/lender2", "tab": "lender2"},
    {"target": "/casestudy/analytical-reporting-ntpc", "tab": "analytical-reporting-ntpc"},
    {"target": "/casestudy/healthcare-visualization-tool", "tab": "healthcare-visualization-tool"},
    {"target": "/casestudy/kyc-tata-metallics-pipe-ai", "tab": "kyc-tata-metallics-pipe-ai"},
    {"target": "/casestudy/car-parking-application-lambert", "tab": "car-parking-application-lambert"},
    {"target": "/casestudy/aris-raftar-loan-management", "tab": "aris-raftar-loan-management"},
    {"target": "/casestudy/see-me-live-migration", "tab": "see-me-live-migration"},
    {"target": "/casestudy/payment-gateway-netherlands", "tab": "payment-gateway-netherlands"},
    {"target": "/casestudy/letter-guarantee-generation", "tab": "letter-guarantee-generation"},
    {"target": "/casestudy/reserve-bank-african-nation", "tab": "reserve-bank-african-nation"},
    {"target": "/casestudy/tsl-famd-esells", "tab": "tsl-famd-esells"},
    {"target": "/casestudy/royal-civil-service-commission-bhutan", "tab": "royal-civil-service-commission-bhutan"},
    {"target": "/casestudy/etsc-lmc-software", "tab": "etsc-lmc-software"},
    {"target": "/casestudy/stationdigital-musicvideo-streaming", "tab": "stationdigital-musicvideo-streaming"},
    {"target": "/casestudy/insurance-company-app", "tab": "insurance-company-app"},
    {"target": "/casestudy/development-live-streaming", "tab": "development-live-streaming"},
    {"target": "/casestudy/part-pricing-application", "tab": "part-pricing-application"},
    {"target": "/casestudy/senco-gold-appliation", "tab": "senco-gold-appliation"},
    {"target": "/casestudy/mobile-money-wallet", "tab": "mobile-money-wallet"},
    {"target": "/casestudy/gym-management-system", "tab": "gym-management-system"},
    {"target": "/casestudy/alcohol-delivery-pincon-spirit", "tab": "alcohol-delivery-pincon-spirit"},
    {"target": "/casestudy/tracking-material-movement", "tab": "tracking-material-movement"},
    {"target": "/casestudy/kolkata-municipal-corporation-kmc", "tab": "kolkata-municipal-corporation-kmc"},
    {"target": "/casestudy/development-ecommerce-hhec", "tab": "development-ecommerce-hhec"},
    {"target": "/casestudy/development-corporate-portal-wipro", "tab": "development-corporate-portal-wipro"},
    {"target": "/casestudy/everlasting-testament-social", "tab": "everlasting-testament-social"},
    {"target": "/casestudy/ecommerce-craiglist-usa", "tab": "ecommerce-craiglist-usa"},
    {"target": "/casestudy/pc-chandra-jewelers-showrooms", "tab": "pc-chandra-jewelers-showrooms"},
    {"target": "/casestudy/luvo-yoga-meditation", "tab": "luvo-yoga-meditation"},
    {"target": "/casestudy/teacher-educators-hong-kong", "tab": "teacher-educators-hong-kong"},
    {"target": "/casestudy/food-ordering-usa", "tab": "food-ordering-usa"},
    {"target": "/casestudy/automation-guarding-system", "tab": "automation-guarding-system"},
    {"target": "/casestudy/management-engagement-mjunction", "tab": "management-engagement-mjunction"},
    {"target": "/casestudy/abp-ananda-portal", "tab": "abp-ananda-portal"},
    {"target": "/casestudy/bhel-application", "tab": "bhel-application"},
    {"target": "/casestudy/portolo-clinical-trial-portal", "tab": "portolo-clinical-trial-portal"},
    {"target": "/casestudy/suttarbanga-sambad", "tab": "suttarbanga-sambad"},
    {"target": "/casestudy/kolkata-municipal-corporation-dms", "tab": "kolkata-municipal-corporation-dms"},
    {"target": "/casestudy/optimized-production-planning", "tab": "optimized-production-planning"},
    {"target": "/casestudy/bmc-car-parking", "tab": "bmc-car-parking"},
    {"target": "/casestudy/airline-saas-solution", "tab": "airline-saas-solution"}
]

@app.get("/api/redirect-rules")
@app.get("/ws/voice-agent/api/redirect-rules")
async def redirect_rules():
    return DEFAULT_REDIRECT_RULES


async def handle_turn_stream(
    websocket: WebSocket,
    ws_send_lock: asyncio.Lock,
    session: RealtimeVoicePipeline,
    payload: dict,
    turn_id: Any,
    cancel_event: threading.Event,
    prev_cancel_event: Optional[threading.Event] = None,
    prev_turn_task: Optional[asyncio.Task] = None
):
    event_queue = queue.Queue()

    text_input = payload.get("text")
    audio_b64 = payload.get("audio_base64")
    language_code = payload.get("language_code")
    speaker = payload.get("speaker")
    audio_bytes = base64.b64decode(audio_b64) if audio_b64 else None

    def worker():
        try:
            if payload.get("type") == "start_session":
                print("🆕 New conversation started by the client.")
                stream_gen = session.start_session(speaker=speaker, cancel_event=cancel_event)
            else:
                stream_gen = session.stream_turn(
                    audio_input=audio_bytes,
                    text_input=text_input,
                    language_code=language_code,
                    speaker=speaker,
                    cancel_event=cancel_event,
                )
            for ev in stream_gen:
                if cancel_event.is_set():
                    break
                event_queue.put(ev)
        except Exception as ex:
            if not cancel_event.is_set():
                event_queue.put({"type": "error", "error": str(ex)})
        finally:
            event_queue.put(None)

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    seen_turn_logs = set()

    async def safe_send(msg_dict: dict):
        if cancel_event.is_set():
            return
        async with ws_send_lock:
            try:
                await websocket.send_text(json.dumps(msg_dict))
            except (WebSocketDisconnect, RuntimeError):
                pass

    try:
        while not cancel_event.is_set():
            try:
                event = event_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue

            if event is None or cancel_event.is_set():
                break

            async def send_log(line_str):
                if line_str and line_str not in seen_turn_logs and not cancel_event.is_set():
                    seen_turn_logs.add(line_str)
                    await safe_send({
                        "type": "log",
                        "line": line_str,
                        "turn_id": turn_id
                    })

            if event["type"] == "log":
                await send_log(event.get("line"))

            elif event["type"] == "stt_done":
                # Check if genuine speech was confirmed during a barge-in check
                transcript = (event.get("transcript") or "").strip()
                ear_details = event.get("ear_details", {})
                selected_lang = event.get("detected_language")
                word_score = 0.0
                if selected_lang and "transcripts" in ear_details:
                    word_score = ear_details["transcripts"].get(selected_lang, {}).get("score", 0.0)

                INTENTIONAL_INTERRUPT_WORDS = {
                    "stop", "wait", "cancel", "pause", "quiet", "shut", "no", "yes", "aria", "beas",
                    "থামো", "থামুন", "শোনো", "শুনুন", "দাঁড়াও", "দাঁড়ান", "না", "হ্যাঁ", "আরিয়া",
                    "रुको", "रुकिए", "सुनो", "सुनिए", "चुप", "नहीं", "हाँ", "आरिया"
                }
                words = [w.lower().strip(".,!?\"'") for w in transcript.split() if w.strip(".,!?\"'")]
                has_interrupt_word = any(w in INTENTIONAL_INTERRUPT_WORDS for w in words)
                is_confident_speech = bool(transcript and (word_score >= 2.5 or len(words) >= 2 or has_interrupt_word))

                # Broadcast confirmation status so frontend knows whether to discard or resume paused audio
                event["is_barge_in_confirmed"] = is_confident_speech

                if is_confident_speech:
                    if prev_cancel_event is not None:
                        prev_cancel_event.set()
                    if prev_turn_task is not None and not prev_turn_task.done():
                        prev_turn_task.cancel()

                for el in event.get("ear_details", {}).get("log_lines", []):
                    await send_log(el)
                event["turn_id"] = turn_id
                await safe_send(event)

            elif event["type"] == "brain_step":
                for bl in event.get("log_lines", []):
                    await send_log(bl)
                event["turn_id"] = turn_id
                await safe_send(event)

            elif event["type"] == "sentence_chunk":
                raw_audio = event.get("audio_bytes")
                b64_out = base64.b64encode(raw_audio).decode("utf-8") if raw_audio else None

                if event.get("log_line"):
                    await send_log(event["log_line"])

                chunk_msg = {
                    "type": "audio_chunk",
                    "turn_id": turn_id,
                    "chunk_index": event["chunk_index"],
                    "text": event["text"],
                    "audio_base64": b64_out,
                    "speaker": event["speaker"],
                    "language": event["language_code"],
                    "tts_latency": event.get("tts_latency_sec"),
                    "log_line": event.get("log_line"),
                }
                await safe_send(chunk_msg)

            elif event["type"] == "turn_done":
                if event.get("log_line"):
                    await send_log(event["log_line"])
                event["turn_id"] = turn_id
                await safe_send(event)

            elif event["type"] in ("knowledge_retrieved", "redirect", "error"):
                event["turn_id"] = turn_id
                await safe_send(event)

    except asyncio.CancelledError:
        cancel_event.set()
    except WebSocketDisconnect:
        cancel_event.set()
        raise
    except Exception as e:
        if not cancel_event.is_set():
            print(f"❌ Error during turn streaming: {e}")
    finally:
        cancel_event.set()


@app.websocket("/ws/voice-agent")
async def websocket_voice_agent(websocket: WebSocket):
    await websocket.accept()
    print("🔌 Client connected to Voice WebSocket.")
    # This caller's own conversation (history, language, hand-off, upsell); the models are shared.
    session = pipeline.new_session()

    current_turn_task: Optional[asyncio.Task] = None
    current_cancel_event: Optional[threading.Event] = None
    ws_send_lock = asyncio.Lock()
    turn_counter: int = 0

    try:
        while True:
            message_data = await websocket.receive_text()
            payload = json.loads(message_data)
            msg_type = payload.get("type")

            # Check incoming turn payload
            text_input = payload.get("text")
            audio_b64 = payload.get("audio_base64")
            audio_bytes = base64.b64decode(audio_b64) if audio_b64 else None

            # Handle explicit interruption signal from client (manual stop)
            if msg_type in ("interrupt", "stop", "cancel"):
                client_turn_id = payload.get("turn_id", turn_counter)
                print(f"🛑 [Interruption] Client interrupted turn {client_turn_id}")
                if current_cancel_event is not None:
                    current_cancel_event.set()
                if current_turn_task is not None and not current_turn_task.done():
                    current_turn_task.cancel()
                current_turn_task = None
                current_cancel_event = None
                async with ws_send_lock:
                    try:
                        await websocket.send_text(json.dumps({
                            "type": "interrupted",
                            "turn_id": client_turn_id
                        }))
                    except (WebSocketDisconnect, RuntimeError):
                        pass
                continue

            # Check if this incoming audio is a barge-in speech verification check
            is_barge_in_check = bool(payload.get("barge_in_check"))
            prev_cancel_event = None
            prev_turn_task = None

            # Audio that arrives while an answer is still being prepared (the mic hears a cough, a click
            # or background talk while the brain thinks) is checked like a barge-in: the running answer
            # is cancelled only once real speech is confirmed, never by noise.
            turn_running = current_turn_task is not None and not current_turn_task.done()
            if not is_barge_in_check and turn_running and audio_b64 and not text_input:
                is_barge_in_check = True
                print("[Barge-in] New audio while an answer is running: it is checked first, the answer continues unless it is speech")

            if is_barge_in_check:
                # Keep previous turn alive in background; only cancel it if genuine speech is confirmed
                prev_cancel_event = current_cancel_event
                prev_turn_task = current_turn_task
            else:
                # Definite new turn (e.g. text input or idle mic utterance): cancel previous turn immediately
                if current_cancel_event is not None:
                    current_cancel_event.set()
                if current_turn_task is not None and not current_turn_task.done():
                    current_turn_task.cancel()

            turn_counter += 1
            client_turn_id = payload.get("turn_id", turn_counter)
            cancel_event = threading.Event()
            current_cancel_event = cancel_event

            current_turn_task = asyncio.create_task(
                handle_turn_stream(
                    websocket=websocket,
                    ws_send_lock=ws_send_lock,
                    session=session,
                    payload=payload,
                    turn_id=client_turn_id,
                    cancel_event=cancel_event,
                    prev_cancel_event=prev_cancel_event,
                    prev_turn_task=prev_turn_task
                )
            )

    except WebSocketDisconnect:
        print("🔌 Client disconnected.")
        if current_cancel_event is not None:
            current_cancel_event.set()
        if current_turn_task is not None and not current_turn_task.done():
            current_turn_task.cancel()
    except Exception as e:
        import traceback
        print(f"❌ WebSocket error: {e}")
        traceback.print_exc()
        if current_cancel_event is not None:
            current_cancel_event.set()
        if current_turn_task is not None and not current_turn_task.done():
            current_turn_task.cancel()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8765"))
    host = os.getenv("HOST", "0.0.0.0")
    if host in ("localhost", "127.0.0.1"):
        host = "0.0.0.0"
    print(f"🚀 Starting Real-Time Voice Agent server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False)

