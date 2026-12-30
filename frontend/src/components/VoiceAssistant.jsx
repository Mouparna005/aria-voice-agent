"use client";

import React, { useState, useEffect, useRef } from 'react';
import { Mic, MicOff, X, Minus } from 'lucide-react';
import { useRouter } from 'next/navigation';

// Downsample Float32Array audio buffer
function downsampleBuffer(buffer, sampleRate, outSampleRate = 16000) {
    if (outSampleRate === sampleRate) return buffer;
    const ratio = sampleRate / outSampleRate;
    const newLength = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLength);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < result.length) {
        const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
        let accum = 0, count = 0;
        for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
            accum += buffer[i];
            count++;
        }
        result[offsetResult] = count > 0 ? accum / count : buffer[offsetBuffer];
        offsetResult++;
        offsetBuffer = nextOffsetBuffer;
    }
    return result;
}

// Encode Float32Array to 16-bit Mono WAV Blob
function encodeWAV(samples, sampleRate = 16000) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    function writeString(view, offset, string) {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    }

    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); /* PCM */
    view.setUint16(22, 1, true); /* Mono */
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);

    for (let i = 0, offset = 44; i < samples.length; i++, offset += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }

    return new Blob([view], { type: 'audio/wav' });
}

function getNormalizedWsUrl(rawUrl) {
    // Priority 1: Environment variable if configured
    if (process.env.NEXT_PUBLIC_VOICE_AGENT_WS_URL) {
        return process.env.NEXT_PUBLIC_VOICE_AGENT_WS_URL;
    }

    // Priority 2: Custom backend URL provided via props (excluding legacy hardcoded values)
    if (rawUrl && !rawUrl.includes("192.168.1.12") && !rawUrl.includes("chatbot.beasconsultancy.com")) {
        let norm = rawUrl.replace(/^http:\/\//, "ws://").replace(/^https:\/\//, "wss://");
        if (!norm.includes("/ws/voice-agent")) {
            norm = norm.replace(/\/+$/, "") + "/ws/voice-agent";
        }
        return norm;
    }

    // Priority 3: Dynamic fallback to port 8765 on current browser host
    if (typeof window !== "undefined") {
        const host = window.location.hostname || "127.0.0.1";
        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        return `${proto}//${host}:8765/ws/voice-agent`;
    }

    return "ws://127.0.0.1:8765/ws/voice-agent";
}

export default function VoiceAssistant({ backendUrl, setActiveTab, projects = [], industries = [] }) {
    const router = useRouter();
    const [status, setStatus] = useState("Disconnected"); // Disconnected, Connecting, Connected
    const [isMuted, setIsMuted] = useState(false);
    const [transcripts, setTranscripts] = useState([]); // [{ speaker: 'user'|'ai', text: '' }]
    const [rmsVolume, setRmsVolume] = useState(0);
    const [freqLevels, setFreqLevels] = useState([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const [isOpen, setIsOpen] = useState(false);
    const [isMinimized, setIsMinimized] = useState(false);
    const [isAnimatingFlight, setIsAnimatingFlight] = useState(null); // null, 'open', 'close'
    const [textInput, setTextInput] = useState("");
    const [chatSessionId] = useState(() => 'web_chat_' + Math.random().toString(36).substring(2, 15));
    const [position, setPosition] = useState({ x: 0, y: 0 });
    const [isDragging, setIsDragging] = useState(false);
    const dragRef = useRef({ startX: 0, startY: 0, posX: 0, posY: 0 });
    const lastRedirectRef = useRef({ target: "", timestamp: 0 });
    const textTurnIdsRef = useRef(new Set());
    const [redirectRules, setRedirectRules] = useState([


        { target: "xpath://strong[normalize-space()='Augmenting Teams to Accelerate Growth']", tab: "professional-servicesme"},
        { target: "xpath://h2[normalize-space()='Portfolio That Speaks!']", tab: "home"},
        { target: "xpath://h2[normalize-space()='About Us']", tab: "home"},
        { target: "xpath://h2[normalize-space()='Why Choose Us']", tab: "home"},
        { target: "xpath://h1[normalize-space()='Our World Class Services']", tab: "home" },
        { target: "xpath://h2[normalize-space()='Mission']", tab: "about" },
        { target: "xpath://h2[normalize-space()='Corporate Strategy']", tab: "about" },
        { target: "xpath://p[contains(text(),'To be a world-class provider of IT services and IT')]", tab: "about" },
        { target: "xpath://a[@href='/casestudy?id=kolkata-municipal-corporation-kmc']", tab: "industries" },
        { target: "xpath://h2[normalize-space()='Portfolio That Speaks!']", tab: "home" },
        { target: "xpath://div[@class='col']//li[1]//a[1]//img[1]", tab: "home" },
        { target: "xpath://h2[normalize-space()='Latest Blogs']", tab: "home" },
        { target: "xpath:(//div[@class='pageTitle'])[1]", tab: "va-iq" },
        { target: "xpath://button[normalize-space()='Cloud Consulting']", tab: "projects" },
        { target: "xpath://h3[contains(normalize-space(), 'IoT Smart Metering')]/..//button[contains(normalize-space(), 'View Case Details')]", tab: "cases" },
        { target: "xpath://div[@class='mx-auto my-2 my-lg-0 navbar-nav navbar-nav-scroll']//a[@class='nav-link'][normalize-space()='Case Studies']", tab: "cases" },
        { target: "/casestudy", tab: "cases" },
        { target: "/blogs", tab: "blogs" },
        { target: "/services", tab: "services" },
        { target: "/services/digital-transformation", tab: "digital-transformation" },
        { target: "/services/application-development", tab: "application-development" },
        { target: "/services/application-maintenance", tab: "application-maintenance" },
        { target: "/services/analytics-and-ai", tab: "analytics-and-ai" },
        { target: "/services/cloud-and-devops-services", tab: "cloud-and-devops-services" },
        { target: "/services/cybersecurity-services", tab: "cybersecurity-services" },
        { target: "/services/ui-ux", tab: "ui-ux" },
        { target: "/services/professional-services", tab: "professional-services" },

        { target: "/", tab: "home" },
        { target: "/about", tab: "about" },
        { target: "/contact", tab: "contact" },
        { target: "/skills", tab: "skills" },
        { target: "/industries", tab: "industries" },
        { target: "/industries/healthcare-and-wellness", tab: "healthcare-and-wellness" },
        { target: "/industries/e-business", tab: "e-business" },
        { target: "/industries/media-and-entertainment", tab: "media-and-entertainment" },
        { target: "/industries/banking-insurance-and-finance", tab: "banking-insurance-and-finance" },
        { target: "/industries/government", tab: "government" },
        { target: "/industries/manufacturing", tab: "manufacturing" },

        { target: "/career", tab: "career" },
        { target: "action:add_employee", tab: "employees" },
        { target: "action:", tab: "employees" },
        { target: "action:cases", tab: "cases" },
        { target: "action:careers", tab: "career" },
        { target: "action:industries", tab: "industries" },

        { target: "/casestudy/va-iq", tab: "va-iq" },
        { target: "/casestudy/lender1", tab: "lender1" },
        { target: "/casestudy/lender2", tab: "lender2" },
        { target: "/casestudy/analytical-reporting-ntpc", tab: "analytical-reporting-ntpc" },
        { target: "/casestudy/healthcare-visualization-tool", tab: "healthcare-visualization-tool" },
        { target: "/casestudy/kyc-tata-metallics-pipe-ai", tab: "kyc-tata-metallics-pipe-ai" },
        { target: "/casestudy/car-parking-application-lambert", tab: "car-parking-application-lambert" },
        { target: "/casestudy/aris-raftar-loan-management", tab: "aris-raftar-loan-management" },
        { target: "/casestudy/see-me-live-migration", tab: "see-me-live-migration" },
        { target: "/casestudy/payment-gateway-netherlands", tab: "payment-gateway-netherlands" },
        { target: "/casestudy/letter-guarantee-generation", tab: "letter-guarantee-generation" },
        // { target: "/casestudy/federal-bank-pwc", tab: "federal-bank-pwc" },
        { target: "/casestudy/reserve-bank-african-nation", tab: "reserve-bank-african-nation" },
        { target: "/casestudy/tsl-famd-esells", tab: "tsl-famd-esells" },
        { target: "/casestudy/royal-civil-service-commission-bhutan", tab: "royal-civil-service-commission-bhutan" },
        { target: "/casestudy/etsc-lmc-software", tab: "etsc-lmc-software" },
        { target: "/casestudy/stationdigital-musicvideo-streaming", tab: "stationdigital-musicvideo-streaming" },
        { target: "/casestudy/insurance-company-app", tab: "insurance-company-app" },
        { target: "/casestudy/development-live-streaming", tab: "development-live-streaming" },
        { target: "/casestudy/part-pricing-application", tab: "part-pricing-application" },
        { target: "/casestudy/senco-gold-appliation", tab: "senco-gold-appliation" },
        { target: "/casestudy/mobile-money-wallet", tab: "mobile-money-wallet" },
        { target: "/casestudy/gym-management-system", tab: "gym-management-system" },
        { target: "/casestudy/alcohol-delivery-pincon-spirit", tab: "alcohol-delivery-pincon-spirit" },
        { target: "/casestudy/tracking-material-movement", tab: "tracking-material-movement" },
        { target: "/casestudy/kolkata-municipal-corporation-kmc", tab: "kolkata-municipal-corporation-kmc" },
        { target: "/casestudy/development-ecommerce-hhec", tab: "development-ecommerce-hhec" },
        { target: "/casestudy/development-corporate-portal-wipro", tab: "development-corporate-portal-wipro" },
        { target: "/casestudy/everlasting-testament-social", tab: "everlasting-testament-social" },
        { target: "/casestudy/ecommerce-craiglist-usa", tab: "ecommerce-craiglist-usa" },
        { target: "/casestudy/pc-chandra-jewelers-showrooms", tab: "pc-chandra-jewelers-showrooms" },
        { target: "/casestudy/luvo-yoga-meditation", tab: "luvo-yoga-meditation" },
        { target: "/casestudy/teacher-educators-hong-kong", tab: "teacher-educators-hong-kong" },
        { target: "/casestudy/food-ordering-usa", tab: "food-ordering-usa" },
        { target: "/casestudy/automation-guarding-system", tab: "automation-guarding-system" },
        { target: "/casestudy/management-engagement-mjunction", tab: "management-engagement-mjunction" },
        { target: "/casestudy/abp-ananda-portal", tab: "abp-ananda-portal" },
        { target: "/casestudy/bhel-application", tab: "bhel-application" },
        { target: "/casestudy/portolo-clinical-trial-portal", tab: "portolo-clinical-trial-portal" },
        { target: "/casestudy/suttarbanga-sambad", tab: "suttarbanga-sambad" },
        { target: "/casestudy/kolkata-municipal-corporation-dms", tab: "kolkata-municipal-corporation-dms" },
        { target: "/casestudy/optimized-production-planning", tab: "optimized-production-planning" },
        { target: "/casestudy/bmc-car-parking", tab: "bmc-car-parking" },
        { target: "/casestudy/airline-saas-solution", tab: "airline-saas-solution" }

    ]);

    useEffect(() => {
        const fetchRedirectRules = async () => {
            try {
                const wsEndpoint = getNormalizedWsUrl(backendUrl);
                const httpUrl = wsEndpoint.replace(/^ws:\/\//, "http://").replace(/^wss:\/\//, "https://").replace(/\/ws\/voice-agent$/, "");
                const res = await fetch(`${httpUrl}/api/redirect-rules`);
                if (res.ok) {
                    const data = await res.json();
                    if (Array.isArray(data) && data.length > 0) {
                        setRedirectRules(data);
                        console.log("Loaded redirect rules from backend:", data);
                    }
                }
            } catch (e) {
                console.warn("Could not fetch redirect rules from backend, using local fallback:", e);
            }
        };
        fetchRedirectRules();
    }, [backendUrl]);

    const handleMouseDown = (e) => {
        if (e.target.closest('button') || e.target.closest('input') || e.target.closest('textarea')) return;
        setIsDragging(true);
        dragRef.current = {
            startX: e.clientX,
            startY: e.clientY,
            posX: position.x,
            posY: position.y
        };
        e.preventDefault();
    };

    useEffect(() => {
        const handleMouseMove = (e) => {
            if (!isDragging) return;
            const dx = e.clientX - dragRef.current.startX;
            const dy = e.clientY - dragRef.current.startY;
            setPosition({
                x: dragRef.current.posX + dx,
                y: dragRef.current.posY + dy
            });
        };

        const handleMouseUp = () => {
            setIsDragging(false);
        };

        if (isDragging) {
            window.addEventListener('mousemove', handleMouseMove);
            window.addEventListener('mouseup', handleMouseUp);
        }

        return () => {
            window.removeEventListener('mousemove', handleMouseMove);
            window.removeEventListener('mouseup', handleMouseUp);
        };
    }, [isDragging]);

    const getPageTextContent = () => {
        try {
            const container = document.querySelector('.page-container') || document.body;
            return container.innerText.replace(/\s+/g, ' ').trim();
        } catch (e) {
            console.error("Failed to capture page content:", e);
            return "No text content visible on the screen or active page.";
        }
    };

    const socketRef = useRef(null);
    const audioCtxRef = useRef(null);
    const micStreamRef = useRef(null);
    const scriptNodeRef = useRef(null);
    const isMutedRef = useRef(false);
    const aiAudioCtxRef = useRef(null);
    const aiAnalyserRef = useRef(null);
    const aiSourceRef = useRef(null);
    const micAnalyserRef = useRef(null);
    const lastFreqUpdateRef = useRef(0);
    const messagesEndRef = useRef(null);

    const audioQueueRef = useRef([]);
    const isPlayingAudioRef = useRef(false);
    const currentAudioRef = useRef(null);
    const currentTurnIdRef = useRef(0);
    const isProcessingRef = useRef(false);
    const statusRef = useRef("Disconnected");
    const resetSpeechRecordingRef = useRef(null);
    const pausedAiPlaybackRef = useRef(null);
    const isBargeInPendingRef = useRef(false);
    const currentSafetyTimerRef = useRef(null);

    const updateStatus = (newStatus) => {
        statusRef.current = newStatus;
        setStatus(newStatus);
    };

    const updateFreqFromAnalyser = (analyser, isAi = false) => {
        if (!analyser) return;
        const now = Date.now();
        if (now - lastFreqUpdateRef.current < 45) return;
        lastFreqUpdateRef.current = now;

        const bufferLength = analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);
        analyser.getByteFrequencyData(dataArray);

        const bands = 12;
        const maxBlocks = 4;
        const levels = [];
        const step = Math.max(1, Math.floor(bufferLength / bands));

        for (let i = 0; i < bands; i++) {
            let sum = 0;
            const start = i * step;
            const end = Math.min(start + step, bufferLength);
            for (let j = start; j < end; j++) {
                sum += dataArray[j];
            }
            const avg = sum / (end - start || 1);
            const norm = avg / 255;
            let blocks = Math.round(norm * maxBlocks * (isAi ? 1.4 : 1.2));
            if (avg > 15 && blocks === 0) blocks = 1;
            levels.push(Math.min(maxBlocks, blocks));
        }
        setFreqLevels(levels);
    };

    const queueAudio = (base64Wav, turnId = null) => {
        if (!base64Wav) return;
        audioQueueRef.current.push({ b64: base64Wav, turnId: turnId || currentTurnIdRef.current });
        if (!isPlayingAudioRef.current) {
            playNextInQueue();
        }
    };

    const playNextInQueue = () => {
        if (audioQueueRef.current.length === 0) {
            isPlayingAudioRef.current = false;
            if (statusRef.current === "Speaking...") {
                updateStatus("Connected");
            }
            return;
        }

        const item = audioQueueRef.current.shift();
        const { b64, turnId } = (typeof item === 'object' && item !== null && 'b64' in item) ? item : { b64: item, turnId: null };

        // If turnId is superseded by a newer turn or interruption, skip immediately
        if (turnId && currentTurnIdRef.current && turnId < currentTurnIdRef.current) {
            playNextInQueue();
            return;
        }

        isPlayingAudioRef.current = true;
        updateStatus("Speaking...");
        const audio = new Audio("data:audio/wav;base64," + b64);
        currentAudioRef.current = audio;

        // Attach Web Audio Analyser to monitor AI output sound frequency
        let animFrameId = null;
        try {
            const AudioCtxClass = window.AudioContext || window.webkitAudioContext;
            if (!aiAudioCtxRef.current || aiAudioCtxRef.current.state === 'closed') {
                aiAudioCtxRef.current = new AudioCtxClass();
            }
            if (aiAudioCtxRef.current && aiAudioCtxRef.current.state === 'suspended') {
                aiAudioCtxRef.current.resume().catch(() => {});
            }
            if (aiAudioCtxRef.current) {
                const aiCtx = aiAudioCtxRef.current;
                const analyser = aiCtx.createAnalyser();
                analyser.fftSize = 64;
                analyser.smoothingTimeConstant = 0.6;
                aiAnalyserRef.current = analyser;

                const source = aiCtx.createMediaElementSource(audio);
                aiSourceRef.current = source;
                source.connect(analyser);
                analyser.connect(aiCtx.destination);

                const pollAiFreq = () => {
                    if (currentAudioRef.current === audio && !audio.ended) {
                        // Keep the loop alive while paused (barge-in pending) so the
                        // equalizer resumes automatically if the AI continues.
                        if (!audio.paused) updateFreqFromAnalyser(analyser, true);
                        animFrameId = requestAnimationFrame(pollAiFreq);
                    }
                };
                animFrameId = requestAnimationFrame(pollAiFreq);
            }
        } catch (e) {
            // Audio node routing fallback; playback still proceeds via standard audio.play()
        }

        // Fallback safety timeout based on byte length so playback never gets stuck.
        // Slack is generous because playback may be paused briefly during a barge-in check.
        const approxDurationSec = Math.max(1, (b64.length * 0.75) / 44100) + 3;
        const safetyTimer = setTimeout(() => {
            if (currentAudioRef.current === audio) {
                currentAudioRef.current = null;
                playNextInQueue();
            }
        }, approxDurationSec * 1000);
        currentSafetyTimerRef.current = safetyTimer;

        const onFinished = () => {
            clearTimeout(safetyTimer);
            if (currentSafetyTimerRef.current === safetyTimer) {
                currentSafetyTimerRef.current = null;
            }
            if (animFrameId) cancelAnimationFrame(animFrameId);
            setFreqLevels([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            if (currentAudioRef.current === audio) {
                currentAudioRef.current = null;
                playNextInQueue();
            }
        };

        audio.onended = onFinished;
        audio.onerror = onFinished;
        audio.play().catch(e => {
            console.warn("Audio autoplay policy error, playing next:", e);
            onFinished();
        });
    };

    const clearAudioQueue = () => {
        if (currentSafetyTimerRef.current) {
            clearTimeout(currentSafetyTimerRef.current);
            currentSafetyTimerRef.current = null;
        }
        if (currentAudioRef.current) {
            try {
                currentAudioRef.current.pause();
                currentAudioRef.current.currentTime = 0;
                currentAudioRef.current.src = "";
            } catch (e) {}
            currentAudioRef.current = null;
        }
        audioQueueRef.current = [];
        isPlayingAudioRef.current = false;
        setFreqLevels([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    };

    const pauseAiForBargeIn = () => {
        isBargeInPendingRef.current = true;
        if (currentSafetyTimerRef.current) {
            clearTimeout(currentSafetyTimerRef.current);
            currentSafetyTimerRef.current = null;
        }
        if (currentAudioRef.current && !currentAudioRef.current.paused) {
            try {
                currentAudioRef.current.pause();
            } catch (e) {}
            pausedAiPlaybackRef.current = {
                audio: currentAudioRef.current,
                turnId: currentTurnIdRef.current
            };
        } else {
            pausedAiPlaybackRef.current = {
                audio: null,
                turnId: currentTurnIdRef.current
            };
        }
        isPlayingAudioRef.current = false;
        updateStatus("Hearing you speak...");
    };

    const resumePausedAiPlayback = () => {
        if (!isBargeInPendingRef.current && !pausedAiPlaybackRef.current) {
            return;
        }
        console.log("▶️ [Barge-In] Non-speech noise detected by Silero VAD: Resuming AI playback seamlessly!");

        const pausedState = pausedAiPlaybackRef.current;
        isBargeInPendingRef.current = false;
        pausedAiPlaybackRef.current = null;

        if (pausedState && pausedState.turnId) {
            currentTurnIdRef.current = pausedState.turnId;
        }

        if (pausedState && pausedState.audio && !pausedState.audio.ended) {
            currentAudioRef.current = pausedState.audio;
            isPlayingAudioRef.current = true;
            updateStatus("Speaking...");

            const remainingSec = Math.max(3, (pausedState.audio.duration || 8) - (pausedState.audio.currentTime || 0) + 4);
            currentSafetyTimerRef.current = setTimeout(() => {
                if (currentAudioRef.current === pausedState.audio) {
                    currentAudioRef.current = null;
                    playNextInQueue();
                }
            }, remainingSec * 1000);

            pausedState.audio.play().catch(err => {
                console.warn("Could not resume audio:", err);
                playNextInQueue();
            });
        } else if (audioQueueRef.current.length > 0) {
            isPlayingAudioRef.current = true;
            playNextInQueue();
        } else {
            isPlayingAudioRef.current = false;
            if (statusRef.current === "Hearing you speak...") {
                updateStatus("Connected");
            }
        }
    };

    const discardPausedAiPlayback = () => {
        isBargeInPendingRef.current = false;
        pausedAiPlaybackRef.current = null;
        clearAudioQueue();
    };

    const interruptAssistant = (newStatus = "Connected") => {
        isBargeInPendingRef.current = false;
        pausedAiPlaybackRef.current = null;
        const wasActive = isPlayingAudioRef.current || isProcessingRef.current || statusRef.current === "Speaking..." || statusRef.current === "Thinking...";
        if (!wasActive && statusRef.current === "Disconnected") {
            return false;
        }

        console.log("🛑 [VoiceAssistant] Interruption triggered! Status transition:", statusRef.current, "->", newStatus);

        // 1. Immediately kill local audio playback and discard pending chunks
        clearAudioQueue();

        // 2. Invalidate turn ID so any in-flight packets from the aborted turn are ignored
        const abortedTurnId = currentTurnIdRef.current;
        currentTurnIdRef.current = Date.now();
        isPlayingAudioRef.current = false;
        isProcessingRef.current = false;

        // 3. Reset microphone buffers if not interrupting via voice barge-in
        if (resetSpeechRecordingRef.current && newStatus !== "Hearing you speak...") {
            resetSpeechRecordingRef.current();
        }

        // 4. Send interrupt control frame to server over WebSocket
        if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
            try {
                socketRef.current.send(JSON.stringify({
                    type: "interrupt",
                    turn_id: abortedTurnId
                }));
            } catch (err) {
                console.warn("Could not send interrupt signal over WebSocket:", err);
            }
        }

        // 5. Mark active AI transcript item as completed/interrupted
        setTranscripts(prev => {
            const last = prev[prev.length - 1];
            if (last && last.speaker === 'ai' && last.turnActive) {
                return [...prev.slice(0, -1), { ...last, turnActive: false }];
            }
            return prev;
        });

        // 6. Update status
        updateStatus(newStatus);
        return true;
    };

    // Synchronize ref with state for callbacks and update microphone tracks
    useEffect(() => {
        isMutedRef.current = isMuted;
        if (micStreamRef.current) {
            micStreamRef.current.getAudioTracks().forEach(track => {
                track.enabled = !isMuted;
            });
        }
    }, [isMuted]);

    // Auto-scroll transcripts to bottom
    useEffect(() => {
        if (messagesEndRef.current) {
            messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
        }
    }, [transcripts]);

    // Handle session cleanup on unmount
    useEffect(() => {
        return () => {
            cleanupSession();
        };
    }, []);

    const handleRedirect = (rawTarget) => {
        if (!rawTarget) return;
        let redirectTarget = String(rawTarget).trim();
        if (!redirectTarget) return;

        console.log("🔗 [Redirection URL]:", redirectTarget);

        // Debounce identical redirects within 2.5s
        const now = Date.now();
        if (lastRedirectRef.current.target === redirectTarget && (now - lastRedirectRef.current.timestamp) < 2500) {
            return;
        }
        lastRedirectRef.current = { target: redirectTarget, timestamp: now };

        // Parse full URL to root-relative path if it's on beasconsultancy or localhost
        if (redirectTarget.startsWith("http://") || redirectTarget.startsWith("https://")) {
            try {
                const parsedUrl = new URL(redirectTarget);
                if (
                    parsedUrl.hostname.includes("beasconsultancy") ||
                    parsedUrl.hostname.includes("localhost") ||
                    parsedUrl.hostname.includes("127.0.0.1")
                ) {
                    redirectTarget = parsedUrl.pathname || "/";
                } else {
                    window.open(redirectTarget, "_blank");
                    return;
                }
            } catch (e) {
                console.warn("Could not parse redirect URL:", redirectTarget);
            }
        }

        // Normalize leading slash for routes
        if (!redirectTarget.startsWith("/") && !redirectTarget.startsWith("action:") && !redirectTarget.startsWith("xpath:")) {
            redirectTarget = "/" + redirectTarget;
        }

        // Try to find matching rule from our fetched redirectRules config
        const matchedRule = redirectRules.find(r => r.target === redirectTarget);
        if (matchedRule && matchedRule.tab && setActiveTab) {
            setActiveTab(matchedRule.tab);
        }

        if (redirectTarget.startsWith("action:")) {
            const action = redirectTarget.replace("action:", "");

            // If tab was not set by the rules, try a fallback tab mapping
            if (!matchedRule && setActiveTab) {
                const actionTabMap = {
                    "add_employee": "employees",
                    "view_employees": "employees",
                    "projects": "projects",
                    "career": "career",
                    "contact": "contact",
                    "Case Studies": "cases",
                };
                const fallbackTab = actionTabMap[action];
                if (fallbackTab) setActiveTab(fallbackTab);
            }

            // Always dispatch a custom DOM event so the target page/component can handle the specific action
            setTimeout(() => {
                document.dispatchEvent(new CustomEvent("ai-agent-action", {
                    detail: { action },
                    bubbles: true,
                    composed: true
                }));
            }, 150);

        } else if (redirectTarget.startsWith("xpath:")) {
            const xpathExpression = redirectTarget.replace("xpath:", "");

            // 1. Resolve which tab/page we need to be on
            let tab = matchedRule ? matchedRule.tab : null;
            if (!tab) {
                if (
                    xpathExpression.includes("Latest Blogs") ||
                    xpathExpression.includes("Esteemed Clients") ||
                    xpathExpression.includes("Technology Expertise") ||
                    xpathExpression.includes("World Class Services") ||
                    xpathExpression.includes("Why Choose US")
                ) {
                    tab = "home";
                } else if (xpathExpression.includes("Case Studies")) {
                    tab = "cases";
                } else if (xpathExpression.includes("Cloud Consulting")) {
                    tab = "projects";
                } else if (xpathExpression.includes("IoT Smart Metering")) {
                    tab = "cases";
                } else if (
                    xpathExpression.includes("Mission") ||
                    xpathExpression.includes("Corporate Strategy") ||
                    xpathExpression.includes("world-class") ||
                    xpathExpression.includes("our_misson_boxs") ||
                    xpathExpression.includes("ser_rea")
                ) {
                    tab = "about";
                } else if (xpathExpression.includes("Augmenting Teams")) {
                    tab = "professional-services";
                }
            }

            // 2. Map tab to physical path for multi-page app navigation
            const tabToPathMap = {
                "home": "/",
                "cases": "/casestudy",
                "career": "/career",
                "contact": "/contact",
                "about": "/about",
                "skills": "/skills",
                "industries": "/industries",
                "healthcare-and-wellness": "/industries/healthcare-and-wellness",
                "e-business": "/industries/e-business",
                "media-and-entertainment": "/industries/media-and-entertainment",
                "banking-insurance-and-finance": "/industries/banking-insurance-and-finance",
                "government": "/industries/government",
                "manufacturing": "/industries/manufacturing",
                "blogs": "/blogs",
                "digital-transformation": "/services/digital-transformation",
                "application-development": "/services/application-development",
                "application-maintenance": "/services/application-maintenance",
                "analytics-and-ai": "/services/analytics-and-ai",
                "cloud-and-devops-services": "/services/cloud-and-devops-services",
                "cybersecurity": "/services/cybersecurity",
                "ui-ux": "/services/ui-ux",
                "professional-services": "/services/professional-services",
                "va-iq": "/casestudy/va-iq",
                "lender1": "/casestudy/lender1",
                "lender2": "/casestudy/lender2",
                "analytical-reporting-ntpc": "/casestudy/analytical-reporting-ntpc",
                "healthcare-visualization-tool": "/casestudy/healthcare-visualization-tool",
                "kyc-tata-metallics-pipe-ai": "/casestudy/kyc-tata-metallics-pipe-ai",
                "car-parking-application-lambert": "/casestudy/car-parking-application-lambert",
                "aris-raftar-loan-management": "/casestudy/aris-raftar-loan-management",
                "see-me-live-migration": "/casestudy/see-me-live-migration",
                "payment-gateway-netherlands": "/casestudy/payment-gateway-netherlands",
                "letter-guarantee-generation": "/casestudy/letter-guarantee-generation",
                "reserve-bank-african-nation": "/casestudy/reserve-bank-african-nation",
                "tsl-famd-esells": "/casestudy/tsl-famd-esells",
                "royal-civil-service-commission-bhutan": "/casestudy/royal-civil-service-commission-bhutan",
                "etsc-lmc-software": "/casestudy/etsc-lmc-software",
                "stationdigital-musicvideo-streaming": "/casestudy/stationdigital-musicvideo-streaming",
                "insurance-company-app": "/casestudy/insurance-company-app",
                "development-live-streaming": "/casestudy/development-live-streaming",
                "part-pricing-application": "/casestudy/part-pricing-application",
                "senco-gold-appliation": "/casestudy/senco-gold-appliation",
                "mobile-money-wallet": "/casestudy/mobile-money-wallet",
                "gym-management-system": "/casestudy/gym-management-system",
                "alcohol-delivery-pincon-spirit": "/casestudy/alcohol-delivery-pincon-spirit",
                "tracking-material-movement": "/casestudy/tracking-material-movement",
                "kolkata-municipal-corporation-kmc": "/casestudy/kolkata-municipal-corporation-kmc",
                "development-ecommerce-hhec": "/casestudy/development-ecommerce-hhec",
                "development-corporate-portal-wipro": "/casestudy/development-corporate-portal-wipro",
                "everlasting-testament-social": "/casestudy/everlasting-testament-social",
                "ecommerce-craiglist-usa": "/casestudy/ecommerce-craiglist-usa",
                "pc-chandra-jewelers-showrooms": "/casestudy/pc-chandra-jewelers-showrooms",
                "luvo-yoga-meditation": "/casestudy/luvo-yoga-meditation",
                "teacher-educators-hong-kong": "/casestudy/teacher-educators-hong-kong",
                "food-ordering-usa": "/casestudy/food-ordering-usa",
                "automation-guarding-system": "/casestudy/automation-guarding-system",
                "management-engagement-mjunction": "/casestudy/management-engagement-mjunction",
                "abp-ananda-portal": "/casestudy/abp-ananda-portal",
                "bhel-application": "/casestudy/bhel-application",
                "portolo-clinical-trial-portal": "/casestudy/portolo-clinical-trial-portal",
                "suttarbanga-sambad": "/casestudy/uttarbanga-sambad",
                "kolkata-municipal-corporation-dms": "/casestudy/kolkata-municipal-corporation-dms",
                "optimized-production-planning": "/casestudy/optimized-production-planning",
                "predictive-maintenance": "/casestudy/optimized-production-planning",
                "bmc-car-parking": "/casestudy/bmc-car-parking",
                "airline-saas-solution": "/casestudy/airline-saas-solution",
            };
            const targetPath = tabToPathMap[tab];

            // Helper to execute the actual element click and scroll with retry
            const triggerXPathClick = () => {
                let attempts = 0;
                const tryFind = () => {
                    attempts++;
                    try {
                        const element = document.evaluate(
                            xpathExpression,
                            document,
                            null,
                            XPathResult.FIRST_ORDERED_NODE_TYPE,
                            null
                        ).singleNodeValue;
                        if (element) {
                            element.click();
                            element.scrollIntoView({ behavior: 'smooth', block: 'center' });
                            console.log("Successfully clicked and scrolled to XPath element:", xpathExpression);
                            return;
                        }
                    } catch (e) {
                        console.error("Invalid XPath evaluation:", e);
                        return;
                    }
                    if (attempts < 12) {
                        setTimeout(tryFind, 250);
                    } else {
                        console.warn("No element found for XPath after retries:", xpathExpression);
                    }
                };
                tryFind();
            };

            // 3. Handle navigation or tab switching
            if (targetPath && typeof window !== 'undefined' && window.location.pathname !== targetPath) {
                if (setActiveTab && tab) setActiveTab(tab);
                router.push(targetPath);
                // Allow page load and DOM render to settle, then click/scroll
                setTimeout(triggerXPathClick, 1000);
            } else if (tab && setActiveTab) {
                setActiveTab(tab);
                setTimeout(triggerXPathClick, 300);
            } else {
                // Already on the page, click after short timeout
                setTimeout(triggerXPathClick, 200);
            }

        } else {
            // URL Redirect target
            let tab = matchedRule ? matchedRule.tab : null;
            if (!tab) {
                const urlTabMap = {
                    "/": "home",
                    "/skills": "skills",
                    "/industries": "industries",
                    "/casestudy": "cases",
                    "/career": "career",
                    "/contact": "contact",
                    "/about": "about",
                    "/services": "services",
                    "/blogs": "blogs",
                    "/casestudy/va-iq": "va-iq",
                };
                tab = urlTabMap[redirectTarget];
            }

            if (tab && setActiveTab) {
                setActiveTab(tab);
            }
            if (redirectTarget.startsWith("/")) {
                try {
                    console.log("Navigating router to:", redirectTarget);
                    router.push(redirectTarget);
                } catch (err) {
                    console.error("Router push failed:", err);
                }
            }
        }
    };

    const dispatchSpeechTurn = (chunks, nativeSampleRate) => {
        if (!chunks || chunks.length === 0) return;
        const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
        const merged = new Float32Array(totalLength);
        let offset = 0;
        for (const chunk of chunks) {
            merged.set(chunk, offset);
            offset += chunk.length;
        }

        const downsampled = downsampleBuffer(merged, nativeSampleRate, 16000);
        const wavBlob = encodeWAV(downsampled, 16000);

        const reader = new FileReader();
        reader.onloadend = () => {
            const base64Audio = reader.result.split(',')[1];
            if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
                updateStatus("Thinking...");
                isProcessingRef.current = true;
                currentTurnIdRef.current = Date.now();
                socketRef.current.send(JSON.stringify({
                    turn_id: currentTurnIdRef.current,
                    audio_base64: base64Audio,
                    language_code: "auto",
                    barge_in_check: Boolean(isBargeInPendingRef.current)
                }));
            }
        };
        reader.readAsDataURL(wavBlob);
    };

    const handleTextSubmit = (e) => {
        e.preventDefault();
        const msg = textInput.trim();
        if (!msg) return;

        setTextInput("");
        setTranscripts(prev => [...prev, { speaker: 'user', text: msg }]);

        // Cleanly interrupt any active AI speech before sending new text
        interruptAssistant("Thinking...");

        isProcessingRef.current = true;
        currentTurnIdRef.current = Date.now();

        if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
            updateStatus("Thinking...");
            textTurnIdsRef.current.add(currentTurnIdRef.current);
            socketRef.current.send(JSON.stringify({
                turn_id: currentTurnIdRef.current,
                text: msg,
                language_code: "auto"
            }));
        } else {
            updateStatus("Connecting...");
            startSession(msg);
        }
    };

    const startSession = async (pendingTextMessage = null) => {
        updateStatus("Connecting");
        clearAudioQueue();

        try {
            // 1. Initialize or resume AudioContext synchronously with user gesture
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
                audioCtxRef.current = new AudioContextClass();
            }
            const audioCtx = audioCtxRef.current;
            if (audioCtx.state === 'suspended') {
                await audioCtx.resume();
            }

            // 2. Capture microphone stream
            const micStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true
                }
            });
            micStreamRef.current = micStream;
            micStream.getAudioTracks().forEach(track => {
                track.enabled = !isMutedRef.current;
            });

            if (audioCtx.state === 'suspended') {
                await audioCtx.resume();
            }

            const inRate = audioCtx.sampleRate;
            const source = audioCtx.createMediaStreamSource(micStream);
            const scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
            scriptNodeRef.current = scriptNode;

            // Route through silent gain node to keep processing active without howling feedback
            const dummyGain = audioCtx.createGain();
            dummyGain.gain.value = 0;
            source.connect(scriptNode);
            scriptNode.connect(dummyGain);
            dummyGain.connect(audioCtx.destination);

            // Web Audio Analyser for Ultravox sound frequency visualizer
            const micFreqAnalyser = audioCtx.createAnalyser();
            micFreqAnalyser.fftSize = 64;
            micFreqAnalyser.smoothingTimeConstant = 0.6;
            micAnalyserRef.current = micFreqAnalyser;
            source.connect(micFreqAnalyser);

            let speechChunks = [];
            let preSpeechRing = [];
            let silenceFrames = 0;
            let userIsSpeaking = false;
            let bargeInConsecutiveFrames = 0;

            const NORMAL_SPEECH_THRESHOLD = 0.030;
            const BARGE_IN_SPEECH_THRESHOLD = 0.060;
            const BARGE_IN_CONFIRM_FRAMES = 3; // ~340ms continuous voice to confirm intent
            const SILENCE_FRAMES_LIMIT = 16;     // ~750ms silence marks end of utterance
            const PRE_SPEECH_MAX_CHUNKS = 6;    // ~500ms pre-speech buffer

            resetSpeechRecordingRef.current = () => {
                speechChunks = [];
                preSpeechRing = [];
                silenceFrames = 0;
                userIsSpeaking = false;
                bargeInConsecutiveFrames = 0;
            };

            scriptNode.onaudioprocess = (e) => {
                const inputData = e.inputBuffer.getChannelData(0);
                // Fill output buffer to prevent browser audio graph starvation
                const outputData = e.outputBuffer.getChannelData(0);
                outputData.fill(0);

                // Compute RMS volume
                let sum = 0;
                for (let i = 0; i < inputData.length; i++) {
                    sum += inputData[i] * inputData[i];
                }
                const rms = Math.sqrt(sum / inputData.length);
                setRmsVolume(rms);

                if (!isPlayingAudioRef.current && micAnalyserRef.current) {
                    if (rms > 0.006) {
                        updateFreqFromAnalyser(micAnalyserRef.current, false);
                    } else if (Date.now() - lastFreqUpdateRef.current > 120) {
                        setFreqLevels([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
                    }
                }

                if (isMutedRef.current) {
                    bargeInConsecutiveFrames = 0;
                    return;
                }

                // ==========================================================
                // REAL-TIME BARGE-IN INTERRUPTION LOGIC
                // ==========================================================
                const isAiActive = isPlayingAudioRef.current || isProcessingRef.current;

                if (isAiActive) {
                    // While AI is speaking or thinking, check if user is speaking over it
                    if (rms >= BARGE_IN_SPEECH_THRESHOLD) {
                        bargeInConsecutiveFrames++;
                        preSpeechRing.push(new Float32Array(inputData));
                        if (preSpeechRing.length > PRE_SPEECH_MAX_CHUNKS) {
                            preSpeechRing.shift();
                        }

                        if (bargeInConsecutiveFrames >= BARGE_IN_CONFIRM_FRAMES) {
                            console.log("⏸️ [Barge-In] Sound detected over mic! Pausing AI audio for speech verification. RMS:", rms.toFixed(4));
                            // Pause AI audio (do NOT destroy audio queue yet; wait for Silero VAD verification)
                            pauseAiForBargeIn();

                            // Switch smoothly into active user speech recording
                            userIsSpeaking = true;
                            speechChunks = [...preSpeechRing];
                            silenceFrames = 0;
                            bargeInConsecutiveFrames = 0;
                        }
                    } else {
                        bargeInConsecutiveFrames = 0;
                        preSpeechRing.push(new Float32Array(inputData));
                        if (preSpeechRing.length > PRE_SPEECH_MAX_CHUNKS) {
                            preSpeechRing.shift();
                        }
                    }
                    return;
                }

                // ==========================================================
                // NORMAL VOICE ACTIVITY DETECTION (AI IDLE)
                // ==========================================================
                if (userIsSpeaking) {
                    speechChunks.push(new Float32Array(inputData));
                    if (rms >= NORMAL_SPEECH_THRESHOLD) {
                        silenceFrames = 0;
                    } else {
                        silenceFrames++;
                        // ~750ms of silence marks end of speech turn
                        if (silenceFrames >= SILENCE_FRAMES_LIMIT) {
                            userIsSpeaking = false;
                            silenceFrames = 0;
                            bargeInConsecutiveFrames = 0;

                            const totalSamples = speechChunks.reduce((acc, c) => acc + c.length, 0);
                            const minSamples = isBargeInPendingRef.current ? (inRate * 0.32) : (inRate * 0.25);
                            if (totalSamples >= minSamples) {
                                updateStatus("Processing voice...");
                                isProcessingRef.current = true;
                                dispatchSpeechTurn(speechChunks, inRate);
                            } else {
                                // Sound was too brief (e.g. click/tap) - resume AI audio if it was paused!
                                if (isBargeInPendingRef.current || pausedAiPlaybackRef.current) {
                                    resumePausedAiPlayback();
                                } else {
                                    updateStatus(isPlayingAudioRef.current ? "Speaking..." : "Connected");
                                }
                            }
                            speechChunks = [];
                        }
                    }
                } else {
                    if (rms >= NORMAL_SPEECH_THRESHOLD) {
                        userIsSpeaking = true;
                        speechChunks = [...preSpeechRing, new Float32Array(inputData)];
                        silenceFrames = 0;
                        bargeInConsecutiveFrames = 0;
                        updateStatus("Hearing you speak...");
                    } else {
                        preSpeechRing.push(new Float32Array(inputData));
                        if (preSpeechRing.length > PRE_SPEECH_MAX_CHUNKS) {
                            preSpeechRing.shift();
                        }
                    }
                }
            };

            // 3. Connect WebSocket
            const wsUrl = getNormalizedWsUrl(backendUrl);
            const socket = new WebSocket(wsUrl);
            socketRef.current = socket;

            socket.onopen = () => {
                updateStatus("Connected");
                currentTurnIdRef.current = Date.now();
                if (pendingTextMessage) {
                    updateStatus("Thinking...");
                    isProcessingRef.current = true;
                    textTurnIdsRef.current.add(currentTurnIdRef.current);
                    socket.send(JSON.stringify({
                        turn_id: currentTurnIdRef.current,
                        text: pendingTextMessage,
                        language_code: "auto"
                    }));
                } else {
                    socket.send(JSON.stringify({
                        turn_id: currentTurnIdRef.current,
                        type: "start_session"
                    }));
                }
            };

            socket.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);

                    // Drop obsolete packets from an older or interrupted turn
                    if (data.turn_id && currentTurnIdRef.current && data.turn_id < currentTurnIdRef.current) {
                        return;
                    }

                    if (data.type === "interrupted") {
                        console.log("🛑 Server acknowledged turn interruption for turn:", data.turn_id);
                        return;
                    }

                    // Check for redirect instruction on any incoming message
                    const redirectTarget = data.redirect || data.target_link || data.url || (data.event === 'redirect' && data.redirect);
                    if (redirectTarget) {
                        console.log("Triggering redirect to:", redirectTarget);
                        setTimeout(() => handleRedirect(redirectTarget), 350);
                    }

                    if (data.type === "log") {
                        // Telemetry log
                    } else if (data.type === "stt_done") {
                        const transcript = (data.transcript || "").trim();
                        const isConfirmed = data.is_barge_in_confirmed !== false && Boolean(transcript);
                        if (isConfirmed) {
                            // Genuine human speech confirmed by server!
                            const isTextTurn = data.turn_id && textTurnIdsRef.current.has(data.turn_id);
                            if (isTextTurn) {
                                textTurnIdsRef.current.delete(data.turn_id);
                            } else {
                                setTranscripts(prev => [...prev, { speaker: 'user', text: transcript }]);
                            }
                            updateStatus("Thinking...");
                        } else {
                            // Empty transcript or unconfirmed noise: resume paused AI playback!
                            if (isBargeInPendingRef.current || pausedAiPlaybackRef.current) {
                                console.log("ℹ️ Low-confidence speech or non-speech noise detected during barge-in check. Resuming AI playback!");
                                resumePausedAiPlayback();
                            }
                        }
                    } else if (data.type === "brain_step") {
                        updateStatus("Thinking...");
                    } else if (data.type === "audio_chunk") {
                        // Response audio for new turn: only now discard paused old AI speech permanently
                        if (isBargeInPendingRef.current || pausedAiPlaybackRef.current) {
                            discardPausedAiPlayback();
                        }
                        updateStatus("Speaking...");
                        if (data.text) {
                            setTranscripts(prev => {
                                const last = prev[prev.length - 1];
                                if (last && last.speaker === 'ai' && last.turnActive) {
                                    return [...prev.slice(0, -1), { ...last, text: `${last.text} ${data.text}`.trim() }];
                                }
                                return [...prev, { speaker: 'ai', text: data.text, turnActive: true }];
                            });
                        }
                        if (data.audio_base64) {
                            queueAudio(data.audio_base64, data.turn_id);
                        }
                    } else if (data.type === "turn_done" || data.type === "error") {
                        isProcessingRef.current = false;

                        // Check if backend filtered this out as non-speech noise or irrelevant fragment!
                        const wasFiltered = data.answer_source === "vad_filtered" ||
                                            data.answer_source === "irrelevant_filtered" ||
                                            (data.details && data.details.vad_filtered);
                        if (wasFiltered && (isBargeInPendingRef.current || pausedAiPlaybackRef.current)) {
                            console.log("ℹ️ Server filtered out sound as noise or irrelevant. Seamlessly resuming AI speech!");
                            resumePausedAiPlayback();
                            return;
                        }

                        // Otherwise clear any pending barge-in state
                        isBargeInPendingRef.current = false;
                        pausedAiPlaybackRef.current = null;

                        setTranscripts(prev => {
                            const last = prev[prev.length - 1];
                            if ((data.answer_source === "irrelevant_filtered" || data.answer_source === "vad_filtered") && last && last.speaker === 'user') {
                                return prev.slice(0, -1);
                            }
                            if (last && last.turnActive) {
                                return [...prev.slice(0, -1), { ...last, turnActive: false }];
                            }
                            return prev;
                        });

                        // Check if backend requested a disconnection (e.g., caller said "Goodbye")
                        if (data.call_action && data.call_action.action === "disconnect") {
                            console.log("👋 [Session End] Server requested disconnect:", data.call_action);
                            const disconnectDeadline = Date.now() + 8000;
                            const checkAndDisconnect = setInterval(() => {
                                if ((!isPlayingAudioRef.current && audioQueueRef.current.length === 0) || Date.now() > disconnectDeadline) {
                                    clearInterval(checkAndDisconnect);
                                    cleanupSession();
                                }
                            }, 200);
                            return;
                        }

                        setTimeout(() => {
                            if (!isPlayingAudioRef.current && !isProcessingRef.current) {
                                updateStatus("Connected");
                            }
                        }, 300);
                    } else if (data.type === "redirect" || (data.event === "redirect" && data.redirect)) {
                        handleRedirect(data.redirect || redirectTarget);
                    }
                } catch (e) {
                    console.error("Error processing WebSocket message:", e);
                }
            };

            socket.onclose = () => {
                cleanupSession();
            };

            socket.onerror = (err) => {
                console.error("WebSocket error:", err);
                cleanupSession();
            };

        } catch (err) {
            console.error("Failed to start voice session:", err);
            cleanupSession();
        }
    };

    const cleanupSession = () => {
        isBargeInPendingRef.current = false;
        pausedAiPlaybackRef.current = null;
        updateStatus("Disconnected");
        isProcessingRef.current = false;
        isPlayingAudioRef.current = false;
        setRmsVolume(0);
        setFreqLevels([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        setIsMuted(false);
        isMutedRef.current = false;
        if (resetSpeechRecordingRef.current) {
            resetSpeechRecordingRef.current();
        }
        if (socketRef.current) {
            if (socketRef.current.readyState === WebSocket.OPEN) {
                socketRef.current.close();
            }
            socketRef.current = null;
        }
        if (micStreamRef.current) {
            micStreamRef.current.getTracks().forEach(track => track.stop());
            micStreamRef.current = null;
        }
        if (scriptNodeRef.current) {
            scriptNodeRef.current.disconnect();
            scriptNodeRef.current = null;
        }
        if (audioCtxRef.current) {
            if (audioCtxRef.current.state !== 'closed') {
                audioCtxRef.current.close();
            }
            audioCtxRef.current = null;
        }
        clearAudioQueue();
    };

    const toggleSession = () => {
        if (status === "Connected") {
            cleanupSession();
        } else {
            startSession();
        }
    };

    const handleOpenPanelWithFlight = () => {
        // Wake up the playback audio context on explicit user gesture
        try {
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            if (!aiAudioCtxRef.current || aiAudioCtxRef.current.state === 'closed') {
                aiAudioCtxRef.current = new AudioContextClass();
            }
            if (aiAudioCtxRef.current && aiAudioCtxRef.current.state === 'suspended') {
                aiAudioCtxRef.current.resume();
            }
        } catch (e) {}

        setIsAnimatingFlight('open');
        startSession();
        setTimeout(() => {
            setIsOpen(true);
            setIsAnimatingFlight(null);
        }, 1200);
    };

    const handleClosePanel = () => {
        setIsOpen(false);
        setIsAnimatingFlight('close');
        cleanupSession();
        setTranscripts([]);
        setPosition({ x: 0, y: 0 });
        setTimeout(() => {
            setIsAnimatingFlight(null);
        }, 1200);
    };

    if (!isOpen) {
        return (
            <>
                <style>{`
                    @keyframes aria-pulse {
                        0% { box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.7); }
                        70% { box-shadow: 0 0 0 15px rgba(99, 102, 241, 0); }
                        100% { box-shadow: 0 0 0 0 rgba(99, 102, 241, 0); }
                    }
                    @keyframes tooltip-bounce {
                        0%, 100% { transform: translateY(0); }
                        50% { transform: translateY(-6px); }
                    }
                    @keyframes pulse-white {
                        0%, 100% { opacity: 0.5; }
                        50% { opacity: 1; }
                    }
                    @keyframes spinCircle {
                        from { transform: translate(-50%, -50%) rotate(0deg); }
                        to { transform: translate(-50%, -50%) rotate(360deg); }
                    }
                    .chatbot-circle-btn {
                        position: fixed; bottom: 115px; left: -4px;
                        width: 125px; height: 125px;
                        z-index: 999; cursor: pointer;
                        display: flex; align-items: center; justify-content: center;
                        transition: transform 0.2s ease, opacity 0.3s ease;
                        background: none; border: none; padding: 0;
                    }
                    .chatbot-circle-btn:hover {
                        transform: scale(1.05);
                    }
                    .chatbot-emblem {
                        position: absolute; top: 50%; left: 50%;
                        width: 125px; height: 125px;
                        transform: translate(-50%, -50%);
                        animation: spinCircle 12s linear infinite;
                        pointer-events: none;
                    }
                    .chatbot-emblem svg {
                        width: 100%; height: 100%;
                    }
                    .aria-float-btn {
                        position: absolute; top: 50%; left: 50%;
                        transform: translate(-50%, -50%);
                        width: 58px; height: 58px; border-radius: 50%;
                        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
                        border: 2px solid rgba(99, 102, 241, 0.4);
                        cursor: pointer; display: flex; align-items: center; justify-content: center;
                        box-shadow: 0 4px 18px rgba(99, 102, 241, 0.35);
                        z-index: 2;
                        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
                        animation: aria-pulse 2.2s infinite;
                        padding: 0; overflow: hidden;
                    }
                    .chatbot-circle-btn:hover .aria-float-btn {
                        transform: translate(-50%, -50%) scale(1.08);
                        border-color: rgba(99, 102, 241, 0.85);
                        box-shadow: 0 6px 24px rgba(99, 102, 241, 0.55);
                    }
                    .chatbot-circle-btn:hover .birds-svg .left-bird { animation: left-talk 0.8s infinite ease-in-out; }
                    .chatbot-circle-btn:hover .birds-svg .right-bird { animation: right-talk 0.9s infinite ease-in-out 0.1s; }
                    .chatbot-circle-btn:hover .birds-svg .n1 { animation: note-pulse 1.2s infinite ease-out; --ndx: -4px; --ndy: -10px; }
                    .chatbot-circle-btn:hover .birds-svg .n2 { animation: note-pulse 1.4s infinite ease-out 0.4s; --ndx: 0px; --ndy: -14px; }
                    .chatbot-circle-btn:hover .birds-svg .n3 { animation: note-pulse 1.1s infinite ease-out 0.8s; --ndx: 4px; --ndy: -8px; }

                    @media (max-width: 767px) {
                        .chatbot-circle-btn {
                            left: -4px !important;
                            bottom: 15px !important;
                        }
                        .aria-tooltip-bubble {
                            bottom: 9.5rem !important;
                            left: 15px !important;
                        }
                    }

                    @keyframes fly-to-top-right {
                        0% { transform: translate(calc(-100vw + 185px), calc(100vh - 11rem - 90px)) scale(0.8) rotate(-15deg); opacity: 0.4; }
                        20% { transform: translate(calc(-80vw + 150px), calc(80vh - 80px)) scale(0.95) rotate(-25deg); opacity: 0.8; }
                        40% { transform: translate(calc(-55vw + 110px), calc(55vh - 100px)) scale(1.2) rotate(-15deg); opacity: 1; }
                        65% { transform: translate(calc(-30vw + 70px), calc(30vh - 80px)) scale(1.15) rotate(5deg); opacity: 1; }
                        85% { transform: translate(-30px, 15px) scale(1.05) rotate(12deg); opacity: 1; }
                        100% { transform: translate(0px, 0px) scale(1) rotate(0deg); opacity: 1; }
                    }
                    @keyframes fly-to-button-from-top-right {
                        0% { transform: translate(0px, 0px) scale(1) rotate(0deg); opacity: 1; }
                        20% { transform: translate(-30px, 15px) scale(1.05) rotate(15deg); opacity: 1; }
                        40% { transform: translate(calc(-30vw + 70px), calc(30vh - 80px)) scale(1.15) rotate(25deg); opacity: 1; }
                        65% { transform: translate(calc(-55vw + 110px), calc(55vh - 100px)) scale(1.2) rotate(10deg); opacity: 1; }
                        85% { transform: translate(calc(-80vw + 150px), calc(80vh - 80px)) scale(0.95) rotate(-10deg); opacity: 0.7; }
                        100% { transform: translate(calc(-100vw + 185px), calc(100vh - 11rem - 90px)) scale(0.8) rotate(0deg); opacity: 0.1; }
                    }
                    @keyframes fly-flap-left {
                        0%, 100% { transform: scale(-1, 1) translateY(0); }
                        50% { transform: scale(-0.95, 0.75) translateY(-8px); }
                    }
                    @keyframes fly-flap-right {
                        0%, 100% { transform: scale(1, 1) translateY(0); }
                        50% { transform: scale(0.95, 0.75) translateY(-8px); }
                    }
                    .birds-fly-overlay .left-bird { animation: fly-flap-left 0.11s infinite ease-in-out !important; }
                    .birds-fly-overlay.close .left-bird { animation: fly-flap-right 0.11s infinite ease-in-out !important; }
                    .birds-fly-overlay .right-bird { animation: fly-flap-right 0.11s infinite ease-in-out 0.03s !important; }
                    .birds-fly-overlay.close .right-bird { animation: fly-flap-left 0.11s infinite ease-in-out 0.03s !important; }

                    .birds-fly-overlay {
                        position: fixed; top: 1rem; right: 1rem;
                        width: 120px; height: 60px;
                        pointer-events: none; z-index: 10000;
                    }
                    .birds-fly-overlay.open { animation: fly-to-top-right 1.2s cubic-bezier(0.25, 1, 0.5, 1) forwards; }
                    .birds-fly-overlay.close { animation: fly-to-button-from-top-right 1.2s cubic-bezier(0.25, 1, 0.5, 1) forwards; }
                    .aria-transparent-input::placeholder { color: rgba(255, 255, 255, 0.65); }
                `}</style>

                <div
                    className="chatbot-circle-btn"
                    onClick={handleOpenPanelWithFlight}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') handleOpenPanelWithFlight(); }}
                    title="Talk to Beas AI Assistant"
                    style={{ opacity: isAnimatingFlight ? 0 : 1, pointerEvents: isAnimatingFlight ? 'none' : 'auto' }}
                >
                    <div className="chatbot-emblem">
                        <svg viewBox="0 0 200 200">
                            <defs>
                                <path
                                    id="chatbotCirclePath"
                                    d="
                                        M 100, 100
                                        m -64, 0
                                        a 64,64 0 1,1 128,0
                                        a 64,64 0 1,1 -128,0
                                    "
                                />
                            </defs>

                            {/* White background circle */}
                            <circle
                                cx="100"
                                cy="100"
                                r="80"
                                fill="#ffffff"
                                style={{ filter: 'drop-shadow(0 4px 10px rgba(0, 0, 0, 0.12))' }}
                            />

                            <text
                                fontSize="17"
                                fill="#000000"
                                fontWeight="bold"
                                textLength="402"
                                letterSpacing="0.15px"
                            >
                                <textPath href="#chatbotCirclePath">
                                    TALK TO BEAS * TALK TO BEAS *
                                </textPath>
                            </text>
                        </svg>
                    </div>

                    <div className="aria-float-btn">
                        <BirdsIcon isAnimated={false} width="85px" height="85px" showBoth={false} />
                    </div>
                </div>

                {isAnimatingFlight && (
                    <div className={`birds-fly-overlay ${isAnimatingFlight}`}>
                        <BirdsIcon isAnimated={true} width="150px" height="75px" showBoth={true} />
                    </div>
                )}
            </>
        );
    }

    // ============ OPEN STATE ============
    return (
        <>
            <style>{`
                .aria-transparent-input::placeholder { color: rgba(255, 255, 255, 0.65); }
            `}</style>
            <div style={{
                position: 'fixed', bottom: '2rem', right: '2rem',
                width: '320px', maxWidth: 'calc(100vw - 40px)',
                background: 'rgba(15, 23, 42, 0.25)',
                backdropFilter: 'none',
                WebkitBackdropFilter: 'none',
                color: '#ffffff',
                borderRadius: '1.25rem',
                border: '1.5px solid rgba(255, 255, 255, 0.35)',
                boxShadow: '0 8px 32px rgba(0, 0, 0, 0.25)',
                zIndex: 9999, display: 'flex', flexDirection: 'column',
                fontFamily: 'inherit',
                padding: isMinimized ? '0.75rem 1.25rem' : '1.25rem',
                animation: 'fadeIn 0.25s ease-out',
                transform: `translate(${position.x}px, ${position.y}px)`,
                transition: isDragging ? 'none' : 'all 0.25s ease-out'
            }}>
                <div
                    onMouseDown={handleMouseDown}
                    style={{
                        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                        marginBottom: isMinimized ? '0' : '1rem',
                        borderBottom: isMinimized ? 'none' : '1px solid rgba(255, 255, 255, 0.2)',
                        paddingBottom: isMinimized ? '0' : '0.75rem',
                        cursor: isDragging ? 'grabbing' : 'grab', userSelect: 'none'
                    }}
                >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                            <span style={{ fontWeight: 700, fontSize: '0.95rem', color: '#ffffff', textShadow: '0 1px 4px rgba(0, 0, 0, 0.9)' }}>Aria AI Agent</span>
                            <div
                                title={status !== "Disconnected" && status !== "Connecting" ? "WebSocket Connected Successfully" : "Agent Offline / Server Unreachable"}
                                style={{
                                    width: '8px', height: '8px', borderRadius: '50%',
                                    background: (status !== "Disconnected" && status !== "Connecting") ? '#10b981' : '#ef4444',
                                    boxShadow: (status !== "Disconnected" && status !== "Connecting") ? '0 0 8px #10b981' : '0 0 4px #ef4444',
                                    transition: 'background 0.3s ease, box-shadow 0.3s ease'
                                }}
                            />
                            {/* Ultravox-style Sound Frequency Equalizer Matrix */}
                            <div
                                title={status}
                                style={{
                                    display: 'inline-flex',
                                    alignItems: 'flex-end',
                                    gap: '2px',
                                    height: '16px',
                                    padding: '1px 4px',
                                    background: 'rgba(0, 0, 0, 0.25)',
                                    borderRadius: '4px',
                                    border: '1px solid rgba(255, 255, 255, 0.12)'
                                }}
                            >
                                {freqLevels.map((lvl, colIdx) => (
                                    <div
                                        key={colIdx}
                                        style={{
                                            display: 'flex',
                                            flexDirection: 'column-reverse',
                                            gap: '1.5px',
                                            width: '3px'
                                        }}
                                    >
                                        {[0, 1, 2, 3].map((blockIdx) => {
                                            const active = blockIdx < lvl;
                                            return (
                                                <div
                                                    key={blockIdx}
                                                    style={{
                                                        width: '3px',
                                                        height: '2.5px',
                                                        borderRadius: '0.5px',
                                                        background: active
                                                            ? (status.includes("Speaking") ? '#10b981' : '#6366f1')
                                                            : 'rgba(255, 255, 255, 0.18)',
                                                        boxShadow: active
                                                            ? (status.includes("Speaking") ? '0 0 4px rgba(16, 185, 129, 0.8)' : '0 0 4px rgba(99, 102, 241, 0.8)')
                                                            : 'none',
                                                        transition: 'background 0.08s ease, transform 0.08s ease'
                                                    }}
                                                />
                                            );
                                        })}
                                    </div>
                                ))}
                            </div>
                        </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <button
                            onClick={(e) => { e.stopPropagation(); setIsMinimized(!isMinimized); }}
                            title={isMinimized ? "Expand Panel" : "Minimize Panel"}
                            style={{
                                background: 'rgba(0, 0, 0, 0.45)', border: '1px solid rgba(255, 255, 255, 0.3)', color: '#ffffff',
                                cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                                width: '25px', height: '25px', borderRadius: '8px',
                                transition: 'all 0.2s ease'
                            }}
                            onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(0, 0, 0, 0.7)'; }}
                            onMouseLeave={(e) => { e.currentTarget.style.background = 'rgba(0, 0, 0, 0.45)'; }}
                        >
                            <Minus size={18} strokeWidth={2.5} />
                        </button>

                        <button
                            onClick={handleClosePanel}
                            title="Close Assistant"
                            style={{
                                background: 'rgba(0, 0, 0, 0.45)', border: '1px solid rgba(255, 255, 255, 0.3)', color: '#ffffff',
                                cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                                width: '25px', height: '25px', borderRadius: '8px',
                                transition: 'all 0.2s ease'
                            }}
                            onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(0, 0, 0, 0.7)'; }}
                            onMouseLeave={(e) => { e.currentTarget.style.background = 'rgba(0, 0, 0, 0.45)'; }}
                        >
                            <X size={18} strokeWidth={2.5} />
                        </button>
                    </div>
                </div>

                {!isMinimized && (
                    <>
                        <div style={{
                            background: 'rgba(255, 255, 255, 0.04)',
                            borderRadius: '0.75rem', height: '180px',
                            display: 'flex', flexDirection: 'column',
                            border: '1px solid rgba(255, 255, 255, 0.25)'
                        }}>
                            <div style={{
                                padding: '0.5rem 0.75rem', fontSize: '0.7rem', textTransform: 'uppercase',
                                color: 'rgba(255, 255, 255, 0.9)', borderBottom: '1px solid rgba(255, 255, 255, 0.15)',
                                letterSpacing: '0.05em', fontWeight: 700, textShadow: '0 1px 3px rgba(0, 0, 0, 0.9)'
                            }}>Live Transcript</div>
                            <div style={{ flex: 1, padding: '0.75rem', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                                {transcripts.map((t, idx) => (
                                        <div key={idx} style={{
                                            alignSelf: t.speaker === 'user' ? 'flex-end' : 'flex-start',
                                            maxWidth: '85%', padding: '0.4rem 0.6rem', borderRadius: '0.5rem',
                                            fontSize: '0.8rem',
                                            background: t.speaker === 'user' ? 'rgba(99, 102, 241, 0.4)' : 'rgba(255, 255, 255, 0.35)',
                                            color: '#ffffff',
                                            border: t.speaker === 'user' ? '1px solid rgba(99, 102, 241, 0.6)' : '1px solid rgba(255, 255, 255, 0.5)',
                                            boxShadow: '0 1px 3px rgba(0,0,0,0.1)',
                                            textShadow: '0 1px 2px rgba(0, 0, 0, 0.8)'
                                        }}>
                                            <div style={{
                                                fontSize: '0.6rem',
                                                color: t.speaker === 'user' ? '#a5b4fc' : '#cbd5e1',
                                                textTransform: 'uppercase', marginBottom: '0.15rem', fontWeight: 700
                                            }}>
                                                {t.speaker === 'user' ? 'You' : 'Aria'}
                                            </div>
                                            {t.text}
                                        </div>
                                ))}
                                <div ref={messagesEndRef} />
                            </div>
                        </div>

                        <form onSubmit={handleTextSubmit} style={{ display: 'flex', gap: '0.5rem', marginTop: '0.75rem' }}>
                            <input
                                type="text"
                                className="aria-transparent-input"
                                value={textInput}
                                onChange={(e) => setTextInput(e.target.value)}
                                placeholder="Type a message..."
                                style={{
                                    flex: 1, padding: '0.55rem 0.75rem', borderRadius: '0.5rem',
                                    border: '1px solid rgba(255, 255, 255, 0.35)',
                                    background: 'rgba(255, 255, 255, 0.1)',
                                    color: '#ffffff',
                                    fontWeight: 500,
                                    fontSize: '0.8rem', outline: 'none', transition: 'border-color 0.2s',
                                    boxSizing: 'border-box',
                                    textShadow: '0 1px 2px rgba(0, 0, 0, 0.8)'
                                }}
                            />
                            <button
                                type="button"
                                disabled={status !== "Connected" && !status.includes("Hearing") && !status.includes("Speaking") && !status.includes("Thinking")}
                                onClick={() => setIsMuted(!isMuted)}
                                title={isMuted ? "Unmute Microphone" : "Mute Microphone"}
                                style={{
                                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                                    padding: '0.55rem 0.65rem', borderRadius: '0.5rem',
                                    border: '1px solid rgba(255, 255, 255, 0.35)',
                                    cursor: status !== "Disconnected" ? 'pointer' : 'not-allowed',
                                    background: isMuted ? 'linear-gradient(135deg, #ef4444 0%, #dc2626 100%)' : 'rgba(255, 255, 255, 0.18)',
                                    color: '#ffffff',
                                    opacity: status !== "Disconnected" ? 1 : 0.5,
                                    boxShadow: isMuted ? '0 4px 12px rgba(239, 68, 68, 0.25)' : 'none',
                                    transition: 'transform 0.1s ease, background 0.2s ease'
                                }}
                                onMouseDown={(e) => { if (status !== "Disconnected") e.currentTarget.style.transform = 'scale(0.94)'; }}
                                onMouseUp={(e) => { if (status !== "Disconnected") e.currentTarget.style.transform = 'scale(1)'; }}
                            >
                                {isMuted ? <MicOff size={18} /> : <Mic size={18} />}
                            </button>
                        </form>
                    </>
                )}
            </div>

            <div style={{
                position: 'fixed', top: '1rem', right: '1rem',
                width: '150px', height: '75px', zIndex: 10000, pointerEvents: 'none'
            }}>
                <BirdsIcon isAnimated={status === "Connected"} width="155px" height="75px" />
            </div>
        </>
    );
}

// Animated Birds Icon Component (Double Mascot Image Style)
const BirdsIcon = ({ isAnimated, width = "48px", height = "24px", showBoth = true }) => (
    <svg viewBox={showBoth ? "0 0 200 100" : "0 0 100 100"} className={`birds-svg ${isAnimated ? 'talking' : ''}`} style={{ width, height, display: 'block', overflow: 'visible' }}>
        <style>{`
            .birds-svg .bird {
                transition: transform 0.3s ease;
            }
            .birds-svg .left-bird {
                transform-origin: 50px 50px;
            }
            .birds-svg .right-bird {
                transform-origin: 50px 50px;
            }

            /* Idle breathing/bobbing */
            @keyframes left-idle {
                0%, 100% { transform: translateY(0) rotate(0deg); }
                50% { transform: translateY(-4px) rotate(1.5deg); }
            }
            @keyframes right-idle {
                0%, 100% { transform: translateY(0) rotate(0deg); }
                50% { transform: translateY(4px) rotate(-1.5deg); }
            }
            .birds-svg:not(.talking) .left-bird {
                animation: left-idle 2.8s infinite ease-in-out;
            }
            .birds-svg:not(.talking) .right-bird {
                animation: right-idle 2.8s infinite ease-in-out;
            }

            /* Talking active animation (vibrating, pulsing, tilting) */
            @keyframes left-talk {
                0%, 100% { transform: translateY(0) rotate(0deg) scale(1); }
                25% { transform: translateY(-6px) rotate(4deg) scale(1.03); }
                50% { transform: translateY(2px) rotate(-2deg) scale(0.98); }
                75% { transform: translateY(-4px) rotate(2deg) scale(1.02); }
            }
            @keyframes right-talk {
                0%, 100% { transform: translateY(0) rotate(0deg) scale(1); }
                30% { transform: translateY(-6px) rotate(-4deg) scale(1.03); }
                60% { transform: translateY(3px) rotate(2deg) scale(0.98); }
                80% { transform: translateY(-4px) rotate(-2deg) scale(1.02); }
            }
            .birds-svg.talking .left-bird {
                animation: left-talk 0.5s infinite ease-in-out;
            }
            .birds-svg.talking .right-bird {
                animation: right-talk 0.5s infinite ease-in-out 0.05s;
            }

            /* Chat / voice note bubble animations */
            @keyframes note-pulse {
                0% { transform: translate(100px, 48px) scale(0); opacity: 0; }
                50% { opacity: 0.85; }
                100% { transform: translate(calc(100px + var(--ndx)), calc(48px + var(--ndy))) scale(1.4); opacity: 0; }
            }
            .birds-svg .note {
                opacity: 0;
                transform-origin: center;
            }
            .birds-svg.talking .n1 {
                animation: note-pulse 1.2s infinite ease-out;
                --ndx: -24px; --ndy: -45px;
            }
            .birds-svg.talking .n2 {
                animation: note-pulse 1.4s infinite ease-out 0.4s;
                --ndx: 0px; --ndy: -60px;
            }
            .birds-svg.talking .n3 {
                animation: note-pulse 1.1s infinite ease-out 0.8s;
                --ndx: 24px; --ndy: -40px;
            }
        `}</style>

        {/* Left Bird Image (Facing Left when single, Facing Right when double) */}
        <g transform={showBoth ? "translate(15, 0)" : "translate(100, 0) scale(-1, 1)"}>
            <g className="bird left-bird">
                <image href="/assets/images/voice-agent-bird.png" x="0" y="0" width="100" height="100" />
            </g>
        </g>

        {/* Right Bird Image (Facing Left) */}
        {showBoth && (
            <g transform="translate(185, 0) scale(-1, 1)">
                <g className="bird right-bird">
                    <image href="/assets/images/voice-agent-bird.png" x="0" y="0" width="100" height="100" />
                </g>
            </g>
        )}

        {/* Speaking Note Waves in between the beaks */}
        {showBoth && (
            <g className="notes">
                <circle className="note n1" cx="0" cy="0" r="4.5" fill="#3b82f6" />
                <circle className="note n2" cx="0" cy="0" r="5" fill="#10b981" />
                <circle className="note n3" cx="0" cy="0" r="4.5" fill="#a855f7" />
            </g>
        )}
    </svg>
);


