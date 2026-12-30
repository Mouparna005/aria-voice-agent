"use client";

import React, { useState, useEffect, useRef } from 'react';
import { Mic, X, Minus } from 'lucide-react';
import { useRouter } from 'next/navigation';
import RecommendationOverlay from './RecommendationOverlay';

// Tab to route mapping for rule targets
const TAB_TO_ROUTE = {
    "home": "/",
    "about": "/about",
    "contact": "/contact",
    "services": "/services",
    "professional-services": "/services/professional-services",
    "digital-transformation": "/services/digital-transformation",
    "application-development": "/services/application-development",
    "application-maintenance": "/services/application-maintenance",
    "analytics-and-ai": "/services/analytics-and-ai",
    "cloud-and-devops-services": "/services/cloud-and-devops-services",
    "cybersecurity-services": "/services/cybersecurity-services",
    "ui-ux": "/services/ui-ux",
    "industries": "/industries",
    "cases": "/casestudy",
    "casestudy": "/casestudy",
    "blogs": "/blogs",
    "skills": "/skills",
    "career": "/career",
    "va-iq": "/casestudy/va-iq",
    "projects": "/services",
};

// Helper: Normalize internal routes, full beasconsultancy URLs, and xpath selectors
function normalizeRedirectTarget(rawTarget) {
    let val = (rawTarget || "").trim();
    if (!val) return "";

    // Strip surrounding quotes if present (e.g. '"/"' or "'/about'")
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
        val = val.slice(1, -1).trim();
    }
    if (!val) return "";

    if (val.startsWith("action:") || val.startsWith("xpath:")) return val;
    if (val.startsWith("//")) return `xpath:${val}`;

    if (/^https?:\/\//i.test(val)) {
        try {
            const parsed = new URL(val);
            if (!parsed.hostname.includes("beasconsultancy.com")) {
                return val;
            }
            const cleanPath = normalizeInternalPath(parsed.pathname);
            return parsed.search ? `${cleanPath}${parsed.search}` : cleanPath;
        } catch {
            return val;
        }
    }

    if (val.startsWith("/")) {
        const qIdx = val.indexOf("?");
        const pathOnly = qIdx >= 0 ? val.slice(0, qIdx) : val;
        const searchOnly = qIdx >= 0 ? val.slice(qIdx) : "";
        return `${normalizeInternalPath(pathOnly)}${searchOnly}`;
    }

    // Relative path without leading slash (e.g. "about", "casestudy/insurance-company-app")
    const qIdx = val.indexOf("?");
    const pathOnly = qIdx >= 0 ? val.slice(0, qIdx) : val;
    const searchOnly = qIdx >= 0 ? val.slice(qIdx) : "";
    return `${normalizeInternalPath('/' + pathOnly)}${searchOnly}`;
}

function normalizeInternalPath(pathStr) {
    const stripped = (pathStr || "").replace(/^\/+|\/+$/g, "");
    if (!stripped || stripped.toLowerCase() === "home") return "/";
    return `/${stripped}`;
}

function highlightElementBriefly(el) {
    if (!el || typeof window === "undefined") return;
    const target = el.tagName === "IMG" ? (el.closest("a, li, div") || el) : el;
    const prevOutline = target.style.outline;
    const prevOutlineOffset = target.style.outlineOffset;
    const prevTransition = target.style.transition;
    const prevBoxShadow = target.style.boxShadow;

    target.style.transition = "outline 0.25s ease, box-shadow 0.25s ease";
    target.style.outline = "3px solid rgba(99, 102, 241, 0.9)";
    target.style.outlineOffset = "6px";
    target.style.boxShadow = "0 0 24px rgba(99, 102, 241, 0.35)";

    window.setTimeout(() => {
        target.style.outline = prevOutline;
        target.style.outlineOffset = prevOutlineOffset;
        target.style.transition = prevTransition;
        target.style.boxShadow = prevBoxShadow;
    }, 2400);
}

// Helper: Convert Base64 string to ArrayBuffer for Web Audio decoding
function base64ToArrayBuffer(base64) {
    const binaryString = window.atob(base64);
    const len = binaryString.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
        bytes[i] = binaryString.charCodeAt(i);
    }
    return bytes.buffer;
}

// Helper: Downsample & encode Float32 recorded chunks to 16kHz Mono 16-bit PCM WAV (Base64)
function exportWav16k(chunks, origSampleRate) {
    if (!chunks.length) return null;
    let totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
    let merged = new Float32Array(totalLength);
    let offset = 0;
    for (let c of chunks) {
        merged.set(c, offset);
        offset += c.length;
    }

    const targetRate = 16000;
    let resampled;
    if (origSampleRate === targetRate) {
        resampled = merged;
    } else {
        const ratio = origSampleRate / targetRate;
        const newLength = Math.round(merged.length / ratio);
        resampled = new Float32Array(newLength);
        for (let i = 0; i < newLength; i++) {
            const origIndex = i * ratio;
            const idx0 = Math.floor(origIndex);
            const idx1 = Math.min(idx0 + 1, merged.length - 1);
            const frac = origIndex - idx0;
            resampled[i] = merged[idx0] * (1 - frac) + merged[idx1] * frac;
        }
    }

    const buffer = new ArrayBuffer(44 + resampled.length * 2);
    const view = new DataView(buffer);

    function writeString(view, offset, string) {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    }

    // RIFF Header
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + resampled.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true); // Block align
    view.setUint16(34, 16, true); // 16 bits per sample
    writeString(view, 36, 'data');
    view.setUint32(40, resampled.length * 2, true);

    let index = 44;
    for (let i = 0; i < resampled.length; i++) {
        const s = Math.max(-1, Math.min(1, resampled[i]));
        view.setInt16(index, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
        index += 2;
    }

    const bytes = new Uint8Array(buffer);
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return window.btoa(binary);
}

// Dynamic WebSocket URL resolver
function resolveVoiceWsUrl(customBackendUrl) {
    if (typeof window === 'undefined') {
        return "ws://127.0.0.1:8765/ws/voice-agent";
    }

    // Priority 1: Environment variable if configured
    if (process.env.NEXT_PUBLIC_VOICE_AGENT_WS_URL) {
        return process.env.NEXT_PUBLIC_VOICE_AGENT_WS_URL;
    }

    // Priority 2: Custom backend URL provided via props (excluding legacy hardcoded values)
    if (customBackendUrl && !customBackendUrl.includes("192.168.1.12:8780")) {
        let base = customBackendUrl.replace(/^http/, "ws").replace(/\/+$/, "");
        if (base.endsWith("/ws/voice-agent") || base.endsWith("/browser/media-stream")) {
            return base;
        }
        return `${base}/ws/voice-agent`;
    }

    // Priority 3: Connect to port 8765 on whatever host the browser is currently visiting
    const host = window.location.hostname || "127.0.0.1";
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${host}:8765/ws/voice-agent`;
}

export default function VoiceAssistant({ backendUrl, setActiveTab, projects = [], industries = [] }) {
    const router = useRouter();
    const [status, setStatus] = useState("Disconnected"); // Disconnected, Connecting, Connected, Listening, Speaking
    const [isMuted, setIsMuted] = useState(false);
    const [transcripts, setTranscripts] = useState([]); // [{ speaker: 'user'|'ai', text: '' }]
    const [activeRecommendations, setActiveRecommendations] = useState([]);
    const [rmsVolume, setRmsVolume] = useState(0);
    const [isOpen, setIsOpen] = useState(false);
    const [isMinimized, setIsMinimized] = useState(false);
    const [isAnimatingFlight, setIsAnimatingFlight] = useState(null); // null, 'open', 'close'
    const [textInput, setTextInput] = useState("");
    const [chatSessionId] = useState(() => 'web_chat_' + Math.random().toString(36).substring(2, 15));
    const [position, setPosition] = useState({ x: 0, y: 0 });
    const [isDragging, setIsDragging] = useState(false);
    const dragRef = useRef({ startX: 0, startY: 0, posX: 0, posY: 0 });

    const [redirectRules, setRedirectRules] = useState([
        { target: "xpath://h1[normalize-space()='Our World Class Services']", tab: "services" },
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
    ]);

    // WebSocket and Audio refs
    const socketRef = useRef(null);
    const audioCtxRef = useRef(null);
    const micStreamRef = useRef(null);
    const scriptNodeRef = useRef(null);
    const isMutedRef = useRef(false);
    const messagesEndRef = useRef(null);
    const xpathPollTimerRef = useRef(null);
    const lastRedirectRef = useRef({ target: '', time: 0 });

    // Playback Queue refs
    const audioQueueRef = useRef([]);
    const isPlayingQueueRef = useRef(false);
    const vadCooldownUntilRef = useRef(0);

    // VAD Capture refs
    const isCapturingSpeechRef = useRef(false);
    const audioChunksRef = useRef([]);
    const preSpeechRingRef = useRef([]);
    const noiseFloorRef = useRef(0.005);
    const speechFrameCountRef = useRef(0);
    const silenceFrameCountRef = useRef(0);
    const onsetCandidateFramesRef = useRef(0);

    // Synchronize mute ref with state
    useEffect(() => {
        isMutedRef.current = isMuted;
        if (micStreamRef.current) {
            micStreamRef.current.getAudioTracks().forEach(track => {
                track.enabled = !isMuted;
            });
        }
    }, [isMuted]);

    // Auto-scroll transcripts
    useEffect(() => {
        if (messagesEndRef.current) {
            messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
        }
    }, [transcripts]);

    // Fetch redirect rules
    useEffect(() => {
        const fetchRedirectRules = async () => {
            try {
                const host = typeof window !== 'undefined' && window.location.hostname ? window.location.hostname : '127.0.0.1';
                const proto = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'https:' : 'http:';
                const res = await fetch(`${proto}//${host}:8765/api/redirect-rules`);
                if (res.ok) {
                    const data = await res.json();
                    if (Array.isArray(data) && data.length > 0) {
                        setRedirectRules(data);
                    }
                }
            } catch (e) {
                // Keep local fallback
            }
        };
        fetchRedirectRules();
    }, []);

    // Cleanup on unmount
    useEffect(() => {
        return () => {
            cleanupSession();
        };
    }, []);

    // Draggable Window handlers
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
            return "No text content visible on the screen or active page.";
        }
    };

    // Sequential Audio Queue Playback
    const playNextAudioChunk = async () => {
        const ctx = audioCtxRef.current;
        if (!ctx) return;
        if (ctx.state === 'suspended') {
            try { await ctx.resume(); } catch (e) {}
        }

        if (audioQueueRef.current.length === 0) {
            isPlayingQueueRef.current = false;
            // 450ms echo suppression cooldown
            vadCooldownUntilRef.current = Date.now() + 450;
            return;
        }

        isPlayingQueueRef.current = true;
        const chunk = audioQueueRef.current.shift();

        try {
            const arrayBuf = base64ToArrayBuffer(chunk.audio_base64);
            const audioBuf = await ctx.decodeAudioData(arrayBuf);
            await new Promise((resolve) => {
                const src = ctx.createBufferSource();
                src.buffer = audioBuf;
                src.connect(ctx.destination);
                let finished = false;
                const done = () => {
                    if (!finished) {
                        finished = true;
                        resolve();
                    }
                };
                src.onended = done;
                setTimeout(done, Math.ceil(audioBuf.duration * 1000) + 300);
                src.start(0);
            });
        } catch (err) {
            console.error("[VoiceAssistant] Audio playback decode error:", err);
        }

        playNextAudioChunk();
    };

    const queueAudioChunk = (chunk) => {
        if (!chunk.audio_base64) return;
        audioQueueRef.current.push(chunk);
        if (!isPlayingQueueRef.current) {
            playNextAudioChunk();
        }
    };

    const clearAudioQueue = () => {
        audioQueueRef.current = [];
        isPlayingQueueRef.current = false;
    };

    // Evaluate XPath and smoothly scroll + highlight; retry briefly while target page sections load
    const scrollToXPath = (xpathExpr, targetPath = null, maxAttempts = 18) => {
        if (typeof document === "undefined") return;
        if (xpathPollTimerRef.current) {
            clearTimeout(xpathPollTimerRef.current);
            xpathPollTimerRef.current = null;
        }

        const findNode = () => {
            try {
                const res = document.evaluate(
                    xpathExpr,
                    document,
                    null,
                    XPathResult.FIRST_ORDERED_NODE_TYPE,
                    null
                );
                return res.singleNodeValue || null;
            } catch (err) {
                console.warn("[VoiceAssistant] Invalid XPath target:", xpathExpr, err);
                return null;
            }
        };

        const immediateEl = findNode();
        if (immediateEl) {
            immediateEl.scrollIntoView({ behavior: "smooth", block: "center" });
            highlightElementBriefly(immediateEl);
            return;
        }

        const destination = targetPath || "/";
        const currentPath = normalizeInternalPath(window.location.pathname);
        if (currentPath !== destination) {
            router.push(destination);
        }

        let attempt = 0;
        const poll = () => {
            attempt += 1;
            const el = findNode();
            if (el) {
                el.scrollIntoView({ behavior: "smooth", block: "center" });
                highlightElementBriefly(el);
                xpathPollTimerRef.current = null;
                return;
            }
            if (attempt < maxAttempts) {
                xpathPollTimerRef.current = setTimeout(poll, 160);
            } else {
                xpathPollTimerRef.current = null;
            }
        };
        xpathPollTimerRef.current = setTimeout(poll, 200);
    };

    // Handle Redirects and Navigation
    const handleRedirect = (rawTarget) => {
        const redirectTarget = normalizeRedirectTarget(rawTarget);
        if (!redirectTarget) return;

        const now = Date.now();
        if (lastRedirectRef.current.target === redirectTarget && (now - lastRedirectRef.current.time) < 1500) {
            return;
        }
        lastRedirectRef.current = { target: redirectTarget, time: now };

        console.log("[VoiceAssistant] Navigating to redirect target:", redirectTarget);

        const matchedRule = redirectRules.find(
            r => normalizeRedirectTarget(r.target) === redirectTarget
        );
        if (matchedRule && matchedRule.tab && setActiveTab) {
            setActiveTab(matchedRule.tab);
        }

        const targetRoute = matchedRule && matchedRule.tab ? (TAB_TO_ROUTE[matchedRule.tab] || null) : null;

        if (redirectTarget.startsWith("action:")) {
            const action = redirectTarget.replace("action:", "");
            setTimeout(() => {
                document.dispatchEvent(new CustomEvent("ai-agent-action", {
                    detail: { action },
                    bubbles: true,
                    composed: true
                }));
            }, 150);
        } else if (redirectTarget.startsWith("xpath:")) {
            const xpathExpr = redirectTarget.slice("xpath:".length).trim();
            scrollToXPath(xpathExpr, targetRoute);
        } else if (redirectTarget.startsWith("/")) {
            if (xpathPollTimerRef.current) {
                clearTimeout(xpathPollTimerRef.current);
                xpathPollTimerRef.current = null;
            }
            const currentFull = typeof window !== "undefined"
                ? `${normalizeInternalPath(window.location.pathname)}${window.location.search || ""}`
                : "";
            if (currentFull !== redirectTarget) {
                router.push(redirectTarget);
            }
        } else if (/^https?:\/\//i.test(redirectTarget)) {
            window.open(redirectTarget, "_blank", "noopener,noreferrer");
        }
    };

    // Shared text submission via WebSocket or /api/chat fallback
    const submitUserMessage = async (rawMsg) => {
        const msg = (rawMsg || "").trim();
        if (!msg) return;

        setTranscripts(prev => [...prev, { speaker: 'user', text: msg }]);

        if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
            socketRef.current.send(JSON.stringify({ text: msg }));
        } else {
            // Fallback HTTP POST /api/chat
            try {
                const host = typeof window !== 'undefined' && window.location.hostname ? window.location.hostname : '127.0.0.1';
                const proto = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'https:' : 'http:';
                const response = await fetch(`${proto}//${host}:8765/api/chat`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        text: msg,
                        session_id: chatSessionId,
                        current_page_text: getPageTextContent()
                    })
                });
                if (response.ok) {
                    const data = await response.json();
                    const redirectTarget = normalizeRedirectTarget(
                        data.target_link || data.redirect || data.reference_url
                    );
                    if (data.reply) {
                        setTranscripts(prev => [
                            ...prev,
                            { speaker: 'ai', text: data.reply, targetLink: redirectTarget || undefined }
                        ]);
                    }
                    if (Array.isArray(data.recommendations) && data.recommendations.length > 0) {
                        setActiveRecommendations(data.recommendations);
                    } else if (!data.has_recommendation_offer && redirectTarget) {
                        setActiveRecommendations([]);
                    }
                    if (redirectTarget) handleRedirect(redirectTarget);
                }
            } catch (err) {
                console.error("[VoiceAssistant] Chat fallback error:", err);
            }
        }
    };

    const handleTextSubmit = async (e) => {
        e.preventDefault();
        const msg = textInput.trim();
        if (!msg) return;
        setTextInput("");
        await submitUserMessage(msg);
    };

    // Start Session (Connect WebSocket & Microphone)
    const startSession = async () => {
        setStatus("Connecting");
        clearAudioQueue();

        try {
            // 1. Initialize Web Audio Context
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            const audioCtx = new AudioContextClass();
            audioCtxRef.current = audioCtx;
            if (audioCtx.state === 'suspended') {
                await audioCtx.resume();
            }

            // 2. Capture Microphone Stream
            const micStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true
                }
            });
            micStreamRef.current = micStream;
            micStream.getAudioTracks().forEach(track => {
                track.enabled = !isMutedRef.current;
            });

            // 3. Audio Vocal Filter Chain
            const highpass = audioCtx.createBiquadFilter();
            highpass.type = "highpass";
            highpass.frequency.value = 95;

            const lowpass = audioCtx.createBiquadFilter();
            lowpass.type = "lowpass";
            lowpass.frequency.value = 3800;

            const source = audioCtx.createMediaStreamSource(micStream);
            source.connect(highpass);
            highpass.connect(lowpass);

            // 4. Script Processor for Real-Time VAD
            const scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
            scriptNodeRef.current = scriptNode;
            lowpass.connect(scriptNode);
            scriptNode.connect(audioCtx.destination);

            scriptNode.onaudioprocess = (audioEvent) => {
                const outputData = audioEvent.outputBuffer.getChannelData(0);
                outputData.fill(0); // Mute mic loopback to speakers

                const inputData = audioEvent.inputBuffer.getChannelData(0);

                // Compute RMS Volume for Visualizer
                let sum = 0;
                for (let i = 0; i < inputData.length; i++) {
                    sum += inputData[i] * inputData[i];
                }
                const rms = Math.sqrt(sum / inputData.length);
                setRmsVolume(rms);

                // Ignore mic while muted, while socket closed, or while agent is speaking
                if (isMutedRef.current || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) {
                    return;
                }
                if (isPlayingQueueRef.current || Date.now() < vadCooldownUntilRef.current) {
                    return;
                }

                // Adaptive Ambient Noise Floor
                const onsetThresh = Math.max(0.015, noiseFloorRef.current * 2.8);
                const holdThresh = Math.max(0.009, noiseFloorRef.current * 1.8);
                if (rms < onsetThresh) {
                    noiseFloorRef.current = noiseFloorRef.current * 0.97 + rms * 0.03;
                }

                // Rolling pre-speech buffer (~340ms)
                preSpeechRingRef.current.push(new Float32Array(inputData));
                if (preSpeechRingRef.current.length > 4) {
                    preSpeechRingRef.current.shift();
                }

                // State 1: Idle listening for speech onset
                if (!isCapturingSpeechRef.current) {
                    if (rms > onsetThresh) {
                        onsetCandidateFramesRef.current = (onsetCandidateFramesRef.current || 0) + 1;
                        if (onsetCandidateFramesRef.current >= 2) {
                            isCapturingSpeechRef.current = true;
                            onsetCandidateFramesRef.current = 0;
                            speechFrameCountRef.current = 2;
                            silenceFrameCountRef.current = 0;
                            audioChunksRef.current = [];
                            for (const buf of preSpeechRingRef.current) {
                                audioChunksRef.current.push(buf);
                            }
                        }
                    } else {
                        onsetCandidateFramesRef.current = 0;
                    }
                }
                // State 2: Actively capturing speech
                else {
                    audioChunksRef.current.push(new Float32Array(inputData));
                    if (rms > holdThresh) {
                        speechFrameCountRef.current++;
                        silenceFrameCountRef.current = 0;
                    } else {
                        silenceFrameCountRef.current++;
                    }

                    // Silence boundary: ~0.95s (11 frames) or safety limit: 15s (175 frames)
                    if (silenceFrameCountRef.current >= 11 || speechFrameCountRef.current >= 175) {
                        if (audioChunksRef.current.length >= 5) {
                            const origSampleRate = audioCtx.sampleRate || 48000;
                            const wavBase64 = exportWav16k(audioChunksRef.current, origSampleRate);
                            if (wavBase64 && socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
                                socketRef.current.send(JSON.stringify({
                                    audio_base64: wavBase64,
                                    speaker: "piper"
                                }));
                            }
                        }
                        isCapturingSpeechRef.current = false;
                        audioChunksRef.current = [];
                        speechFrameCountRef.current = 0;
                        silenceFrameCountRef.current = 0;
                        onsetCandidateFramesRef.current = 0;
                    }
                }
            };

            // 5. Connect WebSocket to Real-Time Voice Agent Backend
            const wsUrl = resolveVoiceWsUrl(backendUrl);
            console.log("[VoiceAssistant] Connecting to Voice Agent:", wsUrl);
            const socket = new WebSocket(wsUrl);
            socketRef.current = socket;

            socket.onopen = () => {
                console.log("[VoiceAssistant] WebSocket connected!");
                setStatus("Connected");

                // Handshake
                socket.send(JSON.stringify({
                    type: "handshake",
                    client: "beas_web_react",
                    version: "2.0"
                }));

                // Start Session (Greets caller)
                socket.send(JSON.stringify({
                    type: "start_session"
                }));
            };

            socket.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    const msgType = data.type || data.event;

                    // Speech audio chunk received from Piper TTS
                    if (msgType === "audio_chunk" || (msgType === "media" && data.text)) {
                        if (data.text) {
                            setTranscripts(prev => {
                                const last = prev[prev.length - 1];
                                if (last && last.speaker === "ai") {
                                    return [...prev.slice(0, -1), { speaker: 'ai', text: `${last.text} ${data.text}`.trim() }];
                                }
                                return [...prev, { speaker: 'ai', text: data.text }];
                            });
                        }
                        const b64Audio = data.audio_base64 || (data.media && data.media.payload);
                        if (b64Audio) {
                            queueAudioChunk({ audio_base64: b64Audio });
                        }
                    }
                    // Speech transcribed by STT (IndicConformer / Parakeet)
                    else if (msgType === "stt_done") {
                        if (data.transcript && data.transcript.trim()) {
                            setTranscripts(prev => [...prev, { speaker: 'user', text: data.transcript.trim() }]);
                        }
                    }
                    // Immediate redirect event streamed from pipeline
                    else if (msgType === "redirect") {
                        const redirectTarget = normalizeRedirectTarget(data.redirect || data.target_link || data.reference_url);
                        if (redirectTarget) {
                            handleRedirect(redirectTarget);
                        }
                    }
                    // Turn completed: attach finalized target_link, redirect once, and show screen recommendations when confirmed
                    else if (msgType === "turn_done") {
                        const redirectTarget = normalizeRedirectTarget(data.redirect || data.target_link || data.reference_url);
                        if (Array.isArray(data.recommendations) && data.recommendations.length > 0) {
                            setActiveRecommendations(data.recommendations);
                        } else if (!data.has_recommendation_offer && redirectTarget) {
                            setActiveRecommendations([]);
                        }
                        if (redirectTarget) {
                            setTranscripts(prev => {
                                const last = prev[prev.length - 1];
                                if (last && last.speaker === "ai") {
                                    return [...prev.slice(0, -1), { ...last, targetLink: redirectTarget }];
                                }
                                if (data.full_response) {
                                    return [...prev, { speaker: 'ai', text: data.full_response, targetLink: redirectTarget }];
                                }
                                return prev;
                            });
                            handleRedirect(redirectTarget);
                        }
                    }
                } catch (e) {
                    console.error("[VoiceAssistant] Socket message handling error:", e);
                }
            };

            socket.onclose = () => {
                cleanupSession();
            };

            socket.onerror = (err) => {
                console.error("[VoiceAssistant] WebSocket connection error:", err);
                cleanupSession();
            };

        } catch (err) {
            console.error("[VoiceAssistant] Initialization error:", err);
            cleanupSession();
        }
    };

    const cleanupSession = () => {
        setStatus("Disconnected");
        setRmsVolume(0);
        if (socketRef.current) {
            if (socketRef.current.readyState === WebSocket.OPEN) {
                try {
                    socketRef.current.send(JSON.stringify({ type: "disconnect", reason: "client_closed" }));
                    socketRef.current.close();
                } catch (e) {}
            }
            socketRef.current = null;
        }
        if (micStreamRef.current) {
            micStreamRef.current.getTracks().forEach(track => track.stop());
            micStreamRef.current = null;
        }
        if (scriptNodeRef.current) {
            try { scriptNodeRef.current.disconnect(); } catch (e) {}
            scriptNodeRef.current = null;
        }
        if (audioCtxRef.current) {
            try { audioCtxRef.current.close(); } catch (e) {}
            audioCtxRef.current = null;
        }
        clearAudioQueue();
        if (xpathPollTimerRef.current) {
            clearTimeout(xpathPollTimerRef.current);
            xpathPollTimerRef.current = null;
        }
        isCapturingSpeechRef.current = false;
        audioChunksRef.current = [];
    };

    const toggleSession = () => {
        if (status === "Connected") {
            cleanupSession();
        } else {
            startSession();
        }
    };

    const handleOpenPanelWithFlight = () => {
        if (typeof window !== 'undefined' && window.location.pathname !== '/') {
            if (setActiveTab) setActiveTab('home');
            router.push('/');
        }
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
                    .aria-float-btn {
                        position: fixed;
                        bottom: 2rem;
                        right: 2rem;
                        width: 75px;
                        height: 75px;
                        border-radius: 50%;
                        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
                        border: 2px solid rgba(99, 102, 241, 0.4);
                        cursor: pointer;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.3);
                        z-index: 9999;
                        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, opacity 0.3s ease;
                        animation: aria-pulse 2.2s infinite;
                        padding: 0;
                        overflow: hidden;
                    }
                    .aria-float-btn:hover {
                        transform: scale(1.08);
                        border-color: rgba(99, 102, 241, 0.8);
                        box-shadow: 0 10px 35px rgba(99, 102, 241, 0.5);
                    }
                    
                    /* CSS-driven talking animation on Hover */
                    .aria-float-btn:hover .birds-svg .left-bird {
                        animation: left-talk 0.8s infinite ease-in-out;
                    }
                    .aria-float-btn:hover .birds-svg .right-bird {
                        animation: right-talk 0.9s infinite ease-in-out 0.1s;
                    }
                    .aria-float-btn:hover .birds-svg .n1 {
                        animation: note-pulse 1.2s infinite ease-out;
                        --ndx: -4px; --ndy: -10px;
                    }
                    .aria-float-btn:hover .birds-svg .n2 {
                        animation: note-pulse 1.4s infinite ease-out 0.4s;
                        --ndx: 0px; --ndy: -14px;
                    }
                    .aria-float-btn:hover .birds-svg .n3 {
                        animation: note-pulse 1.1s infinite ease-out 0.8s;
                        --ndx: 4px; --ndy: -8px;
                    }

                    /* Flying keyframes to top-right corner of website */
                    @keyframes fly-to-top-right {
                        0% {
                            transform: translate(-10px, calc(100vh - 8rem - 90px)) scale(0.8) rotate(-15deg);
                            opacity: 0.4;
                        }
                        20% {
                            transform: translate(-120px, calc(80vh - 80px)) scale(0.95) rotate(-25deg);
                            opacity: 0.8;
                        }
                        40% {
                            transform: translate(-160px, calc(55vh - 100px)) scale(1.2) rotate(-15deg);
                            opacity: 1;
                        }
                        65% {
                            transform: translate(-100px, calc(30vh - 80px)) scale(1.15) rotate(5deg);
                            opacity: 1;
                        }
                        85% {
                            transform: translate(-30px, 15px) scale(1.05) rotate(12deg);
                            opacity: 1;
                        }
                        100% {
                            transform: translate(0px, 0px) scale(1) rotate(0deg);
                            opacity: 1;
                        }
                    }
                    @keyframes fly-to-button-from-top-right {
                        0% {
                            transform: translate(0px, 0px) scale(1) rotate(0deg);
                            opacity: 1;
                        }
                        20% {
                            transform: translate(-30px, 15px) scale(1.05) rotate(15deg);
                            opacity: 1;
                        }
                        40% {
                            transform: translate(-100px, calc(30vh - 80px)) scale(1.15) rotate(25deg);
                            opacity: 1;
                        }
                        65% {
                            transform: translate(-160px, calc(55vh - 100px)) scale(1.2) rotate(10deg);
                            opacity: 1;
                        }
                        85% {
                            transform: translate(-120px, calc(80vh - 80px)) scale(0.95) rotate(-10deg);
                            opacity: 0.7;
                        }
                        100% {
                            transform: translate(-10px, calc(100vh - 8rem - 90px)) scale(0.8) rotate(0deg);
                            opacity: 0.1;
                        }
                    }
                    
                    @keyframes fly-flap-left {
                        0%, 100% { transform: scale(-1, 1) translateY(0); }
                        50% { transform: scale(-0.95, 0.75) translateY(-8px); }
                    }
                    @keyframes fly-flap-right {
                        0%, 100% { transform: scale(1, 1) translateY(0); }
                        50% { transform: scale(0.95, 0.75) translateY(-8px); }
                    }
                    .birds-fly-overlay .left-bird {
                        animation: fly-flap-left 0.11s infinite ease-in-out !important;
                    }
                    .birds-fly-overlay.close .left-bird {
                        animation: fly-flap-right 0.11s infinite ease-in-out !important;
                    }
                    .birds-fly-overlay .right-bird {
                        animation: fly-flap-right 0.11s infinite ease-in-out 0.03s !important;
                    }
                    .birds-fly-overlay.close .right-bird {
                        animation: fly-flap-left 0.11s infinite ease-in-out 0.03s !important;
                    }

                    .birds-fly-overlay {
                        position: fixed;
                        top: 1rem;
                        right: 1rem;
                        width: 120px;
                        height: 60px;
                        pointer-events: none;
                        z-index: 10000;
                    }
                    .birds-fly-overlay.open {
                        animation: fly-to-top-right 1.2s cubic-bezier(0.25, 1, 0.5, 1) forwards;
                    }
                    .birds-fly-overlay.close {
                        animation: fly-to-button-from-top-right 1.2s cubic-bezier(0.25, 1, 0.5, 1) forwards;
                    }
                `}</style>
                {/* Voice Agent Notification Speech Bubble */}
                <div style={{
                    position: 'fixed',
                    bottom: '7.8rem',
                    right: '1.5rem',
                    background: '#10b981',
                    color: 'white',
                    padding: '8px 16px',
                    borderRadius: '16px',
                    fontSize: '0.8rem',
                    fontWeight: 600,
                    boxShadow: '0 8px 24px rgba(16, 185, 129, 0.3)',
                    zIndex: 9999,
                    animation: 'tooltip-bounce 2s infinite ease-in-out',
                    pointerEvents: 'none',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    opacity: isAnimatingFlight ? 0 : 1,
                    transition: 'opacity 0.3s ease'
                }}>
                    <span style={{ display: 'inline-block', width: '6px', height: '6px', borderRadius: '50%', background: 'white', animation: 'pulse-white 1.2s infinite ease-in-out' }} />
                    Talk to Beas Voice Agent
                    <div style={{
                        position: 'absolute',
                        bottom: '-6px',
                        right: '2.2rem',
                        width: '0',
                        height: '0',
                        borderLeft: '6px solid transparent',
                        borderRight: '6px solid transparent',
                        borderTop: '6px solid #10b981'
                    }} />
                </div>

                <button 
                    className="aria-float-btn" 
                    onClick={handleOpenPanelWithFlight} 
                    title="Start AI Agent"
                    style={{
                        opacity: isAnimatingFlight ? 0 : 1,
                        pointerEvents: isAnimatingFlight ? 'none' : 'auto'
                    }}
                >
                    <BirdsIcon isAnimated={false} width="110px" height="110px" showBoth={false} />
                </button>

                {isAnimatingFlight && (
                    <div className={`birds-fly-overlay ${isAnimatingFlight}`}>
                        <BirdsIcon isAnimated={true} width="150px" height="75px" showBoth={true} />
                    </div>
                )}
            </>
        );
    }

    return (
        <>
            <div style={{
                position: 'fixed',
                bottom: '2rem',
                right: '2rem',
                width: '380px',
                maxWidth: 'calc(100vw - 40px)',
                background: 'rgba(30, 41, 59, 0.95)',
                backdropFilter: 'blur(16px)',
                color: '#f8fafc',
                borderRadius: '1.25rem',
                border: '1px solid rgba(255, 255, 255, 0.1)',
                boxShadow: '0 20px 50px rgba(0, 0, 0, 0.3)',
                zIndex: 9999,
                display: 'flex',
                flexDirection: 'column',
                fontFamily: 'inherit',
                padding: isMinimized ? '0.75rem 1.25rem' : '1.25rem',
                animation: 'fadeIn 0.25s ease-out',
                transform: `translate(${position.x}px, ${position.y}px)`,
                transition: isDragging ? 'none' : 'all 0.25s ease-out'
            }}>
                {/* Header */}
                <div 
                    onMouseDown={handleMouseDown}
                    style={{ 
                        display: 'flex', 
                        alignItems: 'center', 
                        justifyContent: 'space-between', 
                        marginBottom: isMinimized ? '0' : '1rem', 
                        borderBottom: isMinimized ? 'none' : '1px solid rgba(255, 255, 255, 0.08)', 
                        paddingBottom: isMinimized ? '0' : '0.75rem',
                        cursor: isDragging ? 'grabbing' : 'grab',
                        userSelect: 'none'
                    }}
                >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                        <span style={{ fontWeight: 600, fontSize: '0.95rem' }}>Beas AI Agent</span>
                        <div style={{
                            width: '8px',
                            height: '8px',
                            borderRadius: '50%',
                            background: status === "Connected" ? '#10b981' : status === "Connecting" ? '#f59e0b' : '#ef4444',
                            boxShadow: status === "Connected" ? '0 0 8px #10b981' : 'none'
                        }} />
                    </div>
                    
                    {/* Header Action Controls: Minimize & Close */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <button 
                            onClick={(e) => {
                                e.stopPropagation();
                                setIsMinimized(!isMinimized);
                            }}
                            title={isMinimized ? "Expand Panel" : "Minimize Panel"}
                            style={{
                                background: 'transparent',
                                border: 'none',
                                color: '#94a3b8',
                                cursor: 'pointer',
                                display: 'flex',
                                alignItems: 'center',
                                justifyContent: 'center',
                                padding: '4px',
                                borderRadius: '6px',
                                transition: 'all 0.2s'
                            }}
                            onMouseEnter={(e) => { e.currentTarget.style.color = '#f8fafc'; e.currentTarget.style.background = 'rgba(255, 255, 255, 0.1)'; }}
                            onMouseLeave={(e) => { e.currentTarget.style.color = '#94a3b8'; e.currentTarget.style.background = 'transparent'; }}
                        >
                            <Minus size={16} />
                        </button>

                        <button 
                            onClick={handleClosePanel}
                            title="Close Assistant"
                            style={{
                                background: 'transparent',
                                border: 'none',
                                color: '#ef4444',
                                cursor: 'pointer',
                                display: 'flex',
                                alignItems: 'center',
                                justifyContent: 'center',
                                padding: '4px',
                                borderRadius: '6px',
                                transition: 'all 0.2s'
                            }}
                            onMouseEnter={(e) => { e.currentTarget.style.color = '#f87171'; e.currentTarget.style.background = 'rgba(239, 68, 68, 0.15)'; }}
                            onMouseLeave={(e) => { e.currentTarget.style.color = '#ef4444'; e.currentTarget.style.background = 'transparent'; }}
                        >
                            <X size={18} />
                        </button>
                    </div>
                </div>
                
                {!isMinimized && (
                    <>
                        {/* Status indicator / visualizer */}
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem', fontSize: '0.8rem', color: '#94a3b8' }}>
                            <span>Status: <strong style={{ color: status === "Connected" ? '#34d399' : status === "Connecting" ? '#fbbf24' : '#f87171' }}>{status}</strong></span>
                            
                            {status === "Connected" && (
                                <div style={{ display: 'flex', gap: '3px', alignItems: 'center', height: '14px' }}>
                                    {[...Array(5)].map((_, i) => (
                                        <div key={i} style={{
                                            width: '3px',
                                            height: `${Math.max(4, rmsVolume * (i + 1) * 50)}px`,
                                            background: '#10b981',
                                            borderRadius: '1px',
                                            transition: 'height 0.1s ease'
                                        }} />
                                    ))}
                                </div>
                            )}
                        </div>

                        {/* Buttons */}
                        <div style={{ display: 'flex', gap: '0.75rem', marginBottom: '1rem' }}>
                            <button 
                                disabled={status !== "Connected"} 
                                onClick={() => setIsMuted(!isMuted)} 
                                style={{
                                    flex: 1, 
                                    padding: '0.65rem 1rem', 
                                    borderRadius: '0.5rem', 
                                    border: '1px solid rgba(255, 255, 255, 0.15)', 
                                    cursor: status === "Connected" ? 'pointer' : 'not-allowed',
                                    background: isMuted ? 'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)' : 'rgba(51, 65, 85, 0.8)', 
                                    color: 'white', 
                                    opacity: status === "Connected" ? 1 : 0.5,
                                    fontWeight: 600, 
                                    fontSize: '0.85rem',
                                    transition: 'transform 0.1s ease, background 0.2s ease',
                                    boxShadow: isMuted ? '0 4px 12px rgba(245, 158, 11, 0.2)' : 'none'
                                }}
                                onMouseDown={(e) => { if (status === "Connected") e.currentTarget.style.transform = 'scale(0.97)'; }}
                                onMouseUp={(e) => { if (status === "Connected") e.currentTarget.style.transform = 'scale(1)'; }}
                            >
                                {isMuted ? "🔊 Unmute Microphone" : "🔇 Mute Microphone"}
                            </button>
                        </div>

                        {/* Live Transcript Box */}
                        <div style={{ 
                            background: 'rgba(15, 23, 42, 0.6)', 
                            borderRadius: '0.75rem', 
                            height: '180px', 
                            display: 'flex', 
                            flexDirection: 'column', 
                            border: '1px solid rgba(255, 255, 255, 0.08)'
                        }}>
                            <div style={{ padding: '0.5rem 0.75rem', fontSize: '0.7rem', textTransform: 'uppercase', opacity: 0.4, borderBottom: '1px solid rgba(255, 255, 255, 0.08)', letterSpacing: '0.05em' }}>Live Transcript</div>
                            <div style={{ flex: 1, padding: '0.75rem', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                                {transcripts.length === 0 ? (
                                    <div style={{ textAlign: 'center', opacity: 0.35, fontSize: '0.8rem', fontStyle: 'italic', marginTop: '2.5rem' }}>
                                        Start speaking or type a message below.
                                    </div>
                                ) : (
                                    transcripts.map((t, idx) => (
                                        <div key={idx} style={{
                                            alignSelf: t.speaker === 'user' ? 'flex-end' : 'flex-start',
                                            maxWidth: '85%',
                                            padding: '0.4rem 0.6rem',
                                            borderRadius: '0.5rem',
                                            fontSize: '0.8rem',
                                            background: t.speaker === 'user' ? 'rgba(99, 102, 241, 0.25)' : 'rgba(255, 255, 255, 0.06)',
                                            border: t.speaker === 'user' ? '1px solid rgba(99, 102, 241, 0.3)' : '1px solid rgba(255, 255, 255, 0.08)'
                                        }}>
                                            <div style={{ fontSize: '0.6rem', opacity: 0.4, textTransform: 'uppercase', marginBottom: '0.15rem', fontWeight: 600 }}>
                                                {t.speaker === 'user' ? 'You' : 'Beas'}
                                            </div>
                                            {t.text}
                                            {t.speaker === 'ai' && t.targetLink && (
                                                <button
                                                    type="button"
                                                    onClick={() => handleRedirect(t.targetLink)}
                                                    style={{
                                                        display: 'block',
                                                        marginTop: '0.35rem',
                                                        padding: '0.18rem 0.45rem',
                                                        borderRadius: '0.35rem',
                                                        border: '1px solid rgba(99, 102, 241, 0.35)',
                                                        background: 'rgba(99, 102, 241, 0.16)',
                                                        color: '#a5b4fc',
                                                        fontSize: '0.68rem',
                                                        cursor: 'pointer',
                                                        textAlign: 'left',
                                                    }}
                                                    title={`Open ${t.targetLink}`}
                                                >
                                                    ↗ {t.targetLink.startsWith('xpath:') ? 'Show section on page' : t.targetLink}
                                                </button>
                                            )}
                                        </div>
                                    ))
                                )}
                                <div ref={messagesEndRef} />
                            </div>
                        </div>

                        {/* Text Input for Chat */}
                        <form onSubmit={handleTextSubmit} style={{ display: 'flex', gap: '0.5rem', marginTop: '0.75rem' }}>
                            <input 
                                type="text" 
                                value={textInput}
                                onChange={(e) => setTextInput(e.target.value)}
                                placeholder="Type a message..."
                                style={{
                                    flex: 1,
                                    padding: '0.55rem 0.75rem',
                                    borderRadius: '0.5rem',
                                    border: '1px solid rgba(255, 255, 255, 0.12)',
                                    background: 'rgba(15, 23, 42, 0.5)',
                                    color: '#f8fafc',
                                    fontSize: '0.8rem',
                                    outline: 'none',
                                    transition: 'border-color 0.2s',
                                    boxSizing: 'border-box'
                                }}
                            />
                            <button type="submit" style={{
                                padding: '0.55rem 1rem',
                                borderRadius: '0.5rem',
                                border: 'none',
                                background: 'linear-gradient(135deg, #6366f1 0%, #4f46e5 100%)',
                                color: '#ffffff',
                                fontWeight: 600,
                                fontSize: '0.8rem',
                                cursor: 'pointer',
                                boxShadow: '0 4px 10px rgba(99, 102, 241, 0.15)',
                                transition: 'transform 0.1s'
                            }}
                            onMouseDown={(e) => e.currentTarget.style.transform = 'scale(0.96)'}
                            onMouseUp={(e) => e.currentTarget.style.transform = 'scale(1)'}
                            >
                                Send
                            </button>
                        </form>
                    </>
                )}
            </div>

            {/* Stationary Mascot Birds in Top Right of Website */}
            <div style={{
                position: 'fixed',
                top: '1rem',
                right: '1rem',
                width: '150px',
                height: '75px',
                zIndex: 10000,
                pointerEvents: 'none'
            }}>
                <BirdsIcon isAnimated={status === "Connected"} width="155px" height="75px" />
            </div>

            {/* Full-screen Recommendation Showcase Overlay (details on screen, not agent chat) */}
            <RecommendationOverlay
                items={activeRecommendations}
                projects={projects}
                industries={industries}
                onSelect={(target) => {
                    setActiveRecommendations([]);
                    handleRedirect(target);
                }}
                onClose={() => setActiveRecommendations([])}
            />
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

            /* Talking active animation */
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
