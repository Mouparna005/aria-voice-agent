"use client";

import React, { useState, useEffect, useRef } from 'react';
import { Mic, X, Minus } from 'lucide-react';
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
    if (!rawUrl || rawUrl.includes("192.168.1.12")) {
        return "ws://127.0.0.1:8765/ws/voice-agent";
    }
    let norm = rawUrl.replace(/^http:\/\//, "ws://").replace(/^https:\/\//, "wss://");
    if (!norm.includes("/ws/voice-agent")) {
        norm = norm.replace(/\/+$/, "") + "/ws/voice-agent";
    }
    return norm;
}

export default function VoiceAssistant({ backendUrl = process.env.NEXT_PUBLIC_VOICE_AGENT_WS_URL || "wss://chatbot.beasconsultancy.com/ws/voice-agent", setActiveTab }) {
    const router = useRouter();
    const [status, setStatus] = useState("Disconnected"); // Disconnected, Connecting, Connected
    const [isMuted, setIsMuted] = useState(false);
    const [transcripts, setTranscripts] = useState([]); // [{ speaker: 'user'|'ai', text: '' }]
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
        { target: "/casestudy/ltsl-famd-esells", tab: "tsl-famd-esells" },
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
    const messagesEndRef = useRef(null);

    const audioQueueRef = useRef([]);
    const isPlayingAudioRef = useRef(false);
    const currentAudioRef = useRef(null);

    const queueAudio = (base64Wav) => {
        if (!base64Wav) return;
        audioQueueRef.current.push(base64Wav);
        if (!isPlayingAudioRef.current) {
            playNextInQueue();
        }
    };

    const playNextInQueue = () => {
        if (audioQueueRef.current.length === 0) {
            isPlayingAudioRef.current = false;
            setStatus("Connected");
            return;
        }

        isPlayingAudioRef.current = true;
        setStatus("Speaking...");
        const b64 = audioQueueRef.current.shift();
        const audio = new Audio("data:audio/wav;base64," + b64);
        currentAudioRef.current = audio;

        // Fallback safety timeout based on byte length so playback never gets stuck
        const approxDurationSec = Math.max(1, (b64.length * 0.75) / 44100) + 1.2;
        const safetyTimer = setTimeout(() => {
            if (currentAudioRef.current === audio) {
                currentAudioRef.current = null;
                playNextInQueue();
            }
        }, approxDurationSec * 1000);

        const onFinished = () => {
            clearTimeout(safetyTimer);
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
        if (currentAudioRef.current) {
            try {
                currentAudioRef.current.pause();
            } catch (e) {}
            currentAudioRef.current = null;
        }
        audioQueueRef.current = [];
        isPlayingAudioRef.current = false;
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

    const handleRedirect = (redirectTarget) => {
        if (!redirectTarget) return;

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
                if (xpathExpression.includes("Latest Blogs") || xpathExpression.includes("Esteemed Clients") || xpathExpression.includes("Technology Expertise") || xpathExpression.includes("World Class Services")) {
                    tab = "home";
                } else if (xpathExpression.includes("Case Studies")) {
                    tab = "cases";
                } else if (xpathExpression.includes("Cloud Consulting")) {
                    tab = "projects";
                } else if (xpathExpression.includes("IoT Smart Metering")) {
                    tab = "cases";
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
                // "services": "/services",
                "digital-transformation": "/services/digital-transformation",
                "application-development": "/services/application-development",
                "application-maintenance": "/services/application-maintenance",
                "analytics-and-ai": "/services/analytics-and-ai",
                "cloud-and-devops-services": "/services/cloud-and-devops-services",
                "cybersecurity": "/services/cybersecurity",
                "ui-ux": "/services/ui-ux",
                "professional-services": "/services/professional-services",


                "va-iq":"/casestudy/va-iq",
                "lender1":"/casestudy/lender1",
                "lender2":"/casestudy/lender2",
                "analytical-reporting-ntpc":"/casestudy/analytical-reporting-ntpc",
                "healthcare-visualization-tool":"/casestudy/healthcare-visualization-tool",
                "kyc-tata-metallics-pipe-ai":"/casestudy/kyc-tata-metallics-pipe-ai",
                "car-parking-application-lambert":"/casestudy/car-parking-application-lambert",
                "aris-raftar-loan-management":"/casestudy/aris-raftar-loan-management",
                "see-me-live-migration":"/casestudy/see-me-live-migration",
                "payment-gateway-netherlands":"/casestudy/payment-gateway-netherlands",
                "letter-guarantee-generation":"/casestudy/letter-guarantee-generation",
                // "federal-bank-pwc":"/casestudy/federal-bank-pwc",
                "reserve-bank-african-nation":"/casestudy/reserve-bank-african-nation",
                "tsl-famd-esells":"/casestudy/tsl-famd-esells",
                "royal-civil-service-commission-bhutan":"/casestudy/royal-civil-service-commission-bhutan",
                "etsc-lmc-software":"/casestudy/etsc-lmc-software",
                "stationdigital-musicvideo-streaming":"/casestudy/stationdigital-musicvideo-streaming",
                "insurance-company-app":"/casestudy/insurance-company-app",
                "development-live-streaming":"/casestudy/development-live-streaming",
                "part-pricing-application":"/casestudy/part-pricing-application",
                "senco-gold-appliation":"/casestudy/senco-gold-appliation",
                "mobile-money-wallet":"casestudy/mobile-money-wallet",
                "gym-management-system":"casestudy/gym-management-system",
                "alcohol-delivery-pincon-spirit":"casestudy/alcohol-delivery-pincon-spirit",
                "tracking-material-movement":"casestudy/tracking-material-movement",
                "kolkata-municipal-corporation-kmc":"casestudy/kolkata-municipal-corporation-kmc",
                "development-ecommerce-hhec":"casestudy/development-ecommerce-hhec",
                "development-corporate-portal-wipro":"casestudy/development-corporate-portal-wipro",
                "everlasting-testament-social":"casestudy/everlasting-testament-social",
                "ecommerce-craiglist-usa":"casestudy/ecommerce-craiglist-usa",
                "pc-chandra-jewelers-showrooms":"casestudy/pc-chandra-jewelers-showrooms",
                "luvo-yoga-meditation":"casestudy/luvo-yoga-meditation",
                "teacher-educators-hong-kong":"casestudy/teacher-educators-hong-kong",
                "food-ordering-usa":"casestudy/food-ordering-usa",
                "automation-guarding-system":"casestudy/automation-guarding-system",
                "management-engagement-mjunction":"casestudy/management-engagement-mjunction",
                "abp-ananda-portal":"casestudy/abp-ananda-portal",
                "bhel-application":"casestudy/bhel-application",
                "portolo-clinical-trial-portal":"casestudy/portolo-clinical-trial-portal",
                "suttarbanga-sambad":"casestudy/uttarbanga-sambad",
                "kolkata-municipal-corporation-dms":"casestudy/kolkata-municipal-corporation-dms",
                "optimized-production-planning":"casestudy/soptimized-production-planning",
                "bmc-car-parking":"casestudy/bmc-car-parking",
                "airline-saas-solution":"casestudy/airline-saas-solution",
                         
              
            };
            const targetPath = tabToPathMap[tab];

            // Helper to execute the actual element click and scroll
            const triggerXPathClick = () => {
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
                    } else {
                        console.warn("No element found for XPath:", xpathExpression);
                    }
                } catch (e) {
                    console.error("Invalid XPath evaluation:", e);
                }
            };

            // 3. Handle navigation or tab switching
            if (tab && setActiveTab) {
                setActiveTab(tab);
                setTimeout(triggerXPathClick, 300);
            } else if (targetPath && window.location.pathname !== targetPath) {
                // Navigate to the target page first client-side
                router.push(targetPath);
                // Allow page load and render to settle, then click
                setTimeout(triggerXPathClick, 1000);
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
                    "/industries": "industries",
                    "/services": "services",
                    "/blogs": "blogs",
                    "/casestudy/va-iq":"va-iq",
                };
                tab = urlTabMap[redirectTarget];
            }

            if (tab && setActiveTab) {
                setActiveTab(tab);
            }
            if (redirectTarget.startsWith("/")) {
                router.push(redirectTarget);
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
                setStatus("Thinking...");
                socketRef.current.send(JSON.stringify({
                    audio_base64: base64Audio,
                    language_code: "auto"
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

        if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
            setStatus("Thinking...");
            socketRef.current.send(JSON.stringify({
                text: msg,
                language_code: "auto"
            }));
        } else {
            setStatus("Connecting...");
            startSession(msg);
        }
    };

    const startSession = async (pendingTextMessage = null) => {
        setStatus("Connecting");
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

            let speechChunks = [];
            let preSpeechRing = [];
            let silenceFrames = 0;
            let userIsSpeaking = false;
            let ambientNoise = 0.004;
            let bargeInConsecutiveFrames = 0;
            let bargeInPendingChunks = [];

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

                if (isMutedRef.current) {
                    return;
                }

                const isSpeaking = isPlayingAudioRef.current;

                // Track ambient noise smoothly when quiet; keep baseline steady during playback
                if (!isSpeaking) {
                    ambientNoise = ambientNoise * 0.95 + rms * 0.05;
                }

                // Normal speech threshold when assistant is quiet
                const normalSpeechThreshold = Math.max(0.007, Math.min(0.022, ambientNoise * 2.2));
                // Higher threshold during playback to reject speaker bleed and ambient room noise
                const bargeInSpeechThreshold = Math.max(0.025, ambientNoise * 3.2);

                if (isSpeaking) {
                    // Assistant is currently answering.
                    // Background noise (typing, room echo, speaker bleed, brief clatter) is eliminated
                    // by requiring sustained speech (>= 3 consecutive frames, ~250ms) before interrupting.
                    if (rms >= bargeInSpeechThreshold) {
                        bargeInConsecutiveFrames++;
                        bargeInPendingChunks.push(new Float32Array(inputData));

                        if (bargeInConsecutiveFrames >= 3) {
                            // Genuine user speech interruption confirmed
                            clearAudioQueue();
                            userIsSpeaking = true;
                            speechChunks = [...preSpeechRing, ...bargeInPendingChunks];
                            bargeInPendingChunks = [];
                            bargeInConsecutiveFrames = 0;
                            silenceFrames = 0;
                            setStatus("Hearing you speak...");
                        }
                    } else {
                        // Transient noise or level below speech threshold: do not interrupt playback
                        bargeInConsecutiveFrames = 0;
                        bargeInPendingChunks = [];
                    }
                    return;
                }

                // AI is not speaking - normal speech handling
                bargeInConsecutiveFrames = 0;
                bargeInPendingChunks = [];

                if (rms >= normalSpeechThreshold) {
                    if (!userIsSpeaking) {
                        userIsSpeaking = true;
                        speechChunks = [...preSpeechRing];
                        setStatus("Hearing you speak...");
                    }
                    speechChunks.push(new Float32Array(inputData));
                    silenceFrames = 0;
                } else {
                    if (userIsSpeaking) {
                        speechChunks.push(new Float32Array(inputData));
                        silenceFrames++;
                        // ~750ms of silence marks end of speech turn
                        const SILENCE_FRAMES_LIMIT = 8;
                        if (silenceFrames >= SILENCE_FRAMES_LIMIT) {
                            userIsSpeaking = false;
                            silenceFrames = 0;

                            const totalSamples = speechChunks.reduce((acc, c) => acc + c.length, 0);
                            // 250ms minimum speech allows short words like "yes", "hi", "bengali"
                            if (totalSamples >= inRate * 0.25) {
                                setStatus("Processing voice...");
                                dispatchSpeechTurn(speechChunks, inRate);
                            } else {
                                setStatus("Connected");
                            }
                            speechChunks = [];
                        }
                    } else {
                        preSpeechRing.push(new Float32Array(inputData));
                        if (preSpeechRing.length > 5) {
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
                setStatus("Connected");
                if (pendingTextMessage) {
                    socket.send(JSON.stringify({
                        text: pendingTextMessage,
                        language_code: "auto"
                    }));
                } else {
                    socket.send(JSON.stringify({ type: "start_session" }));
                }
            };

            socket.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    if (data.type === "log") {
                        // Telemetry log
                    } else if (data.type === "stt_done") {
                        if (data.transcript && data.transcript.trim()) {
                            setTranscripts(prev => [...prev, { speaker: 'user', text: data.transcript.trim() }]);
                            setStatus("Thinking...");
                        }
                    } else if (data.type === "brain_step") {
                        setStatus("Thinking...");
                    } else if (data.type === "audio_chunk") {
                        setStatus("Speaking...");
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
                            queueAudio(data.audio_base64);
                        }
                    } else if (data.type === "turn_done" || data.type === "error") {
                        setTranscripts(prev => {
                            const last = prev[prev.length - 1];
                            if (last && last.turnActive) {
                                return [...prev.slice(0, -1), { ...last, turnActive: false }];
                            }
                            return prev;
                        });
                        setTimeout(() => {
                            if (!isPlayingAudioRef.current) {
                                setStatus("Connected");
                            }
                        }, 300);
                    } else if (data.event === "redirect" && data.redirect) {
                        handleRedirect(data.redirect);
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
        setStatus("Disconnected");
        setRmsVolume(0);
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
        if (typeof window !== 'undefined' && window.location.pathname !== '/') {
            if (setActiveTab) setActiveTab('home');
            router.push('/');
        }
        // Wake up audio context on explicit user gesture
        try {
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
                audioCtxRef.current = new AudioContextClass();
            }
            if (audioCtxRef.current && audioCtxRef.current.state === 'suspended') {
                audioCtxRef.current.resume();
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

                    /* Flying keyframes to top-right corner of website (realistic trajectory) */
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
                    
                    /* Flight flapping + squash-and-stretch simulation */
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
                    {/* Speech bubble arrow */}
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
                    {/* Minimize / Collapse Button */}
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

                    {/* Close Cross Button */}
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
                        <span>Status: <strong style={{ color: status.includes("Hearing") ? '#38bdf8' : status === "Connected" ? '#34d399' : status.includes("Thinking") || status.includes("Processing") || status.includes("Speaking") ? '#fbbf24' : '#f87171' }}>{status}</strong></span>
                        
                        {status !== "Disconnected" && (
                            <div style={{ display: 'flex', gap: '3px', alignItems: 'center', height: '16px' }} title={`Mic Level: ${(rmsVolume * 100).toFixed(1)}%`}>
                                {[...Array(5)].map((_, i) => (
                                    <div key={i} style={{
                                        width: '3px',
                                        height: `${Math.min(18, Math.max(3, rmsVolume * (i + 1) * 90))}px`,
                                        background: status.includes("Hearing") ? '#38bdf8' : status === "Speaking..." ? '#a855f7' : '#10b981',
                                        borderRadius: '1px',
                                        transition: 'height 0.08s ease'
                                    }} />
                                ))}
                            </div>
                        )}
                    </div>

                    {/* Action Button: Start / Reconnect or Mute */}
                    <div style={{ display: 'flex', gap: '0.75rem', marginBottom: '1rem' }}>
                        {status === "Disconnected" ? (
                            <button 
                                onClick={() => startSession()} 
                                style={{
                                    flex: 1, 
                                    padding: '0.65rem 1rem', 
                                    borderRadius: '0.5rem', 
                                    border: 'none', 
                                    cursor: 'pointer',
                                    background: 'linear-gradient(135deg, #10b981 0%, #059669 100%)', 
                                    color: 'white', 
                                    fontWeight: 600, 
                                    fontSize: '0.85rem',
                                    boxShadow: '0 4px 12px rgba(16, 185, 129, 0.25)',
                                    transition: 'transform 0.1s ease'
                                }}
                                onMouseDown={(e) => { e.currentTarget.style.transform = 'scale(0.97)'; }}
                                onMouseUp={(e) => { e.currentTarget.style.transform = 'scale(1)'; }}
                            >
                                🎙️ Start Microphone / Reconnect
                            </button>
                        ) : (
                            <button 
                                onClick={() => setIsMuted(!isMuted)} 
                                style={{
                                    flex: 1, 
                                    padding: '0.65rem 1rem', 
                                    borderRadius: '0.5rem', 
                                    border: '1px solid rgba(255, 255, 255, 0.15)', 
                                    cursor: 'pointer',
                                    background: isMuted ? 'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)' : 'rgba(51, 65, 85, 0.8)', 
                                    color: 'white', 
                                    fontWeight: 600, 
                                    fontSize: '0.85rem',
                                    transition: 'transform 0.1s ease, background 0.2s ease',
                                    boxShadow: isMuted ? '0 4px 12px rgba(245, 158, 11, 0.2)' : 'none'
                                }}
                                onMouseDown={(e) => { e.currentTarget.style.transform = 'scale(0.97)'; }}
                                onMouseUp={(e) => { e.currentTarget.style.transform = 'scale(1)'; }}
                            >
                                {isMuted ? "🔊 Unmute Microphone" : "🔇 Mute Microphone"}
                            </button>
                        )}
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

        {/* Stationary Birds in Top Right of Website */}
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
