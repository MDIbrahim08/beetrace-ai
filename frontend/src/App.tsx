import { useEffect, useRef, useState } from "react";
import { BeeCanvas } from "@/components/BeeCanvas";
import { BeeBrainHUD } from "@/components/BeeBrainHUD";
import { BeeBrainRL } from "@/lib/beeBrainRL";
import { AIComposer } from "@/components/ui/ai-composer";
import EdgeBlurMarqueeHero from "@/components/ui/edge-blur-marquee-hero";
import { LiquidGlass, LiquidGlassButton } from "@/components/ui/apple-tahoe-liquid-glass-button";

interface ScanResult {
  filename?: string;
  media_type?: "image" | "video" | "audio";
  media_url?: string;
  audio_url?: string;
  preview_gif_b64?: string;
  verdict?: string;
  risk_pct?: number;
  ai_summary?: string;
  evidence?: string[];
  face_b64?: string;
  gradcam_b64?: string;
  fft_b64?: string;
  ela_b64?: string;
}

function getSimpleVerdict(riskPct = 0) {
  if (riskPct >= 65) return { label: "LIKELY FAKE (Deepfake)", conf: `${riskPct.toFixed(1)}% Fake Confidence`, cls: "bg-red-100 text-red-700 border-red-200" };
  if (riskPct >= 50) return { label: "SUSPICIOUS (Review)", conf: `${riskPct.toFixed(1)}% Risk Score`, cls: "bg-amber-100 text-amber-800 border-amber-200" };
  const realConf = Math.max(0, 100 - riskPct).toFixed(1);
  return { label: "LIKELY REAL (Authentic)", conf: `${realConf}% Real Confidence`, cls: "bg-emerald-100 text-emerald-700 border-emerald-200" };
}

interface Message {
  role: "user" | "assistant";
  content: string;
  scan?: ScanResult;
}

const LEGACY_STORAGE_KEY = "beetrace_react_clean_v1";
const SESSION_ID_KEY = "beetrace_tab_session_id";

function getTabSessionKey(): string {
  try {
    // Purge legacy cross-session localStorage chat history so shared browsers never leak prior users' chats
    localStorage.removeItem(LEGACY_STORAGE_KEY);
    let sid = sessionStorage.getItem(SESSION_ID_KEY);
    if (!sid) {
      sid =
        typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
      sessionStorage.setItem(SESSION_ID_KEY, sid);
    }
    return `beetrace_chat_session_${sid}`;
  } catch {
    return "beetrace_chat_memory_only";
  }
}

function clearAllChatStorage(): void {
  try {
    localStorage.removeItem(LEGACY_STORAGE_KEY);
    const sid = sessionStorage.getItem(SESSION_ID_KEY);
    if (sid) sessionStorage.removeItem(`beetrace_chat_session_${sid}`);
    sessionStorage.removeItem(SESSION_ID_KEY);
  } catch {
    // ignore storage errors
  }
}

function toBase64(blob: Blob): Promise<string> {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res((r.result as string).split(",")[1]);
    r.onerror = rej;
    r.readAsDataURL(blob);
  });
}

function encodeWav16(samples: Float32Array, sampleRate = 16000): Blob {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([view], { type: "audio/wav" });
}

export default function App() {
  const sessionKeyRef = useRef<string>(getTabSessionKey());
  const [messages, setMessages] = useState<Message[]>(() => {
    try {
      const raw = sessionStorage.getItem(sessionKeyRef.current);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch {}
    return [];
  });
  const [activeScan, setActiveScan] = useState<ScanResult | undefined>();
  const [scanning, setScanning] = useState(false);
  const [brainHudOpen, setBrainHudOpen] = useState(false);
  const [xrayBrain, setXrayBrain] = useState(false);
  const [danceTrigger, setDanceTrigger] = useState(0);
  const brainRef = useRef(new BeeBrainRL());
  const [showVoice, setShowVoice] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState("");
  const feedBoxRef = useRef<HTMLDivElement>(null);

  // Silently wake the Render backend when the page opens so scans don't hit cold-start 504s
  useEffect(() => {
    const isProd =
      typeof window !== "undefined" &&
      !window.location.hostname.startsWith("localhost") &&
      window.location.hostname !== "127.0.0.1";
    if (isProd) {
      fetch("https://beetrace-ai-backend.onrender.com/health", { mode: "cors" }).catch(() => {});
    }
  }, []);

  useEffect(() => {
    try {
      // Strictly store only text-safe entries in per-tab sessionStorage (never localStorage)
      const safe = messages.slice(-30).map((m) => ({
        role: m.role,
        content: m.content,
        scan: m.scan
          ? {
              filename: m.scan.filename,
              media_type: m.scan.media_type,
              verdict: m.scan.verdict,
              risk_pct: m.scan.risk_pct,
              ai_summary: m.scan.ai_summary,
              evidence: m.scan.evidence?.slice(0, 6),
            }
          : undefined,
      }));
      sessionStorage.setItem(sessionKeyRef.current, JSON.stringify(safe));
    } catch {}
    if (feedBoxRef.current) {
      feedBoxRef.current.scrollTop = feedBoxRef.current.scrollHeight;
    }
  }, [messages, scanning]);

  const analyzeMedia = async (payload: { file_b64?: string; filename?: string; demo_key?: string }, label: string) => {
    setScanning(true);
    setMessages((m) => [...m, { role: "user", content: label }]);
    try {
      const approxBytes = payload.file_b64 ? payload.file_b64.length * 0.75 : 0;
      if (approxBytes > 48 * 1024 * 1024) {
        throw new Error("File is too large (max 48 MB). Please upload a shorter or compressed clip.");
      }
      // Route large videos (> 3.8 MB) directly to Render backend to bypass Netlify's 6 MB function body limit
      const isProd = typeof window !== "undefined" && !window.location.hostname.startsWith("localhost") && window.location.hostname !== "127.0.0.1";
      const analyzeUrl =
        isProd && payload.file_b64 && payload.file_b64.length > 5_000_000
          ? "https://beetrace-ai-backend.onrender.com/api/analyze"
          : "/api/analyze";
      const res = await fetch(analyzeUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const raw = await res.text();
      let data: ScanResult & { error?: string };
      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(`Server returned an unexpected response (HTTP ${res.status}).`);
      }
      if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
      setActiveScan(data);
      setMessages((m) => [...m, { role: "assistant", content: data.ai_summary || "Forensic scan complete.", scan: data }]);
    } catch (err: any) {
      setMessages((m) => [...m, { role: "assistant", content: "Error: " + (err?.message || "Scan failed") }]);
    } finally {
      setScanning(false);
    }
  };

  const handleSend = async (text: string, files: File[]) => {
    if (files.length > 0) {
      for (const file of files) {
        const b64 = await toBase64(file);
        await analyzeMedia({ file_b64: b64, filename: file.name }, text || `Analyze ${file.name}`);
      }
      return;
    }
    if (!text) return;
    setScanning(true);
    setMessages((m) => [...m, { role: "user", content: text }]);
    try {
      const recentHistory = messages.slice(-6).map((m) => ({
        role: m.role,
        content: m.content,
      }));
      const scanCtx = activeScan
        ? {
            filename: activeScan.filename,
            media_type: activeScan.media_type,
            verdict: activeScan.verdict,
            risk_pct: activeScan.risk_pct,
            evidence: activeScan.evidence?.slice(0, 6),
          }
        : undefined;
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          history: recentHistory,
          active_scan: scanCtx,
        }),
      });
      const data = await res.json();
      setMessages((m) => [...m, { role: "assistant", content: data.reply || data.error || "No response." }]);
    } catch (err: any) {
      setMessages((m) => [...m, { role: "assistant", content: "Error: " + (err?.message || "Chat failed") }]);
    } finally {
      setScanning(false);
    }
  };

  const handleWebcam = async () => {
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true });
      const video = document.createElement("video");
      video.srcObject = stream;
      await video.play();
      const c = document.createElement("canvas");
      c.width = video.videoWidth || 480;
      c.height = video.videoHeight || 360;
      c.getContext("2d")?.drawImage(video, 0, 0);
      video.srcObject = null;
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, "image/png"));
      if (!blob) return;
      const b64 = await toBase64(blob);
      await analyzeMedia({ file_b64: b64, filename: "webcam_capture.png" }, "Live Webcam Capture");
    } catch (err: any) {
      setMessages((m) => [...m, { role: "assistant", content: "Webcam unavailable: " + err.message }]);
    } finally {
      stream?.getTracks().forEach((t) => t.stop());
    }
  };

  const recordLiveMic = async () => {
    setLiveTranscript("");
    let recognition: any = null;
    let heard = "";
    try {
      const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
      if (SR) {
        recognition = new SR();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = "en-US";
        recognition.onresult = (ev: any) => {
          heard = Array.from(ev.results).map((r: any) => r[0].transcript).join(" ").trim();
          setLiveTranscript(heard);
        };
        recognition.start();
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext({ sampleRate: 16000 });
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];
      proc.onaudioprocess = (ev) => chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      src.connect(proc);
      proc.connect(ctx.destination);
      await new Promise((r) => setTimeout(r, 3000));
      proc.disconnect();
      src.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      void ctx.close().catch(() => {});
      if (recognition) { try { recognition.stop(); } catch {} }
      const len = chunks.reduce((a, b) => a + b.length, 0);
      const merged = new Float32Array(len);
      let off = 0;
      for (const ch of chunks) {
        merged.set(ch, off);
        off += ch.length;
      }
      const wav = encodeWav16(merged, 16000);
      const b64 = await toBase64(wav);
      setShowVoice(false);
      const label = heard ? `Live Mic: "${heard}"` : "Live 3s Microphone Check";
      setLiveTranscript("");
      await analyzeMedia({ file_b64: b64, filename: "live_mic_3s.wav" }, label);
    } catch (err: any) {
      if (recognition) { try { recognition.stop(); } catch {} }
      setShowVoice(false);
      setLiveTranscript("");
      setMessages((m) => [...m, { role: "assistant", content: "Microphone unavailable: " + err.message }]);
    }
  };

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(messages, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "beetrace_forensics.json";
    a.click();
  };

  return (
    <div className="w-full overflow-x-hidden bg-[#e7e3fb] text-[#0d0b1a]" style={{ fontFamily: '"Poppins", system-ui, sans-serif' }}>
      {/* Minimal Fixed Nav */}
      <nav className="pointer-events-none fixed inset-x-0 top-0 z-40 flex items-center px-[clamp(18px,3.2vw,46px)] pt-5">
        <a href="#top" className="pointer-events-auto mr-12 grid size-10 place-items-center text-[#0d0b1a]" aria-label="Home">
          <svg viewBox="0 0 40 40" fill="currentColor" className="size-9 transition-transform duration-500 hover:rotate-90">
            <path d="M20 0c1.2 11.5 8.5 18.8 20 20-11.5 1.2-18.8 8.5-20 20-1.2-11.5-8.5-18.8-20-20C11.5 18.8 18.8 11.5 20 0z" />
          </svg>
        </a>
        <div className="pointer-events-auto hidden gap-12 text-[15.5px] text-[#0d0b1a] md:flex">
          <a href="#about" className="hover:opacity-70">Inside the Scan</a>
          <a href="#sees" className="hover:opacity-70">What the Bee Sees</a>
        </div>
        <LiquidGlassButton
          size="sm"
          interactive
          onClick={() => document.getElementById("detector")?.scrollIntoView({ behavior: "smooth" })}
          className="pointer-events-auto ml-auto text-[#0d0b1a]"
        >
          AI Detector &rarr;
        </LiquidGlassButton>
      </nav>

      {/* 3D Bee (scroll-driven across upper sections, perches in corner in #detector, flies & plays in real time with RL neural brain) */}
      <BeeCanvas
        scanning={scanning}
        xray={xrayBrain}
        brainRef={brainRef}
        danceTrigger={danceTrigger}
        onBeeClick={() => setBrainHudOpen(true)}
      />

      {/* Real-Time Bee Brain & RL Lab HUD (opens during scan or when toggled / clicked) */}
      {(brainHudOpen || scanning) ? (
        <BeeBrainHUD
          brainRef={brainRef}
          scanning={scanning}
          xray={xrayBrain}
          onToggleXray={() => setXrayBrain((v) => !v)}
          onReward={(r) => {
            brainRef.current.reinforce(r);
            if (r > 0) setDanceTrigger((n) => n + 1);
          }}
          onDance={() => setDanceTrigger((n) => n + 1)}
          onClose={() => setBrainHudOpen(false)}
        />
      ) : (
        <LiquidGlassButton
          size="xs"
          refraction={6}
          interactive
          onClick={() => setBrainHudOpen(true)}
          className="fixed bottom-5 left-5 z-40 font-['Poppins',system-ui,sans-serif] font-semibold tracking-tight text-[#0d0b1a] antialiased"
        >
          Bee Brain · RL
        </LiquidGlassButton>
      )}

      {/* HERO */}
      <section
        id="top"
        className="relative h-screen min-h-screen overflow-hidden"
        style={{
          background: '#e4e0fa url("https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20261016_130303_301c35dd-e2d1-4b40-a396-2b53f884d787.png") center/cover no-repeat',
        }}
      >
        <h1 className="absolute inset-x-0 top-[15.5vh] z-[2] text-center text-[clamp(42px,6.25vw,112px)] font-extrabold leading-[1.04] tracking-[-0.035em] text-[#0d0b1a]">
          See through every
          <br />
          synthetic frame
        </h1>
        <img
          src="/assets/comp_hero.jpg"
          alt=""
          className="pointer-events-none absolute -bottom-[20vw] -left-[12vw] z-[1] w-[clamp(360px,54vw,860px)] rounded-full mix-blend-multiply"
        />
        <LiquidGlass
          material="regular"
          refraction={22}
          className="absolute right-[clamp(24px,6.5vw,120px)] top-[56vh] z-[2] w-[min(310px,82vw)] rounded-[26px] p-6"
        >
          <p className="text-[clamp(15px,1.4vw,19px)] leading-snug text-[#4a4568]">
            Detect deepfake images, video, and audio in real time with our forensic bee investigator
          </p>
          <LiquidGlassButton
            size="sm"
            interactive
            onClick={() => document.getElementById("detector")?.scrollIntoView({ behavior: "smooth" })}
            className="mt-6 text-[#0d0b1a]"
          >
            Launch Detector &rarr;
          </LiquidGlassButton>
        </LiquidGlass>
      </section>

      {/* SECTION 01 */}
      <section id="about" className="relative h-screen min-h-screen overflow-hidden bg-gradient-to-b from-[#e4e0fa] to-[#ece9fc]">
        <div className="pointer-events-none absolute -left-[6vw] top-[12vh] grid h-[clamp(300px,36vw,540px)] w-[clamp(300px,36vw,540px)] place-items-center">
          <div className="relative h-[62%] w-[62%]">
            <div className="absolute inset-0 -translate-x-[10%] -translate-y-[8%] -rotate-12 rounded-[38px] border border-white/85 bg-white/50 shadow-2xl backdrop-blur-xl" />
            <div className="absolute inset-0 translate-x-[4%] translate-y-[4%] -rotate-3 rounded-[38px] border border-white/75 bg-[#cfc6f6]/65 shadow-xl backdrop-blur-lg" />
            <div className="absolute inset-0 translate-x-[14%] translate-y-[14%] rotate-6 rounded-[38px] border border-white/90 bg-white/40 shadow-lg backdrop-blur-xl" />
          </div>
        </div>
        <div className="absolute left-[6vw] top-[50vh] text-[clamp(110px,15vw,250px)] font-semibold leading-[0.8] tracking-[-0.06em] text-[#cfc6f6]">
          01
        </div>
        <div className="absolute left-[50vw] top-[38vh] w-[min(520px,44vw)] max-md:inset-x-5 max-md:top-auto max-md:bottom-12 max-md:w-auto">
          <h2 className="text-[clamp(30px,3.4vw,56px)] font-bold leading-[1.12] tracking-[-0.02em]">
            Explore this<br />Universe of<br />Deepfake Forensics
          </h2>
          <p className="mt-5 max-w-[420px] text-[clamp(13.5px,1.05vw,16px)] leading-relaxed text-[#4a4568]">
            Every frame is inspected by our HybridForensicNet (EfficientNetV2-S + ViT-B/16) across spatial, frequency, and temporal dimensions—achieving 99.00% accuracy and 0.9976 ROC-AUC.
          </p>
        </div>
      </section>

      {/* SECTION 02 (DARK) */}
      <section
        id="access"
        className="relative h-screen min-h-screen overflow-hidden text-white"
        style={{
          background: '#3a1f8c url("https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20261017_132814_c3d2b090-c27d-49d1-8107-66d0cfa216c2.png") center/cover no-repeat',
        }}
      >
        <div className="absolute left-[6vw] top-[22vh] w-[min(500px,46vw)] max-md:inset-x-5 max-md:w-auto">
          <div className="text-[clamp(110px,15vw,250px)] font-semibold leading-[0.8] tracking-[-0.06em] text-[#d6cbff]/55">02</div>
          <h2 className="mt-5 text-[clamp(30px,3.4vw,56px)] font-bold leading-[1.12] tracking-[-0.02em]">
            Inspect Live<br />Media &amp; Audio
          </h2>
          <p className="mt-5 max-w-[420px] text-[clamp(13.5px,1.05vw,16px)] leading-relaxed text-[#f0eaff]/85">
            Upload images, video, or audio—or use Live Mic and Webcam—for instant ELA splicing maps, EXIF/C2PA provenance, and SOC playbooks.
          </p>
        </div>
        <img
          src="/assets/comp_s2.jpg"
          alt=""
          className="pointer-events-none absolute -bottom-[16vw] -right-[6vw] w-[clamp(320px,42vw,720px)] rounded-full mix-blend-screen"
        />
      </section>

      {/* SECTION 03 */}
      <section className="relative h-screen min-h-screen overflow-hidden bg-gradient-to-b from-[#ece9fc] to-[#e7e3fb]">
        <img
          src="/assets/comp_s3.jpg"
          alt=""
          className="pointer-events-none absolute -left-[8vw] top-[8vh] w-[clamp(320px,40vw,680px)] rounded-full mix-blend-multiply"
        />
        <div className="absolute left-[54vw] top-[26vh] w-[min(500px,40vw)] max-md:inset-x-5 max-md:top-auto max-md:bottom-12 max-md:w-auto">
          <div className="text-[clamp(110px,15vw,250px)] font-semibold leading-[0.8] tracking-[-0.06em] text-[#cfc6f6]">03</div>
          <h2 className="mt-6 text-[clamp(30px,3.4vw,56px)] font-bold leading-[1.12] tracking-[-0.02em]">
            Verify and<br />Trust Every Signal
          </h2>
          <p className="mt-5 max-w-[420px] text-[clamp(13.5px,1.05vw,16px)] leading-relaxed text-[#4a4568]">
            Backed by Groq &amp; OpenRouter LLM Forensic Analysts, temporal landmark tracking, and spectral vocoder detection to catch what the human eye misses.
          </p>
        </div>
      </section>

      {/* SECTION 04: AI COMPOSER (1st image exact look) */}
      <section id="detector" className="relative flex min-h-dvh w-full flex-col items-center justify-center overflow-hidden bg-[#f7f5f8]">
      {/* Soft Pink & Blue Brushwork Background (exact 1st image look) */}
      <div aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden">
        <div
          className="absolute -left-[10%] top-[8%] h-[320px] w-[70vw] -rotate-12 rounded-full opacity-55 blur-[70px]"
          style={{ background: "linear-gradient(90deg, #ff9ec6, #ffb7d6)" }}
        />
        <div
          className="absolute right-[-8%] top-[4%] h-[300px] w-[65vw] rotate-12 rounded-full opacity-55 blur-[72px]"
          style={{ background: "linear-gradient(90deg, #8fc3ff, #a8d4ff)" }}
        />
        <div
          className="absolute bottom-[4%] left-[12%] h-[280px] w-[62vw] rounded-full opacity-45 blur-[70px]"
          style={{ background: "linear-gradient(90deg, #c5b4ff, #ff9ec6)" }}
        />
      </div>

      {/* Clean Chat Feed (only shown once user sends something) */}
      {messages.length > 0 && (
        <div ref={feedBoxRef} className="relative z-20 mb-6 max-h-[58vh] w-full max-w-[660px] space-y-3 overflow-y-auto px-4">
          {messages.map((m, i) => (
            <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-[80%] rounded-[22px] px-5 py-3.5 text-[14.5px] leading-[1.6] shadow-sm ${
                  m.role === "user"
                    ? "rounded-br-md bg-[#111] text-white"
                    : "rounded-bl-md border border-black/5 bg-white/95 text-[#171522] backdrop-blur-md"
                }`}
              >
                {m.scan && (() => {
                  const sv = getSimpleVerdict(m.scan.risk_pct ?? 0);
                  const maps = [
                    { b64: m.scan.face_b64, label: "Face Crop" },
                    { b64: m.scan.gradcam_b64, label: "Grad-CAM Attention" },
                    { b64: m.scan.fft_b64, label: "DCT Frequency" },
                    { b64: m.scan.ela_b64, label: "ELA Splicing" },
                  ].filter((x) => x.b64);
                  return (
                    <div className="mb-3 space-y-2.5 border-b border-black/10 pb-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className={`rounded-full border px-2.5 py-0.5 text-xs font-bold ${sv.cls}`}>
                          {sv.label}
                        </span>
                        <span className="text-xs font-semibold text-zinc-700">
                          {sv.conf} <span className="font-normal text-zinc-400">· Risk {m.scan.risk_pct}%</span>
                        </span>
                      </div>
                      {(m.scan.preview_gif_b64 || m.scan.media_url || m.scan.audio_url) && (
                        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-black/10 bg-zinc-50/90 p-2">
                          {m.scan.preview_gif_b64 && (
                            <div className="overflow-hidden rounded-lg border border-black/10 bg-black">
                              <img
                                src={`data:image/gif;base64,${m.scan.preview_gif_b64}`}
                                alt="Video preview"
                                className="h-24 w-24 object-cover"
                              />
                            </div>
                          )}
                          {!m.scan.preview_gif_b64 && m.scan.media_type === "image" && m.scan.media_url && (
                            <div className="overflow-hidden rounded-lg border border-black/10 bg-black">
                              <img
                                src={m.scan.media_url}
                                alt="Sample preview"
                                className="h-24 w-24 object-cover"
                              />
                            </div>
                          )}
                          {(m.scan.media_type === "audio" && m.scan.media_url) && (
                            <audio controls src={m.scan.media_url} className="h-9 max-w-[260px]" />
                          )}
                          {m.scan.audio_url && (
                            <div className="flex flex-col gap-1">
                              <span className="text-[10px] font-medium text-zinc-500">Video Audio Track</span>
                              <audio controls src={m.scan.audio_url} className="h-8 max-w-[240px]" />
                            </div>
                          )}
                        </div>
                      )}

                      {maps.length > 0 && (
                        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                          {maps.map((mp) => (
                            <div key={mp.label} className="overflow-hidden rounded-xl border border-black/10 bg-white">
                              <img
                                src={`data:image/png;base64,${mp.b64}`}
                                alt={mp.label}
                                className="h-24 w-full object-cover"
                              />
                              <div className="px-1.5 py-1 text-center text-[10.5px] font-medium text-zinc-600">
                                {mp.label}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      {m.scan.evidence && m.scan.evidence.length > 0 && (
                        <ul className="space-y-0.5 text-[11.5px] text-zinc-600">
                          {m.scan.evidence.slice(0, 3).map((ev, idx) => (
                            <li key={idx}>• {ev}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  );
                })()}
                <div className="space-y-1.5 whitespace-pre-wrap text-left">
                  {m.content
                    .replace(/<br\s*\/?>/gi, "\n")
                    .replace(/\*\*/g, "")
                    .replace(/^\s*\|?[\s:\-]+\|[\s:\-\|]*$/gm, "")
                    .replace(/\|/g, " · ")
                    .replace(/^[ \t]*-{3,}[ \t]*$/gm, "")
                    .replace(/\n{3,}/g, "\n\n")
                    .trim()}
                </div>
              </div>
            </div>
          ))}
          {scanning && <div className="text-center text-xs font-medium text-zinc-500">Analyzing…</div>}
        </div>
      )}

      {/* Glyph Mound Voice Input */}
      {/* Exact White Pill AI Composer (with inline voice bars + real speech transcription) */}
      <AIComposer
        scanning={scanning}
        listening={showVoice}
        liveTranscript={liveTranscript}
        onSend={handleSend}
        onRunDemo={(demoKey, label) => analyzeMedia({ demo_key: demoKey }, `Demo Sample: ${label}`)}
        onMicToggle={() => {
          if (!showVoice) {
            setShowVoice(true);
            void recordLiveMic();
          } else {
            setShowVoice(false);
          }
        }}
        onWebcam={handleWebcam}
        onNewChat={() => {
          clearAllChatStorage();
          sessionKeyRef.current = getTabSessionKey();
          setMessages([]);
          setActiveScan(undefined);
        }}
        onExportJson={exportJson}
        onClearStorage={() => {
          clearAllChatStorage();
          sessionKeyRef.current = getTabSessionKey();
          setMessages([]);
          setActiveScan(undefined);
        }}
      />
      </section>

      {/* What the Bee Sees — Edge Blur WebGL Marquee */}
      <section id="sees" className="h-screen min-h-[640px] w-full">
        <EdgeBlurMarqueeHero
          rowImages={[
            [
              { src: "/assets/frame_1.jpg", alt: "Spatial Texture Drift" },
              { src: "/assets/frame_2.jpg", alt: "Chromatic Boundary" },
              { src: "/assets/frame_3.jpg", alt: "Corneal Specular Check" },
              { src: "/assets/frame_4.jpg", alt: "Temporal Coherence" },
            ],
            [
              { src: "/assets/frame_5.jpg", alt: "Error Level Splicing" },
              { src: "/assets/frame_6.jpg", alt: "EXIF & C2PA Provenance" },
              { src: "/assets/comp_hero.jpg", alt: "Forensic Lens" },
              { src: "/assets/bee_logo.jpg", alt: "BeeTrace 3D" },
            ],
            [
              { src: "/assets/comp_s2.jpg", alt: "Spectral Harmonics" },
              { src: "/assets/comp_s3.jpg", alt: "Sculpted Mesh" },
              { src: "/assets/frame_tall.jpg", alt: "Reference Plate" },
              { src: "/assets/frame_1.jpg", alt: "HybridForensicNet" },
            ],
          ]}
          headline="What the Bee Sees"
          subheadline="Three endless streams of spatial textures, corneal reflections, and frequency residuals—drag any row to inspect."
          buttonText="Inspect Media ↑"
          onButtonClick={() => document.getElementById("detector")?.scrollIntoView({ behavior: "smooth" })}
          background="#FFFFFF"
          headlineColor="#0E0F12"
          subheadlineColor="#4A4D55"
          buttonColor="#0E0F12"
          buttonTextColor="#FFFFFF"
        />
      </section>
    </div>
  );
}
