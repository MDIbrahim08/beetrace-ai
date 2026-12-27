import { useEffect, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent } from "react";

const I = (d: string, cls = "size-4") => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className={cls} aria-hidden="true">
    <path d={d} />
  </svg>
);
const ArrowUp = ({ className }: { className?: string; strokeWidth?: number }) => I("M12 19V5M5 12l7-7 7 7", className);
const Camera = ({ className }: { className?: string }) => I("M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2zM12 13a4 4 0 1 0 0-0.01", className);
const Check = ({ className }: { className?: string }) => I("M20 6L9 17l-5-5", className);
const ChevronUp = ({ className }: { className?: string }) => I("M18 15l-6-6-6 6", className);
const Download = ({ className }: { className?: string }) => I("M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3", className);
const FileText = ({ className }: { className?: string }) => I("M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M16 13H8M16 17H8", className);
const Mic = ({ className }: { className?: string; strokeWidth?: number }) => I("M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3zM19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8", className);
const Plus = ({ className }: { className?: string; strokeWidth?: number }) => I("M12 5v14M5 12h14", className);
const RotateCcw = ({ className }: { className?: string }) => I("M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5", className);
const Trash2 = ({ className }: { className?: string }) => I("M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2", className);
const X = ({ className }: { className?: string }) => I("M18 6L6 18M6 6l12 12", className);

export interface AIComposerProps {
  onSend: (text: string, files: File[], model: string) => void;
  onRunDemo: (demoKey: string, label: string) => void;
  onMicToggle: () => void;
  onWebcam: () => void;
  onNewChat: () => void;
  onExportJson: () => void;
  onClearStorage: () => void;
  scanning?: boolean;
  listening?: boolean;
  liveTranscript?: string;
}

const PROMPTS = [
  "Upload a portrait to inspect for deepfakes",
  "Drop a video to check temporal lip-sync",
  "Tap the mic to analyze live voice",
  "Ask about ELA splicing or EXIF provenance",
];

const MODELS = [
  { name: "HybridForensicNet", note: "EfficientNetV2-S + ViT-B/16 (99.0%)" },
  { name: "Spatial + ELA", note: "Compression & pixel-seam forensics" },
  { name: "Audio Spectral", note: "Mel-spectrogram vocoder check" },
];

type Attachment = { id: number; file: File; url?: string };

const formatSize = (b: number) =>
  b < 1024 ? `${b} B` : b < 1048576 ? `${Math.round(b / 1024)} KB` : `${(b / 1048576).toFixed(1)} MB`;

export function AIComposer({
  onSend,
  onRunDemo,
  onMicToggle,
  onWebcam,
  onNewChat,
  onExportJson,
  onClearStorage,
  scanning = false,
  listening = false,
  liveTranscript = "",
}: AIComposerProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const nextId = useRef(0);

  const [text, setText] = useState("");
  const [files, setFiles] = useState<Attachment[]>([]);
  const [hover, setHover] = useState(false);
  const [focus, setFocus] = useState(false);
  const [promptIdx, setPromptIdx] = useState(0);
  const [model, setModel] = useState(MODELS[0].name);
  const [menu, setMenu] = useState(false);

  const hasText = text.trim().length > 0;
  const big = hover || focus || listening || menu || hasText || files.length > 0;

  useEffect(() => {
    if (hasText || listening) return;
    const t = setInterval(() => setPromptIdx((p) => (p + 1) % PROMPTS.length), 3000);
    return () => clearInterval(t);
  }, [hasText, listening]);

  const addFiles = (e: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(e.target.files ?? []).map((file) => ({
      id: nextId.current++,
      file,
      url: file.type.startsWith("image/") ? URL.createObjectURL(file) : undefined,
    }));
    setFiles((f) => [...f, ...picked]);
    e.target.value = "";
    inputRef.current?.focus();
  };

  const removeFile = (id: number) => {
    setFiles((f) => {
      const gone = f.find((a) => a.id === id);
      if (gone?.url) URL.revokeObjectURL(gone.url);
      return f.filter((a) => a.id !== id);
    });
  };

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if ((!hasText && !files.length) || scanning) return;
    onSend(text.trim(), files.map((a) => a.file), model);
    setText("");
    files.forEach((a) => a.url && URL.revokeObjectURL(a.url));
    setFiles([]);
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      if (menu) setMenu(false);
      else inputRef.current?.blur();
    }
  };

  const action = hasText || files.length ? "send" : "mic";

  return (
    <div className="relative z-20 w-full flex justify-center" onKeyDown={onKeyDown}>
      {menu && <div className="fixed inset-0 z-10" onClick={() => setMenu(false)} />}

      <form
        onSubmit={submit}
        className="relative z-20 transition-all duration-300 ease-out"
        style={{ width: big ? "min(94vw, 660px)" : "min(92vw, 560px)" }}
      >
        <div
          onMouseEnter={() => setHover(true)}
          onMouseLeave={() => setHover(false)}
          onClick={() => inputRef.current?.focus()}
          className="relative cursor-text bg-white transition-all duration-300"
          style={{
            borderRadius: big ? 26 : 30,
            padding: big ? 12 : 8,
            boxShadow: big
              ? "0 0 0 1px rgb(0 0 0 / 0.05), 0 2px 4px rgb(0 0 0 / 0.04), 0 28px 56px -18px rgb(0 0 0 / 0.24)"
              : "0 0 0 1px rgb(0 0 0 / 0.05), 0 1px 2px rgb(0 0 0 / 0.04), 0 12px 28px -12px rgb(0 0 0 / 0.16)",
          }}
        >
          {files.length > 0 && (
            <ul className="flex flex-wrap gap-2 px-1 pb-2">
              {files.map((a) => (
                <li
                  key={a.id}
                  className="flex h-11 max-w-[220px] items-center gap-2.5 rounded-2xl bg-[#f3f3f1] pr-2 pl-1.5"
                >
                  {a.url ? (
                    <img src={a.url} alt="" className="size-8 rounded-[10px] object-cover" />
                  ) : (
                    <span className="grid size-8 place-items-center rounded-[10px] bg-white">
                      <FileText className="size-4 text-[#555]" />
                    </span>
                  )}
                  <span className="min-w-0 leading-tight">
                    <span className="block truncate text-[13px] font-medium text-[#111]">{a.file.name}</span>
                    <span className="block text-[11px] text-[#888]">{formatSize(a.file.size)}</span>
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      removeFile(a.id);
                    }}
                    className="grid size-6 shrink-0 cursor-pointer place-items-center rounded-full text-[#888] hover:bg-white hover:text-[#111]"
                  >
                    <X className="size-3.5" />
                  </button>
                </li>
              ))}
            </ul>
          )}

          <div
            className="grid items-center gap-x-2"
            style={{
              gridTemplateColumns: "auto auto 1fr auto",
              gridTemplateAreas: big ? '"input input input input" "plus menu . action"' : '"plus input input action"',
              rowGap: big ? 10 : 0,
            }}
          >
            {/* Input + cycling placeholder / live speech transcript */}
            <div className="relative min-w-0" style={{ gridArea: "input" }}>
              <input
                ref={inputRef}
                value={listening && liveTranscript ? liveTranscript : text}
                onChange={(e) => setText(e.target.value)}
                onFocus={() => setFocus(true)}
                onBlur={() => setFocus(false)}
                aria-label="Message"
                autoComplete="off"
                className="relative z-10 h-10 w-full bg-transparent px-2 text-[16px] text-[#111] outline-none"
              />
              {!text && !(listening && liveTranscript) && (
                <div className="pointer-events-none absolute inset-y-0 right-0 left-2 flex items-center overflow-hidden">
                  <span className="truncate text-[16px] text-[#9a9a96]">
                    {listening ? "Listening to your voice…" : PROMPTS[promptIdx]}
                  </span>
                </div>
              )}
            </div>

            {/* Black + button */}
            <div style={{ gridArea: "plus" }}>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  fileRef.current?.click();
                }}
                aria-label="Add files"
                className="grid size-10 shrink-0 cursor-pointer place-items-center rounded-full bg-[#111] text-white transition-transform active:scale-95"
              >
                <Plus className="size-5" strokeWidth={2.2} />
              </button>
              <input ref={fileRef} type="file" accept="image/*,video/*,audio/*" multiple hidden onChange={addFiles} />
            </div>

            {/* Model & Tools Dropdown (holds Webcam, New Chat, Export JSON, Clear Storage) */}
            {big && (
              <div className="relative flex items-center gap-1.5" style={{ gridArea: "menu" }}>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenu((m) => !m);
                  }}
                  className="flex h-10 cursor-pointer items-center gap-1.5 rounded-full px-3 text-[14px] font-medium text-[#333] hover:bg-[#f3f3f1]"
                >
                  {model}
                  <ChevronUp className={`size-4 text-[#888] transition-transform ${menu ? "rotate-180" : ""}`} />
                </button>

                {menu && (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="absolute bottom-full left-0 z-30 mb-3 w-[280px] rounded-[20px] bg-white p-1.5 shadow-[0_0_0_1px_rgb(0_0_0/0.06),0_24px_48px_-16px_rgb(0_0_0/0.3)]"
                  >
                    {MODELS.map((m) => (
                      <button
                        key={m.name}
                        type="button"
                        onClick={() => {
                          setModel(m.name);
                          setMenu(false);
                        }}
                        className="flex w-full cursor-pointer items-center gap-3 rounded-[14px] px-3 py-2 text-left hover:bg-[#f3f3f1]"
                      >
                        <span className="min-w-0 flex-1">
                          <span className="block text-[13.5px] font-medium text-[#111]">{m.name}</span>
                          <span className="block text-[11.5px] text-[#888]">{m.note}</span>
                        </span>
                        {m.name === model && <Check className="size-4 text-[#111]" />}
                      </button>
                    ))}
                    <div className="my-1 border-t border-black/5" />
                    <div className="px-3 py-1 text-[10.5px] font-semibold uppercase tracking-wider text-[#888]">Demo Samples</div>
                    <div className="grid grid-cols-2 gap-1 px-1 pb-1">
                      {[
                        ["real_image", "Real Image"],
                        ["fake_image", "Fake Image"],
                        ["real_video", "Real Video"],
                        ["fake_video", "Fake Video"],
                        ["real_audio", "Real Voice"],
                        ["fake_audio", "Cloned Voice"],
                      ].map(([k, lbl]) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => {
                            setMenu(false);
                            onRunDemo(k, lbl);
                          }}
                          className="cursor-pointer rounded-[10px] bg-[#f3f3f1] px-2.5 py-1.5 text-left text-[12px] font-medium text-[#222] hover:bg-[#e7e3fb] hover:text-[#5b3bd1]"
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                    <div className="my-1 border-t border-black/5" />
                    <button
                      type="button"
                      onClick={() => {
                        setMenu(false);
                        onWebcam();
                      }}
                      className="flex w-full cursor-pointer items-center gap-2.5 rounded-[12px] px-3 py-2 text-[13px] font-medium text-[#333] hover:bg-[#f3f3f1]"
                    >
                      <Camera className="size-4 text-[#555]" /> Live Webcam Capture
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setMenu(false);
                        onNewChat();
                      }}
                      className="flex w-full cursor-pointer items-center gap-2.5 rounded-[12px] px-3 py-2 text-[13px] font-medium text-[#333] hover:bg-[#f3f3f1]"
                    >
                      <RotateCcw className="size-4 text-[#555]" /> New Conversation
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setMenu(false);
                        onExportJson();
                      }}
                      className="flex w-full cursor-pointer items-center gap-2.5 rounded-[12px] px-3 py-2 text-[13px] font-medium text-[#333] hover:bg-[#f3f3f1]"
                    >
                      <Download className="size-4 text-[#555]" /> Export JSON
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setMenu(false);
                        onClearStorage();
                      }}
                      className="flex w-full cursor-pointer items-center gap-2.5 rounded-[12px] px-3 py-2 text-[13px] font-medium text-red-600 hover:bg-red-50"
                    >
                      <Trash2 className="size-4" /> Clear Storage
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Inline Voice Bars + Black Mic / Send circle */}
            <div className="flex items-center gap-2 justify-self-end" style={{ gridArea: "action" }}>
              {listening && (
                <span className="flex h-6 items-center gap-[3px]" aria-hidden="true">
                  {[0.45, 0.85, 0.55, 1, 0.7, 0.5, 0.9].map((h, i) => (
                    <span
                      key={i}
                      className="w-[3px] animate-pulse rounded-full bg-[#111]"
                      style={{ height: `${Math.round(h * 18)}px`, animationDelay: `${i * 90}ms` }}
                    />
                  ))}
                </span>
              )}
              <button
                type={action === "send" ? "submit" : "button"}
                onClick={(e) => {
                  e.stopPropagation();
                  if (action === "mic") onMicToggle();
                }}
                disabled={scanning}
                aria-label={action === "send" ? "Send" : "Voice input"}
                className={`relative grid size-10 shrink-0 cursor-pointer place-items-center rounded-full bg-[#111] text-white transition-transform active:scale-95 disabled:opacity-40 ${
                  listening ? "ring-4 ring-black/15" : ""
                }`}
              >
                {action === "send" ? <ArrowUp className="size-5" strokeWidth={2.4} /> : <Mic className="size-5" strokeWidth={2.2} />}
              </button>
            </div>
          </div>
        </div>
      </form>
    </div>
  );
}

