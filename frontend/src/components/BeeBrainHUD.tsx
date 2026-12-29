import { useEffect, useState } from "react";
import { BeeBrainRL, type BrainSnapshot, INPUT_LABELS } from "@/lib/beeBrainRL";
import { LiquidGlass, LiquidGlassButton } from "@/components/ui/apple-tahoe-liquid-glass-button";

interface BeeBrainHUDProps {
  brainRef: React.MutableRefObject<BeeBrainRL>;
  scanning: boolean;
  xray: boolean;
  onToggleXray: () => void;
  onReward: (r: number) => void;
  onDance: () => void;
  onClose?: () => void;
}

const IN_Y = [22, 46, 70, 94];
const HID_Y = [14, 32, 50, 68, 86, 104];
const OUT_Y = [40, 78];

export function BeeBrainHUD({
  brainRef,
  scanning,
  xray,
  onToggleXray,
  onReward,
  onDance,
  onClose,
}: BeeBrainHUDProps) {
  const [snap, setSnap] = useState<BrainSnapshot>(() => brainRef.current.snapshot());

  useEffect(() => {
    const id = window.setInterval(() => {
      setSnap(brainRef.current.snapshot());
    }, 90);
    return () => window.clearInterval(id);
  }, [brainRef]);

  return (
    <LiquidGlass
      material="regular"
      refraction={10}
      className="fixed bottom-5 left-5 z-40 w-[min(320px,calc(100vw-2.5rem))] rounded-3xl p-4 font-['Poppins',system-ui,sans-serif] text-[#0d0b1a] antialiased shadow-xl max-md:bottom-3 max-md:left-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span
            className={`inline-block size-2 rounded-full ${
              scanning ? "animate-ping bg-amber-500" : "bg-emerald-500"
            }`}
          />
          <span className="text-xs font-semibold tracking-tight">
            Bee Neural Brain · RL
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleXray}
            className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium transition ${
              xray
                ? "bg-[#5b3bd1] text-white"
                : "bg-black/5 text-[#4a4568] hover:bg-black/10"
            }`}
          >
            {xray ? "X-Ray ON" : "X-Ray"}
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Hide Bee Brain HUD"
              className="grid size-5 place-items-center rounded-full bg-black/5 text-[11px] text-[#4a4568] hover:bg-black/10"
            >
              ×
            </button>
          )}
        </div>
      </div>

      {/* Live 4 -> 6 -> 2 Neural Network */}
      <div className="mt-2.5 rounded-2xl bg-black/[0.04] p-2">
        <svg viewBox="0 0 260 118" className="h-[104px] w-full overflow-visible">
          {/* Input -> Hidden Synapses */}
          {IN_Y.map((y1, i) =>
            HID_Y.map((y2, j) => {
              const w = snap.w1[i]?.[j] ?? 0;
              const act = Math.abs(snap.inputs[i] * snap.hidden[j]);
              return (
                <line
                  key={`w1-${i}-${j}`}
                  x1={56}
                  y1={y1}
                  x2={136}
                  y2={y2}
                  stroke={w >= 0 ? "#5b3bd1" : "#f59e0b"}
                  strokeOpacity={Math.min(0.95, 0.14 + Math.abs(w) * 0.25 + act * 0.4)}
                  strokeWidth={0.7 + Math.abs(w) * 0.65}
                />
              );
            })
          )}

          {/* Hidden -> Output Synapses */}
          {HID_Y.map((y1, j) =>
            OUT_Y.map((y2, k) => {
              const w = snap.w2[j]?.[k] ?? 0;
              const act = Math.abs(snap.hidden[j] * snap.outputs[k]);
              return (
                <line
                  key={`w2-${j}-${k}`}
                  x1={136}
                  y1={y1}
                  x2={212}
                  y2={y2}
                  stroke={w >= 0 ? "#10b981" : "#ef4444"}
                  strokeOpacity={Math.min(0.95, 0.16 + Math.abs(w) * 0.28 + act * 0.45)}
                  strokeWidth={0.8 + Math.abs(w) * 0.7}
                />
              );
            })
          )}

          {/* Input Nodes */}
          {IN_Y.map((y, i) => {
            const v = snap.inputs[i] ?? 0.5;
            return (
              <g key={`in-${i}`}>
                <text
                  x={4}
                  y={y + 3}
                  fontSize="7.5"
                  fill="#4a4568"
                  fontWeight="500"
                >
                  {INPUT_LABELS[i]}
                </text>
                <circle
                  cx={56}
                  cy={y}
                  r={4 + v * 2.5}
                  fill="#5b3bd1"
                  fillOpacity={0.35 + v * 0.65}
                  stroke="#ffffff"
                  strokeWidth="1"
                />
              </g>
            );
          })}

          {/* Hidden Nodes */}
          {HID_Y.map((y, j) => {
            const v = Math.abs(snap.hidden[j] ?? 0);
            return (
              <circle
                key={`hid-${j}`}
                cx={136}
                cy={y}
                r={3.5 + v * 2.6}
                fill={snap.hidden[j] >= 0 ? "#7c5dfa" : "#f59e0b"}
                fillOpacity={0.4 + v * 0.6}
                stroke="#ffffff"
                strokeWidth="1"
              />
            );
          })}

          {/* Output Nodes */}
          {OUT_Y.map((y, k) => {
            const v = snap.outputs[k] ?? 0.5;
            const isWin =
              (k === 0 && snap.outputs[0] >= snap.outputs[1]) ||
              (k === 1 && snap.outputs[1] > snap.outputs[0]);
            return (
              <g key={`out-${k}`}>
                <circle
                  cx={212}
                  cy={y}
                  r={5 + v * 3.5}
                  fill={k === 0 ? "#10b981" : "#ef4444"}
                  fillOpacity={0.35 + v * 0.65}
                  stroke={isWin ? "#0d0b1a" : "#ffffff"}
                  strokeWidth={isWin ? "1.5" : "1"}
                />
                <text
                  x={224}
                  y={y + 3}
                  fontSize="7.5"
                  fill="#0d0b1a"
                  fontWeight="600"
                >
                  {k === 0 ? "Real" : "Fake"}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* RL Telemetry */}
      <div className="mt-2.5 grid grid-cols-4 gap-1.5 text-center">
        <div className="rounded-xl bg-black/[0.04] px-1.5 py-1">
          <div className="text-[9px] text-[#4a4568]">Episode</div>
          <div className="text-xs font-semibold">{snap.episode}</div>
        </div>
        <div className="rounded-xl bg-black/[0.04] px-1.5 py-1">
          <div className="text-[9px] text-[#4a4568]">Reward</div>
          <div className="text-xs font-semibold">
            {snap.totalReward >= 0 ? `+${snap.totalReward}` : snap.totalReward}
          </div>
        </div>
        <div className="rounded-xl bg-black/[0.04] px-1.5 py-1">
          <div className="text-[9px] text-[#4a4568]">ε Explore</div>
          <div className="text-xs font-semibold">{snap.epsilon.toFixed(2)}</div>
        </div>
        <div className="rounded-xl bg-black/[0.04] px-1.5 py-1">
          <div className="text-[9px] text-[#4a4568]">Accuracy</div>
          <div className={`text-xs font-semibold ${snap.accuracy >= 90 ? "text-emerald-700" : "text-[#0d0b1a]"}`}>
            {snap.accuracy.toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Live Continuous Real vs Fake Training Accuracy */}
      <div className="mt-1.5 grid grid-cols-2 gap-1.5 text-center">
        <div className="rounded-xl bg-emerald-500/10 px-2 py-1">
          <span className="text-[9px] text-emerald-800">Real Acc </span>
          <span className="text-[11px] font-semibold text-emerald-700">{snap.realAccuracy.toFixed(1)}%</span>
        </div>
        <div className="rounded-xl bg-rose-500/10 px-2 py-1">
          <span className="text-[9px] text-rose-800">Fake Acc </span>
          <span className="text-[11px] font-semibold text-rose-700">{snap.fakeAccuracy.toFixed(1)}%</span>
        </div>
      </div>

      {/* Real-Time Play & RL Training Controls */}
      <div className="mt-2.5 flex items-center gap-1.5">
        <LiquidGlassButton
          size="xs"
          interactive
          onClick={() => onReward(1)}
          className="flex-1 text-emerald-700"
        >
          +1 Reward
        </LiquidGlassButton>
        <LiquidGlassButton
          size="xs"
          interactive
          onClick={() => onReward(-1)}
          className="flex-1 text-amber-700"
        >
          -1 Penalize
        </LiquidGlassButton>
        <LiquidGlassButton
          size="xs"
          interactive
          onClick={onDance}
          className="text-[#5b3bd1]"
        >
          Dance
        </LiquidGlassButton>
      </div>

      <p className="mt-2 text-center text-[10px] leading-tight text-[#4a4568]">
        Drag, hover, or click the 3D bee in real time to steer &amp; train its brain.
      </p>
    </LiquidGlass>
  );
}
