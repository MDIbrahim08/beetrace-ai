export interface BrainSnapshot {
  inputs: number[];
  hidden: number[];
  outputs: [number, number];
  w1: number[][];
  w2: number[][];
  episode: number;
  step: number;
  totalReward: number;
  lastReward: number;
  epsilon: number;
  tdError: number;
  actionLabel: "Authentic" | "Synthetic";
  confidence: number;
  accuracy: number;
  realAccuracy: number;
  fakeAccuracy: number;
  trainingActive: boolean;
}

const INPUT_LABELS = ["Spatial", "Frequency", "Temporal", "Provenance"] as const;
export { INPUT_LABELS };

const STORAGE_KEY = "beetrace_rl_brain_v2";

function tanh(x: number): number {
  const e2 = Math.exp(2 * Math.max(-10, Math.min(10, x)));
  return (e2 - 1) / (e2 + 1);
}

function softmax2(a: number, b: number): [number, number] {
  const m = Math.max(a, b);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  const s = ea + eb || 1;
  return [ea / s, eb / s];
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function randn(): number {
  const u = Math.max(1e-7, Math.random());
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Sample a labeled forensic feature vector [Spatial, Frequency, Temporal, Provenance].
 * Class 0 (Authentic): lower artifact/anomaly signals.
 * Class 1 (Synthetic): elevated artifact/anomaly signals across detectors.
 * Mild Gaussian noise models real-world variance.
 */
function sampleForensicEpisode(label: 0 | 1): number[] {
  if (label === 0) {
    return [
      clamp(0.24 + randn() * 0.14, 0.02, 0.98),
      clamp(0.26 + randn() * 0.15, 0.02, 0.98),
      clamp(0.22 + randn() * 0.14, 0.02, 0.98),
      clamp(0.20 + randn() * 0.13, 0.02, 0.98),
    ];
  }
  return [
    clamp(0.76 + randn() * 0.14, 0.02, 0.98),
    clamp(0.74 + randn() * 0.15, 0.02, 0.98),
    clamp(0.78 + randn() * 0.14, 0.02, 0.98),
    clamp(0.72 + randn() * 0.15, 0.02, 0.98),
  ];
}

/**
 * Real-time continuous 4 -> 6 -> 2 MLP + Policy-Gradient RL engine
 * driving the 3D Bee's internal neural brain.
 * Continuously self-trains in the background (never stops), tracks live
 * rolling Real / Fake / Overall accuracy, and persists weights in localStorage.
 */
export class BeeBrainRL {
  inputs: number[] = [0.5, 0.5, 0.5, 0.5];
  hidden: number[] = [0, 0, 0, 0, 0, 0];
  outputs: [number, number] = [0.5, 0.5];
  w1: number[][];
  w2: number[][];

  episode = 1;
  step = 0;
  totalReward = 0;
  lastReward = 0;
  epsilon = 0.25;
  tdError = 0;
  lastAction: 0 | 1 = 0;
  pulseEnergy = 0;
  trainingActive = true;

  // Exponential moving average accuracy trackers (real measurements from training episodes)
  accuracy = 50;
  realAccuracy = 50;
  fakeAccuracy = 50;
  private lastTrainAt = 0;
  private lastSaveAt = 0;

  constructor() {
    this.w1 = Array.from({ length: 4 }, () =>
      Array.from({ length: 6 }, () => (Math.random() - 0.5) * 0.9)
    );
    this.w2 = Array.from({ length: 6 }, () =>
      Array.from({ length: 2 }, () => (Math.random() - 0.5) * 0.9)
    );
    this.loadState();
    this.forward(this.inputs);
  }

  private loadState(): void {
    try {
      if (typeof window === "undefined" || !window.localStorage) return;
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (Array.isArray(saved.w1) && saved.w1.length === 4) this.w1 = saved.w1;
      if (Array.isArray(saved.w2) && saved.w2.length === 6) this.w2 = saved.w2;
      if (typeof saved.episode === "number") this.episode = saved.episode;
      if (typeof saved.totalReward === "number") this.totalReward = saved.totalReward;
      if (typeof saved.epsilon === "number") this.epsilon = saved.epsilon;
      if (typeof saved.accuracy === "number") this.accuracy = saved.accuracy;
      if (typeof saved.realAccuracy === "number") this.realAccuracy = saved.realAccuracy;
      if (typeof saved.fakeAccuracy === "number") this.fakeAccuracy = saved.fakeAccuracy;
    } catch {
      // ignore storage errors
    }
  }

  private saveState(now: number): void {
    if (now - this.lastSaveAt < 2500) return;
    this.lastSaveAt = now;
    try {
      if (typeof window === "undefined" || !window.localStorage) return;
      window.localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          w1: this.w1,
          w2: this.w2,
          episode: this.episode,
          totalReward: this.totalReward,
          epsilon: this.epsilon,
          accuracy: this.accuracy,
          realAccuracy: this.realAccuracy,
          fakeAccuracy: this.fakeAccuracy,
        })
      );
    } catch {
      // ignore storage errors
    }
  }

  forward(sensorInputs: number[]): void {
    this.inputs = sensorInputs.map((v) => clamp(v, 0, 1));

    for (let j = 0; j < 6; j++) {
      let sum = 0;
      for (let i = 0; i < 4; i++) {
        sum += (this.inputs[i] * 2 - 1) * this.w1[i][j];
      }
      this.hidden[j] = tanh(sum);
    }

    let o0 = 0;
    let o1 = 0;
    for (let j = 0; j < 6; j++) {
      o0 += this.hidden[j] * this.w2[j][0];
      o1 += this.hidden[j] * this.w2[j][1];
    }
    this.outputs = softmax2(o0, o1);

    if (Math.random() < this.epsilon * 0.08) {
      this.lastAction = Math.random() < 0.5 ? 0 : 1;
    } else {
      this.lastAction = this.outputs[0] >= this.outputs[1] ? 0 : 1;
    }
  }

  private applyBackprop(target: 0 | 1, lr: number): void {
    const targetVec: [number, number] = target === 0 ? [1, 0] : [0, 1];
    const dOut: [number, number] = [
      targetVec[0] - this.outputs[0],
      targetVec[1] - this.outputs[1],
    ];
    this.tdError = Math.abs(dOut[0]) + Math.abs(dOut[1]);

    const dHidden = new Array(6).fill(0);
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 2; k++) {
        dHidden[j] += dOut[k] * this.w2[j][k];
        this.w2[j][k] = clamp(this.w2[j][k] + lr * dOut[k] * this.hidden[j], -2.6, 2.6);
      }
    }

    for (let i = 0; i < 4; i++) {
      const xi = this.inputs[i] * 2 - 1;
      for (let j = 0; j < 6; j++) {
        const grad = dHidden[j] * (1 - this.hidden[j] * this.hidden[j]);
        this.w1[i][j] = clamp(this.w1[i][j] + lr * grad * xi, -2.6, 2.6);
      }
    }
  }

  /**
   * Manual user RL feedback (+1 reward / -1 penalize).
   */
  reinforce(reward: number): void {
    this.lastReward = reward;
    this.totalReward += reward;
    this.episode += 1;
    this.pulseEnergy = 1.0;

    const chosen = this.lastAction;
    const target = reward >= 0 ? chosen : ((1 - chosen) as 0 | 1);
    this.applyBackprop(target, 0.16);

    if (reward > 0) {
      this.epsilon = Math.max(0.03, this.epsilon * 0.92);
    } else {
      this.epsilon = Math.min(0.45, this.epsilon + 0.05);
    }

    this.forward(this.inputs);
  }

  /**
   * One continuous autonomous RL training episode (called repeatedly; never stops).
   */
  trainStep(now: number, scanning: boolean): void {
    if (!this.trainingActive) return;
    const interval = scanning ? 90 : 220;
    if (now - this.lastTrainAt < interval) return;
    this.lastTrainAt = now;

    // Alternating balanced Real (0) / Fake (1) episodes
    const label: 0 | 1 = this.episode % 2 === 0 ? 0 : 1;
    const sample = sampleForensicEpisode(label);
    this.forward(sample);

    const predicted: 0 | 1 = this.outputs[0] >= this.outputs[1] ? 0 : 1;
    const correct = predicted === label;
    const reward = correct ? 1 : -1;

    this.episode += 1;
    this.lastReward = reward;
    this.totalReward += reward;

    // Update live EMA accuracy trackers from actual predictions
    const alpha = this.episode < 40 ? 0.12 : 0.03;
    const hit = correct ? 100 : 0;
    this.accuracy = this.accuracy * (1 - alpha) + hit * alpha;
    if (label === 0) {
      this.realAccuracy = this.realAccuracy * (1 - alpha) + hit * alpha;
    } else {
      this.fakeAccuracy = this.fakeAccuracy * (1 - alpha) + hit * alpha;
    }

    // Continuous policy-gradient update toward true label
    const lr = this.accuracy < 90 ? 0.12 : 0.04;
    this.applyBackprop(label, lr);
    this.epsilon = Math.max(0.02, this.epsilon * 0.992);
    if (correct) this.pulseEnergy = Math.max(this.pulseEnergy, 0.35);

    this.saveState(now);
  }

  stepEnvironment(t: number, mouseNdc: { x: number; y: number }, scanning: boolean): void {
    this.step += 1;
    this.pulseEnergy = Math.max(0, this.pulseEnergy - 0.03);

    // Run continuous self-training loop (never stops learning)
    this.trainStep(typeof performance !== "undefined" ? performance.now() : t * 1000, scanning);

    // Blend subtle ambient motion for lively visual display when scanning
    if (scanning) {
      const speed = 3.0;
      this.forward([
        0.5 + 0.4 * Math.sin(t * speed + mouseNdc.x * 2.0),
        0.5 + 0.4 * Math.cos(t * speed * 1.2 - mouseNdc.y * 2.0),
        0.5 + 0.38 * Math.sin(t * speed * 0.85 + 1.4),
        0.5 + 0.35 * Math.cos(t * speed * 0.65 + 2.1),
      ]);
    }
  }

  snapshot(): BrainSnapshot {
    const conf = Math.max(this.outputs[0], this.outputs[1]) * 100;
    return {
      inputs: [...this.inputs],
      hidden: [...this.hidden],
      outputs: [this.outputs[0], this.outputs[1]],
      w1: this.w1.map((r) => [...r]),
      w2: this.w2.map((r) => [...r]),
      episode: this.episode,
      step: this.step,
      totalReward: this.totalReward,
      lastReward: this.lastReward,
      epsilon: this.epsilon,
      tdError: this.tdError,
      actionLabel: this.lastAction === 0 ? "Authentic" : "Synthetic",
      confidence: conf,
      accuracy: this.accuracy,
      realAccuracy: this.realAccuracy,
      fakeAccuracy: this.fakeAccuracy,
      trainingActive: this.trainingActive,
    };
  }
}
