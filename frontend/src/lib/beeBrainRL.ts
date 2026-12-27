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
}

const INPUT_LABELS = ["Spatial", "Frequency", "Temporal", "Provenance"] as const;
export { INPUT_LABELS };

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

/**
 * Lightweight real-time 4 -> 6 -> 2 MLP + Q-Learning / Policy-Gradient
 * Reinforcement Learning engine driving the 3D Bee's internal neural brain.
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
  epsilon = 0.35;
  tdError = 0;
  lastAction: 0 | 1 = 0;
  pulseEnergy = 0;

  constructor() {
    this.w1 = Array.from({ length: 4 }, () =>
      Array.from({ length: 6 }, () => (Math.random() - 0.5) * 1.1)
    );
    this.w2 = Array.from({ length: 6 }, () =>
      Array.from({ length: 2 }, () => (Math.random() - 0.5) * 1.1)
    );
    this.forward(this.inputs);
  }

  forward(sensorInputs: number[]): void {
    this.inputs = sensorInputs.map((v) => Math.max(0, Math.min(1, v)));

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

    // Epsilon-greedy action selection
    if (Math.random() < this.epsilon * 0.15) {
      this.lastAction = Math.random() < 0.5 ? 0 : 1;
    } else {
      this.lastAction = this.outputs[0] >= this.outputs[1] ? 0 : 1;
    }
  }

  /**
   * Apply real-time reinforcement learning weight update (policy gradient / TD update).
   * Positive reward strengthens active synapses; negative reward pushes exploration
   * and shifts weights toward the alternative policy.
   */
  reinforce(reward: number): void {
    this.lastReward = reward;
    this.totalReward += reward;
    this.episode += 1;
    this.pulseEnergy = 1.0;

    const lr = 0.18;
    const chosen = this.lastAction;
    const target = reward >= 0 ? chosen : ((1 - chosen) as 0 | 1);
    const targetVec: [number, number] = target === 0 ? [1, 0] : [0, 1];

    const dOut: [number, number] = [
      targetVec[0] - this.outputs[0],
      targetVec[1] - this.outputs[1],
    ];
    this.tdError = Math.abs(dOut[0]) + Math.abs(dOut[1]);

    // Backprop output -> hidden
    const dHidden = new Array(6).fill(0);
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 2; k++) {
        dHidden[j] += dOut[k] * this.w2[j][k];
        this.w2[j][k] = Math.max(
          -2.4,
          Math.min(2.4, this.w2[j][k] + lr * dOut[k] * this.hidden[j])
        );
      }
    }

    // Backprop hidden -> input
    for (let i = 0; i < 4; i++) {
      const xi = this.inputs[i] * 2 - 1;
      for (let j = 0; j < 6; j++) {
        const grad = dHidden[j] * (1 - this.hidden[j] * this.hidden[j]);
        this.w1[i][j] = Math.max(
          -2.4,
          Math.min(2.4, this.w1[i][j] + lr * grad * xi)
        );
      }
    }

    // Update exploration rate epsilon
    if (reward > 0) {
      this.epsilon = Math.max(0.05, this.epsilon * 0.9);
    } else {
      this.epsilon = Math.min(0.65, this.epsilon + 0.08);
    }

    this.forward(this.inputs);
  }

  stepEnvironment(t: number, mouseNdc: { x: number; y: number }, scanning: boolean): void {
    this.step += 1;
    this.pulseEnergy = Math.max(0, this.pulseEnergy - 0.03);

    const speed = scanning ? 3.2 : 1.1;
    const spatial = 0.5 + 0.42 * Math.sin(t * speed + mouseNdc.x * 2.2);
    const freq = 0.5 + 0.42 * Math.cos(t * speed * 1.3 - mouseNdc.y * 2.2);
    const temporal = 0.5 + 0.4 * Math.sin(t * speed * 0.85 + 1.4);
    const prov = 0.5 + 0.35 * Math.cos(t * speed * 0.65 + (scanning ? 2.1 : 0.4));

    this.forward([spatial, freq, temporal, prov]);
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
    };
  }
}

