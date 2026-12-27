import * as React from "react";

const POSITION = new Set(["static", "fixed", "absolute", "relative", "sticky"]);

function cn(...inputs: Array<string | false | null | undefined>): string {
  const classes = inputs.filter(Boolean).join(" ").split(/\s+/).filter(Boolean);
  let lastPos = -1;
  classes.forEach((c, i) => {
    if (POSITION.has(c)) lastPos = i;
  });
  return classes.filter((c, i) => !(POSITION.has(c) && i !== lastPos)).join(" ");
}

export type LiquidGlassMode = "auto" | "refract" | "frost";
export type GlassMaterial = "clear" | "regular";
export type GlassAppearance = "light" | "dark";
export type GlassMotion = "full" | "reduced" | "none";
export type GlassEngine = "chromium" | "webkit" | "gecko";

export interface LiquidGlassOptions {
  material?: GlassMaterial;
  appearance?: GlassAppearance;
  refraction?: number;
  bezel?: number;
  blur?: number;
  saturation?: number;
  brightness?: number;
  dispersion?: number;
  fallbackBlur?: number;
  mode?: LiquidGlassMode;
  interactive?: boolean;
  motion?: GlassMotion;
  fluid?: boolean;
  tint?: string;
}

export interface LiquidGlassProps extends React.HTMLAttributes<HTMLDivElement>, LiquidGlassOptions {
  asChild?: boolean;
}

export interface LiquidGlassButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, LiquidGlassOptions {
  size?: "default" | "sm" | "lg" | "icon";
  asChild?: boolean;
}

const COMPONENT_THEME = {
  "--lg-spring": "cubic-bezier(0.175, 0.885, 0.32, 1.275)",
  "--lg-shadow": "0 2px 8px rgb(0 0 0 / 0.1), 0 8px 24px -6px rgb(0 0 0 / 0.16)",
} as React.CSSProperties;

const SIZE_CLS: Record<NonNullable<LiquidGlassButtonProps["size"]>, string> = {
  default: "px-8 py-3.5 text-sm font-semibold tracking-wide",
  sm: "px-5 py-2 text-xs font-semibold tracking-wide",
  lg: "px-12 py-4 text-base font-semibold tracking-wide",
  icon: "h-11 w-11",
};

const useIsoLayoutEffect = typeof window !== "undefined" ? React.useLayoutEffect : React.useEffect;

let detectedEngine: GlassEngine | null = null;
export function detectEngine(): GlassEngine {
  if (detectedEngine) return detectedEngine;
  if (typeof navigator === "undefined") return "webkit";
  const ua = navigator.userAgent;
  if (/Firefox\//.test(ua)) return (detectedEngine = "gecko");
  const brands = (navigator as Navigator & { userAgentData?: { brands?: { brand: string }[] } }).userAgentData?.brands;
  if (brands && brands.length) {
    const chromium = brands.some((b) => /Chromium|Google Chrome|Microsoft Edge/i.test(b.brand));
    return (detectedEngine = chromium ? "chromium" : "webkit");
  }
  const chromium = /(Chrome|Chromium|Edg|SamsungBrowser)\/\d+/.test(ua) && !/Firefox\//.test(ua);
  return (detectedEngine = chromium ? "chromium" : "webkit");
}

let detectedMode: "refract" | "frost" | null = null;
function detectMode(): "refract" | "frost" {
  if (detectedMode) return detectedMode;
  return (detectedMode = detectEngine() === "chromium" ? "refract" : "frost");
}

interface SpringOptions {
  duration: number;
  bounce: number;
}
const springs = {
  press: { duration: 0.24, bounce: 0.2 },
  release: { duration: 0.5, bounce: 0.42 },
  glow: { duration: 0.42, bounce: 0 },
  track: { duration: 0.18, bounce: 0 },
  layout: { duration: 0.4, bounce: 0.16 },
} as const satisfies Record<string, SpringOptions>;

class Spring {
  value: number;
  velocity = 0;
  target: number;
  private stiffness = 0;
  private damping = 0;
  constructor(value: number, options: SpringOptions) {
    this.value = value;
    this.target = value;
    this.configure(options);
  }
  configure({ duration, bounce }: SpringOptions): this {
    const omega = (2 * Math.PI) / duration;
    this.stiffness = omega * omega;
    this.damping = bounce >= 0 ? (4 * Math.PI * (1 - bounce)) / duration : (4 * Math.PI) / (duration * (1 + bounce));
    return this;
  }
  get settled(): boolean {
    return this.value === this.target && this.velocity === 0;
  }
  step(dt: number): this {
    if (this.settled || !(dt > 0)) return this;
    const omega = Math.sqrt(this.stiffness);
    const zeta = this.damping / (2 * omega);
    const x0 = this.value - this.target;
    const v0 = this.velocity;
    let x: number, v: number;
    if (zeta < 1) {
      const wd = omega * Math.sqrt(1 - zeta * zeta);
      const decay = Math.exp(-zeta * omega * dt);
      const a = x0;
      const b = (v0 + zeta * omega * x0) / wd;
      x = decay * (a * Math.cos(wd * dt) + b * Math.sin(wd * dt));
      v = decay * ((b * wd - zeta * omega * a) * Math.cos(wd * dt) - (a * wd + zeta * omega * b) * Math.sin(wd * dt));
    } else {
      const decay = Math.exp(-omega * dt);
      const b = v0 + omega * x0;
      x = decay * (x0 + b * dt);
      v = decay * (b - omega * (x0 + b * dt));
    }
    const scale = Math.max(1, Math.abs(this.target), Math.abs(x0));
    if (Math.abs(x) < 1e-4 * scale && Math.abs(v) < 1e-3 * scale) {
      this.value = this.target;
      this.velocity = 0;
    } else {
      this.value = this.target + x;
      this.velocity = v;
    }
    return this;
  }
}

function rubberBand(offset: number, limit: number, coefficient = 0.55): number {
  if (limit <= 0) return 0;
  return Math.sign(offset) * limit * (1 - 1 / ((Math.abs(offset) * coefficient) / limit + 1));
}

function resolveMotion(motion: GlassMotion | undefined): GlassMotion {
  if (motion === "none" || motion === "reduced") return motion;
  if (typeof matchMedia !== "function") return "full";
  return matchMedia("(prefers-reduced-motion: reduce)").matches ? "reduced" : "full";
}

const MATERIALS = {
  clear: {
    light: { shadowLift: 0.18, highlightRolloff: 0 },
    dark: { shadowLift: 0.15, highlightRolloff: 0.2 },
  },
  regular: {
    blur: 4.5,
    light: { fillSigma: 15, fillOpacity: 0.34, tone: [0.36, 0.67, -0.1113, 1.1031] as const },
    dark: { fillSigma: 14, fillOpacity: 0.65, tone: [0.105, 0.83, -0.2091, 1.0648] as const },
  },
} as const;

const toneTableCache = new Map<string, string>();
function toneTable(material: GlassMaterial, appearance: GlassAppearance, nested: boolean): string {
  const key = `${material}|${appearance}|${nested ? "n" : ""}`;
  const cached = toneTableCache.get(key);
  if (cached) return cached;
  const dark = appearance === "dark";
  let values: number[];
  if (material === "regular") {
    const [a, b, q] = (dark ? MATERIALS.regular.dark : MATERIALS.regular.light).tone;
    const toneWeight = dark ? 0.9 : 0.8;
    values = Array.from({ length: 33 }, (_, n) => {
      const v = n / 32;
      return toneWeight * (a + b * v + q * v * v) + (1 - toneWeight) * v;
    });
  } else {
    const spec = dark ? MATERIALS.clear.dark : MATERIALS.clear.light;
    values = Array.from({ length: 33 }, (_, n) => {
      const v = n / 32;
      const tone = v + spec.shadowLift * (1 - v) ** 3 - spec.highlightRolloff * v ** 3;
      const tinted = dark ? 0.38 * v + 0.2 : 0.78 * v + 0.26;
      const tintWeight = dark ? 0.14 : 0.06;
      const layerLight = dark && nested ? 0.08 * (1 - v) : 0;
      return Math.max(0, Math.min(1, (1 - tintWeight) * tone + tintWeight * tinted + layerLight));
    });
  }
  const table = values.map((v) => v.toFixed(5)).join(" ");
  toneTableCache.set(key, table);
  return table;
}

function tintChannels(tint: string | undefined): [number, number, number] | undefined {
  if (!tint || !/^#[\da-f]{6}$/i.test(tint)) return undefined;
  return [
    parseInt(tint.slice(1, 3), 16) / 255,
    parseInt(tint.slice(3, 5), 16) / 255,
    parseInt(tint.slice(5, 7), 16) / 255,
  ];
}

const SMOOTHING = 0.8125;
const rad = (d: number) => (d * Math.PI) / 180;
function cornerParams(radius: number, budget: number) {
  const e = radius;
  let p = (1 + SMOOTHING) * e;
  const o = 90 * (1 - SMOOTHING);
  const i = Math.sin(rad(o / 2)) * e * Math.SQRT2;
  const g = e * Math.tan(rad((90 - o) / 4));
  const c = g * Math.cos(rad(45 * SMOOTHING));
  const d = c * Math.tan(rad(45 * SMOOTHING));
  let u = (p - i - c - d) / 3;
  let a = 2 * u;
  if (p > budget) {
    const rem = budget - d - i - c;
    const m = rem / 6;
    const l = rem - m;
    u = Math.min(u, l);
    a = rem - u;
    p = budget;
  }
  return { a, b: u, c, d, p, i, radius: e };
}

export interface SquircleOutline {
  corners: [Float64Array, Float64Array, Float64Array, Float64Array];
  extent: number;
  polygon: string;
  width: number;
  height: number;
  radius: number;
}

const outlineCache = new Map<string, SquircleOutline>();
function bezier(out: number[], x0: number, y0: number, x1: number, y1: number, x2: number, y2: number, x3: number, y3: number, steps: number) {
  for (let s = 1; s <= steps; s++) {
    const t = s / steps, w = 1 - t;
    out.push(
      x0 * w * w * w + 3 * w * w * t * x1 + 3 * w * t * t * x2 + t * t * t * x3,
      y0 * w * w * w + 3 * w * w * t * y1 + 3 * w * t * t * y2 + t * t * t * y3
    );
  }
}

export function squircleOutline(w: number, h: number, radius: number): SquircleOutline {
  const key = `${w}|${h}|${radius}`;
  const cached = outlineCache.get(key);
  if (cached) return cached;
  const hw = w / 2, hh = h / 2;
  const budget = Math.min(hw, hh);
  const r = Math.min(radius, budget);
  if (r < 0.5) {
    const outline: SquircleOutline = {
      corners: [new Float64Array(0), new Float64Array(0), new Float64Array(0), new Float64Array(0)],
      extent: 0,
      polygon: `polygon(0px 0px, ${w}px 0px, ${w}px ${h}px, 0px ${h}px)`,
      width: w, height: h, radius: 0,
    };
    outlineCache.set(key, outline);
    return outline;
  }
  const { a, b, c, d, p, i } = cornerParams(r, budget);
  const pts: number[] = [];
  const x0 = hw - p, y0 = -hh;
  bezier(pts, x0, y0, x0 + a, y0, x0 + a + b, y0, x0 + a + b + c, y0 + d, 24);
  const ax = x0 + a + b + c, ay = y0 + d;
  const chord = i * Math.SQRT2;
  const dx = i, dy = i;
  const offset = Math.sqrt(Math.max(0, r * r - (chord * chord) / 4));
  const cx = ax + dx / 2 - (dy / chord) * offset;
  const cy = ay + dy / 2 + (dx / chord) * offset;
  const angle = Math.atan2(ay - cy, ax - cx);
  const extent = 2 * Math.asin(Math.min(1, chord / (2 * r)));
  for (let s = 1; s <= 8; s++) {
    const theta = angle + (extent * s) / 8;
    pts.push(cx + r * Math.cos(theta), cy + r * Math.sin(theta));
  }
  const qx = ax + dx, qy = ay + dy;
  bezier(pts, qx, qy, qx + d, qy + c, qx + d, qy + b + c, qx + d, qy + a + b + c, 24);
  const withAnchors = [x0, y0, ...pts, hw, -hh + p];
  const count = withAnchors.length / 2;
  const trPts = new Float64Array(count * 2);
  const trNormals = new Float64Array(count * 2);
  for (let k = 0; k < count; k++) {
    const px = withAnchors[2 * k]!, py = withAnchors[2 * k + 1]!;
    const prevX = withAnchors[2 * Math.max(0, k - 1)]!, prevY = withAnchors[2 * Math.max(0, k - 1) + 1]!;
    const nextX = withAnchors[2 * Math.min(count - 1, k + 1)]!, nextY = withAnchors[2 * Math.min(count - 1, k + 1) + 1]!;
    let tdx = nextX - prevX, tdy = nextY - prevY;
    if (k === 0) { tdx = 1; tdy = 0; }
    if (k === count - 1) { tdx = 0; tdy = 1; }
    const len = Math.hypot(tdx, tdy) || 1;
    trPts[2 * k] = px; trPts[2 * k + 1] = py;
    trNormals[2 * k] = tdy / len; trNormals[2 * k + 1] = -tdx / len;
  }
  const mirror = (mx: boolean, my: boolean): Float64Array => {
    const run = new Float64Array(count * 4);
    const sx = mx ? -1 : 1, sy = my ? -1 : 1;
    for (let k = 0; k < count; k++) {
      run[4 * k] = sx * trPts[2 * k]!;
      run[4 * k + 1] = sy * trPts[2 * k + 1]!;
      run[4 * k + 2] = sx * trNormals[2 * k]!;
      run[4 * k + 3] = sy * trNormals[2 * k + 1]!;
    }
    return run;
  };
  const tr = mirror(false, false), br = mirror(false, true), bl = mirror(true, true), tl = mirror(true, false);
  const poly: string[] = [];
  const push = (run: Float64Array, step: number) => {
    for (let k = step > 0 ? 0 : count - 1; step > 0 ? k < count : k >= 0; k += step) {
      poly.push(`${(run[4 * k]! + hw).toFixed(2)}px ${(run[4 * k + 1]! + hh).toFixed(2)}px`);
    }
  };
  push(tr, 1); push(br, -1); push(bl, 1); push(tl, -1);
  const outline: SquircleOutline = { corners: [tr, br, bl, tl], extent: p, polygon: `polygon(${poly.join(", ")})`, width: w, height: h, radius: r };
  if (outlineCache.size > 256) outlineCache.delete(outlineCache.keys().next().value!);
  outlineCache.set(key, outline);
  return outline;
}

const sat = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
function outlineField(px: number, py: number, outline: SquircleOutline): { d: number; nx: number; ny: number } {
  const hw = outline.width / 2, hh = outline.height / 2, p = outline.extent;
  const ax = Math.abs(px), ay = Math.abs(py);
  const qx = ax - (hw - p), qy = ay - (hh - p);
  if (qx > 0 && qy > 0) {
    const run = (px >= 0 ? (py < 0 ? outline.corners[0] : outline.corners[1]) : py < 0 ? outline.corners[3] : outline.corners[2])!;
    if (run.length === 0) {
      const dx = ax - hw, dy = ay - hh;
      const distance = Math.hypot(dx, dy);
      return { d: distance, nx: dx / (distance || 1), ny: dy / (distance || 1) };
    }
    let best2 = Infinity, bx = 0, by = 0, bnx = 0, bny = 0;
    const n = run.length / 4;
    for (let k = 0; k < n - 1; k++) {
      const x1 = run[4 * k]!, y1 = run[4 * k + 1]!;
      const ex = run[4 * k + 4]! - x1, ey = run[4 * k + 5]! - y1;
      const len2 = ex * ex + ey * ey;
      const t = len2 > 1e-12 ? sat(((px - x1) * ex + (py - y1) * ey) / len2) : 0;
      const rx = x1 + ex * t, ry = y1 + ey * t;
      const dx = px - rx, dy = py - ry;
      const d2 = dx * dx + dy * dy;
      if (d2 < best2) { best2 = d2; bx = rx; by = ry; bnx = run[4 * k + 2]!; bny = run[4 * k + 3]!; }
    }
    const distance = Math.sqrt(best2);
    const delta = distance > 1e-5 ? 1 / distance : 0;
    const dx = px - bx, dy = py - by;
    const direction = dx * bnx + dy * bny >= 0 ? 1 : -1;
    return { d: distance * direction, nx: distance > 1e-5 ? dx * delta * direction : bnx, ny: distance > 1e-5 ? dy * delta * direction : bny };
  }
  if (qx > qy) return { d: qx - p, nx: Math.sign(px) || 1, ny: 0 };
  return { d: qy - p, nx: 0, ny: Math.sign(py) || 1 };
}

function resolveRadius(value: string, w: number, h: number): number {
  const n = parseFloat(value);
  if (!Number.isFinite(n)) return 0;
  const r = value.trim().endsWith("%") ? (n / 100) * Math.min(w, h) : n;
  return Math.max(0, Math.min(r, w / 2, h / 2));
}

const COS_SPREAD = Math.cos(1.08);
const COS_DIFFUSE = Math.cos(1.08 * 0.65);
const COS_SIDE = Math.cos(0.98);
const pixelScale = (w: number, h: number) => (w * h > 250_000 ? 0.5 : Math.min(Math.max(window.devicePixelRatio || 1, 1), 2));

function renderCanvases(w: number, h: number, radius: number, bezel: number, dark: boolean, tint?: [number, number, number]) {
  try {
    const outline = squircleOutline(w, h, radius);
    const hw = w / 2, hh = h / 2, p = outline.extent;
    const bz = Math.max(1, Math.min(bezel, hw, hh));
    const k = pixelScale(w, h);
    const mw = Math.max(1, Math.round(w * k)), mh = Math.max(1, Math.round(h * k));
    const fieldCanvas = document.createElement("canvas");
    fieldCanvas.width = mw; fieldCanvas.height = mh;
    const fctx = fieldCanvas.getContext("2d");
    if (!fctx) return { field: null, overlay: null };
    const fimg = fctx.createImageData(mw, mh);
    const pad = 2, bw = w + pad * 2, bh = h + pad * 2;
    const ok = pixelScale(bw, bh);
    const omw = Math.max(1, Math.round(bw * ok)), omh = Math.max(1, Math.round(bh * ok));
    const overlayCanvas = document.createElement("canvas");
    overlayCanvas.width = omw; overlayCanvas.height = omh;
    const octx = overlayCanvas.getContext("2d");
    if (!octx) return { field: null, overlay: null };
    const oimg = octx.createImageData(omw, omh);

    for (let pass = 0; pass < 2; pass++) {
      const isField = pass === 0;
      const cw = isField ? w : bw, ch = isField ? h : bh;
      const scale = isField ? k : ok;
      const width = isField ? mw : omw, height = isField ? mh : omh;
      const img = isField ? fimg : oimg;
      const data = img.data;
      const aa = 1;
      for (let j = 0; j < height; j++) {
        const py = (j + 0.5) / scale - ch / 2;
        for (let i = 0; i < width; i++) {
          const px = (i + 0.5) / scale - cw / 2;
          const { d, nx, ny } = outlineField(px, py, outline);
          const o = (j * width + i) * 4;
          if (isField) {
            const coverage = sat(0.5 - d / aa);
            if (d < -(bz + 4)) { data[o] = 128; data[o + 1] = 128; data[o + 2] = 128; data[o + 3] = 255; continue; }
            const depth = sat(-d / bz);
            const edge = 1 - sat(Math.sqrt((2 - depth) * depth));
            data[o] = Math.round(255 * (0.5 - nx * edge * 0.5));
            data[o + 1] = Math.round(255 * (0.5 - ny * edge * 0.5));
            data[o + 2] = 128;
            data[o + 3] = Math.round(255 * coverage);
          } else {
            const qx = Math.abs(px) - (hw - p), qy = Math.abs(py) - (hh - p);
            if (Math.max(qx, qy) - p > pad + 6) continue;
            const coverage = sat(0.5 - d / aa);
            const directional = Math.pow(sat((Math.abs(ny) - COS_SPREAD) / (1 - COS_SPREAD)), 1.25);
            const diffuseDir = Math.pow(sat((Math.abs(ny) - COS_DIFFUSE) / (1 - COS_DIFFUSE)), 1.25);
            const stroke = sat((d + 0.9) / aa + 0.5) * sat(0.5 - d / aa);
            let specular = directional * stroke;
            specular = specular / (1 + 0.5 * (1 - specular));
            const diffuse = diffuseDir * 0.18 * Math.pow(1 - sat(-d / 4.5), 2) * coverage;
            const highlight = sat(specular * (dark ? 0.82 : 1) + diffuse * (dark ? 0.4 : 1));
            const adjusted = d - 0.5;
            const falloff = 1 - sat(-adjusted / 0.5);
            const ramp = (falloff > 0 ? 1 : 0) * 0.25 + falloff * 0.75;
            const outlineBand = ramp * sat((adjusted + 0.5) / aa + 0.5) * sat(-adjusted / aa + 0.5);
            const wx = sat((nx - COS_SIDE) / (1 - COS_SIDE)) * outlineBand;
            const wy = sat((-nx - COS_SIDE) / (1 - COS_SIDE)) * outlineBand;
            const shade = (wx / (1 + 0.4 * (1 - wx)) + wy / (1 + 0.4 * (1 - wy))) * (dark ? 0.6 : 0.48);
            const alpha = highlight + shade * (1 - highlight);
            if (alpha <= 0.002) continue;
            if (tint) {
              const base = highlight / Math.max(alpha, 1e-5);
              data[o] = Math.round(255 * Math.min(1, base * (0.45 + 0.55 * tint[0])));
              data[o + 1] = Math.round(255 * Math.min(1, base * (0.45 + 0.55 * tint[1])));
              data[o + 2] = Math.round(255 * Math.min(1, base * (0.45 + 0.55 * tint[2])));
              data[o + 3] = Math.round(255 * alpha);
            } else {
              const light = ((dark ? 0.82 : 1) * highlight) / Math.max(alpha, 1e-5);
              data[o] = data[o + 1] = data[o + 2] = Math.round(255 * Math.min(1, light));
              data[o + 3] = Math.round(255 * alpha);
            }
          }
        }
      }
      (isField ? fctx : octx).putImageData(img, 0, 0);
    }
    return { field: fieldCanvas, overlay: overlayCanvas };
  } catch {
    return { field: null, overlay: null };
  }
}

const fieldCache = new Map<string, string>();
const overlayCache = new Map<string, string>();
function remember(cache: Map<string, string>, key: string, make: () => string): string {
  const cached = cache.get(key);
  if (cached) return cached;
  const value = make();
  if (!value) return value;
  cache.set(key, value);
  if (cache.size > 64) cache.delete(cache.keys().next().value!);
  return value;
}

let defsHost: SVGSVGElement | null = null;
const filterRefs = new Map<string, { el: SVGFilterElement; count: number }>();
function host(): SVGSVGElement {
  if (defsHost) return defsHost;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("width", "0");
  svg.setAttribute("height", "0");
  svg.style.position = "fixed";
  svg.style.width = "0";
  svg.style.height = "0";
  svg.style.overflow = "hidden";
  svg.style.pointerEvents = "none";
  document.body.appendChild(svg);
  defsHost = svg;
  return svg;
}
function acquireFilter(id: string, markup: string): void {
  const existing = filterRefs.get(id);
  if (existing) { existing.count++; return; }
  const filter = document.createElementNS("http://www.w3.org/2000/svg", "filter");
  filter.setAttribute("id", id);
  filter.setAttribute("color-interpolation-filters", "sRGB");
  filter.innerHTML = markup;
  host().appendChild(filter);
  filterRefs.set(id, { el: filter, count: 1 });
}
function releaseFilter(id: string): void {
  const entry = filterRefs.get(id);
  if (!entry) return;
  if (--entry.count <= 0) { entry.el.remove(); filterRefs.delete(id); }
}

function filterMarkup(opts: {
  w: number; h: number; field: string; material: GlassMaterial; appearance: GlassAppearance;
  refraction: number; dispersion: number; tint?: [number, number, number]; nested: boolean;
}): string {
  const { w, h, field, material, appearance, refraction, dispersion, tint, nested } = opts;
  const dark = appearance === "dark";
  const spec = material === "regular" ? (dark ? MATERIALS.regular.dark : MATERIALS.regular.light) : null;
  const parts: string[] = [`<feImage href="${field}" x="0" y="0" width="${w}" height="${h}" preserveAspectRatio="none" result="field"/>`];
  let base = "SourceGraphic";
  if (spec) {
    parts.push(
      `<feGaussianBlur in="SourceGraphic" stdDeviation="${MATERIALS.regular.blur}" result="frost"/>`,
      `<feGaussianBlur in="SourceGraphic" stdDeviation="${spec.fillSigma}" result="fill"/>`,
      `<feBlend in="frost" in2="fill" mode="${dark ? "darken" : "lighten"}" result="blend"/>`,
      `<feComposite in="blend" in2="frost" operator="arithmetic" k2="${spec.fillOpacity}" k3="${1 - spec.fillOpacity}" result="mix"/>`
    );
    base = "mix";
  }
  if (dispersion > 0) {
    const s = refraction * 2;
    parts.push(
      `<feDisplacementMap in="${base}" in2="field" scale="${s * (1 + dispersion)}" xChannelSelector="R" yChannelSelector="G" result="dr"/>`,
      `<feDisplacementMap in="${base}" in2="field" scale="${s}" xChannelSelector="R" yChannelSelector="G" result="dg"/>`,
      `<feDisplacementMap in="${base}" in2="field" scale="${s * (1 - dispersion)}" xChannelSelector="R" yChannelSelector="G" result="db"/>`,
      `<feColorMatrix in="dr" type="matrix" values="1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0" result="r"/>`,
      `<feColorMatrix in="dg" type="matrix" values="0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 1 0" result="g"/>`,
      `<feColorMatrix in="db" type="matrix" values="0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 1 0" result="b"/>`,
      `<feBlend in="r" in2="g" mode="screen" result="rg"/>`,
      `<feBlend in="rg" in2="b" mode="screen" result="refracted"/>`
    );
  } else {
    parts.push(`<feDisplacementMap in="${base}" in2="field" scale="${refraction * 2}" xChannelSelector="R" yChannelSelector="G" result="refracted"/>`);
  }
  const table = toneTable(material, appearance, nested);
  parts.push(`<feComponentTransfer in="refracted" result="tone"><feFuncR type="table" tableValues="${table}"/><feFuncG type="table" tableValues="${table}"/><feFuncB type="table" tableValues="${table}"/></feComponentTransfer>`);
  let color = "tone";
  if (material === "regular") {
    parts.push(`<feColorMatrix in="tone" type="saturate" values="${spec!.tone[3]}" result="color"/>`);
    color = "color";
  }
  if (tint) {
    const body = material === "regular" ? 0.78 : 0.68;
    const rest = 1 - body;
    parts.push(
      `<feColorMatrix in="${color}" type="saturate" values="0" result="luminance"/>`,
      `<feComponentTransfer in="luminance" result="tinted"><feFuncR type="linear" slope="${tint[0] * rest}" intercept="${tint[0] * body}"/><feFuncG type="linear" slope="${tint[1] * rest}" intercept="${tint[1] * body}"/><feFuncB type="linear" slope="${tint[2] * rest}" intercept="${tint[2] * body}"/><feFuncA type="linear" slope="${rest}" intercept="${body}"/></feComponentTransfer>`
    );
    color = "tinted";
  }
  parts.push(`<feComposite in="${color}" in2="field" operator="in"/>`);
  return parts.join("");
}

function attachInteraction(element: HTMLElement, motion: () => GlassMotion): { dispose(): void } {
  const view = element.ownerDocument.defaultView!;
  const saved = { translate: element.style.translate, scale: element.style.scale };
  const tx = new Spring(0, springs.track), ty = new Spring(0, springs.track);
  const press = new Spring(0, springs.press), glow = new Spring(0, springs.glow);
  let pointer: { id: number; x: number; y: number; cx: number; cy: number; clientX: number; clientY: number } | null = null;
  let hovering = false, previous = 0, raf = 0, awake = false, glowX = 0, glowY = 0;

  const size = () => ({ width: element.offsetWidth || 1, height: element.offsetHeight || 1 });
  const layout = () => {
    const rect = element.getBoundingClientRect();
    const { width, height } = size();
    return { cx: rect.left + rect.width / 2 - tx.value, cy: rect.top + rect.height / 2 - ty.value, width, height, rect };
  };
  const light = (x: number, y: number) => {
    const { rect, width, height } = layout();
    glowX = ((x - rect.left) * width) / (rect.width || 1);
    glowY = ((y - rect.top) * height) / (rect.height || 1);
  };
  const move = (e: PointerEvent) => { if (pointer && e.pointerId === pointer.id) { pointer.clientX = e.clientX; pointer.clientY = e.clientY; } };
  const release = (e?: PointerEvent) => {
    if (e && (!pointer || e.pointerId !== pointer.id)) return;
    pointer = null;
    view.removeEventListener("pointermove", move);
    view.removeEventListener("pointerup", release);
    view.removeEventListener("pointercancel", release);
    press.configure(springs.release).target = 0;
    tx.configure(springs.release).target = 0;
    ty.configure(springs.release).target = 0;
    glow.configure(springs.glow).target = hovering ? 0.35 : 0;
  };
  const down = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const { cx, cy } = layout();
    pointer = { id: e.pointerId, x: e.clientX, y: e.clientY, cx, cy, clientX: e.clientX, clientY: e.clientY };
    light(e.clientX, e.clientY);
    press.configure(springs.press).target = 1;
    glow.configure(springs.press).target = 1;
    view.addEventListener("pointermove", move);
    view.addEventListener("pointerup", release);
    view.addEventListener("pointercancel", release);
    wake();
  };
  const hover = (e: PointerEvent) => {
    hovering = e.type !== "pointerleave";
    if (hovering) light(e.clientX, e.clientY);
    if (!pointer) glow.configure(springs.glow).target = hovering ? 0.35 : 0;
    wake();
  };
  const frame = (now: number) => {
    const dt = previous ? Math.max(0, (now - previous) / 1000) : 1 / 60;
    previous = now;
    const elastic = motion() === "full";
    const { width, height } = size();
    if (pointer) {
      const { cx, cy } = layout();
      const ox = pointer.clientX - Math.max(cx - width / 2, Math.min(cx + width / 2, pointer.clientX));
      const oy = pointer.clientY - Math.max(cy - height / 2, Math.min(cy + height / 2, pointer.clientY));
      const limit = Math.min(10, 3 + 0.04 * Math.max(width, height));
      tx.target = rubberBand(ox, limit);
      ty.target = rubberBand(oy, limit);
      light(pointer.clientX, pointer.clientY);
    }
    for (const s of [tx, ty, press, glow]) s.step(dt);
    const grow = elastic ? Math.min(0.14, 8 / Math.max(width, height)) * press.value : 0;
    element.style.translate = elastic ? `${tx.value.toFixed(2)}px ${ty.value.toFixed(2)}px` : saved.translate;
    element.style.scale = `${(1 + grow).toFixed(4)}`;
    element.style.setProperty("--lg-glow", glow.value.toFixed(4));
    element.style.setProperty("--lg-glow-x", `${glowX.toFixed(1)}px`);
    element.style.setProperty("--lg-glow-y", `${glowY.toFixed(1)}px`);
    element.style.setProperty("--lg-glow-size", `${Math.max(36, Math.min(180, Math.max(width, height) * 0.9)).toFixed(1)}px`);
    const active = Boolean(pointer) || [tx, ty, press, glow].some((s) => !s.settled);
    if (active) raf = view.requestAnimationFrame(frame);
    else { awake = false; previous = 0; }
  };
  const wake = () => { if (!awake) { awake = true; raf = view.requestAnimationFrame(frame); } };

  element.addEventListener("pointerdown", down);
  element.addEventListener("pointerenter", hover);
  element.addEventListener("pointermove", hover);
  element.addEventListener("pointerleave", hover);
  return {
    dispose() {
      release();
      view.cancelAnimationFrame(raf);
      element.removeEventListener("pointerdown", down);
      element.removeEventListener("pointerenter", hover);
      element.removeEventListener("pointermove", hover);
      element.removeEventListener("pointerleave", hover);
      element.style.translate = saved.translate;
      element.style.scale = saved.scale;
    },
  };
}

function useLiquidGlass(options: LiquidGlassOptions, rootRef: React.RefObject<HTMLElement | null>) {
  const {
    material = "clear", appearance = "light", refraction, bezel, blur = 1,
    saturation = 1.2, brightness = 1.05, dispersion = 0, fallbackBlur = 10,
    mode: requestedMode = "auto", interactive = false, motion, tint,
  } = options;
  const lensRef = React.useRef<HTMLSpanElement | null>(null);
  const [mode, setMode] = React.useState<"refract" | "frost">("frost");
  const [map, setMap] = React.useState<{ field: string; overlay: string; clip: string; filterId: string } | null>(null);
  const tintRGB = React.useMemo(() => tintChannels(tint), [tint]);
  const dark = appearance === "dark";
  const engine = React.useMemo(() => (typeof window === "undefined" ? "chromium" : detectEngine()), []);

  useIsoLayoutEffect(() => { setMode(requestedMode === "auto" ? detectMode() : requestedMode); }, [requestedMode]);
  useIsoLayoutEffect(() => {
    if (!interactive || !rootRef.current) return;
    return attachInteraction(rootRef.current, () => resolveMotion(motion)).dispose;
  }, [interactive, motion, rootRef]);

  useIsoLayoutEffect(() => {
    const lens = lensRef.current, element = rootRef.current;
    if (!lens || !element) return;
    let raf = 0, heldFilter: string | null = null;
    const nested = Boolean(element.parentElement?.closest("[data-liquid-glass]"));
    const amount = refraction ?? (nested ? 8 : 18);

    const measure = () => {
      raf = 0;
      const w = Math.round(lens.offsetWidth), h = Math.round(lens.offsetHeight);
      if (w < 2 || h < 2) return;
      const radius = Math.round(resolveRadius(getComputedStyle(lens).borderTopLeftRadius, w, h));
      const bz = Math.round(bezel ?? Math.min(32, Math.min(w, h) / 2));
      const outline = squircleOutline(w, h, radius);
      const overlay = remember(overlayCache, `${w}x${h}r${radius}${dark ? "d" : "l"}`, () =>
        renderCanvases(w, h, radius, bz, dark, tintRGB).overlay?.toDataURL("image/png") ?? ""
      );
      if (mode !== "refract") {
        if (heldFilter) { releaseFilter(heldFilter); heldFilter = null; }
        setMap({ field: "", overlay, clip: outline.polygon, filterId: `frost|${w}|${h}` });
        return;
      }
      const field = remember(fieldCache, `${w}x${h}r${radius}b${bz}`, () =>
        renderCanvases(w, h, radius, bz, dark, tintRGB).field?.toDataURL("image/png") ?? ""
      );
      const filterId = `lgf${w}x${h}r${radius}b${bz}f${Math.round(amount * 10)}${dark ? "d" : "l"}${material === "regular" ? "R" : "C"}`;
      if (field) {
        const markup = filterMarkup({ w, h, field, material, appearance, refraction: amount, dispersion, tint: tintRGB, nested });
        if (heldFilter && heldFilter !== filterId) releaseFilter(heldFilter);
        acquireFilter(filterId, markup);
        heldFilter = filterId;
      }
      setMap({ field, overlay, clip: outline.polygon, filterId });
    };
    const observer = new ResizeObserver(() => { if (!raf) raf = requestAnimationFrame(measure); });
    measure();
    observer.observe(lens);
    return () => { observer.disconnect(); cancelAnimationFrame(raf); if (heldFilter) releaseFilter(heldFilter); };
  }, [mode, bezel, appearance, material, tint, dark, tintRGB, refraction, dispersion, rootRef]);

  const refracting = mode === "refract" && map !== null && map.field !== "";
  const cssTone = `saturate(${saturation}) brightness(${dark ? brightness * 0.88 : brightness})`;
  const engineBlur = engine === "webkit" ? Math.min(fallbackBlur, 16) : fallbackBlur;
  const backdrop = refracting ? `url(#${map!.filterId})${blur > 0 ? ` blur(${blur}px)` : ""}` : `blur(${engineBlur}px) ${cssTone}`;

  const layers = (
    <>
      <span
        ref={lensRef}
        aria-hidden
        style={{ position: "absolute", inset: 0, zIndex: -1, borderRadius: "inherit", pointerEvents: "none", backdropFilter: backdrop, WebkitBackdropFilter: backdrop, clipPath: map?.clip }}
      />
      {map?.overlay && (
        <span
          aria-hidden
          style={{ position: "absolute", inset: -2, zIndex: -1, pointerEvents: "none", backgroundImage: `url(${map.overlay})`, backgroundSize: "100% 100%", backgroundRepeat: "no-repeat" }}
        />
      )}
      {!refracting && material === "regular" && (
        <span aria-hidden style={{ position: "absolute", inset: 0, zIndex: -1, borderRadius: "inherit", pointerEvents: "none", backgroundColor: dark ? "rgb(16 16 18 / 0.55)" : "rgb(255 255 255 / 0.45)" }} />
      )}
      {interactive && (
        <span
          aria-hidden
          style={{
            position: "absolute", inset: 0, zIndex: -1, borderRadius: "inherit", pointerEvents: "none",
            backgroundImage: "radial-gradient(var(--lg-glow-size, 64px) circle at var(--lg-glow-x, 50%) var(--lg-glow-y, 50%), color-mix(in srgb, rgb(255 255 255 / 0.35) calc(var(--lg-glow, 0) * 100%), transparent), transparent 65%)",
          }}
        />
      )}
    </>
  );
  return { mode: refracting ? "refract" : "frost", layers };
}

export const LiquidGlass = React.forwardRef<HTMLDivElement, LiquidGlassProps>(
  ({ material = "clear", appearance = "light", refraction, bezel, blur, saturation, brightness, dispersion, fallbackBlur, mode, interactive = false, motion, fluid, tint, className, style, children, ...props }, ref) => {
    const rootRef = React.useRef<HTMLDivElement | null>(null);
    const glass = useLiquidGlass({ material, appearance, refraction, bezel, blur, saturation, brightness, dispersion, fallbackBlur, mode, interactive, motion, fluid, tint }, rootRef);
    return (
      <div
        ref={(el) => { rootRef.current = el; if (typeof ref === "function") ref(el); else if (ref) ref.current = el; }}
        data-liquid-glass={glass.mode}
        className={cn("relative isolate rounded-3xl", className)}
        style={{ ...COMPONENT_THEME, boxShadow: "var(--lg-shadow)", ...style }}
        {...props}
      >
        {glass.layers}
        {children}
      </div>
    );
  }
);

export const LiquidGlassButton = React.forwardRef<HTMLButtonElement, LiquidGlassButtonProps>(
  ({ material = "clear", appearance = "light", size = "default", refraction, bezel, blur, saturation, brightness, dispersion, fallbackBlur, mode, interactive = true, motion, fluid, tint, className, style, children, ...props }, ref) => {
    const rootRef = React.useRef<HTMLButtonElement | null>(null);
    const glass = useLiquidGlass({ material, appearance, refraction, bezel, blur, saturation, brightness, dispersion, fallbackBlur, mode, interactive, motion, fluid, tint }, rootRef);
    return (
      <button
        ref={(el) => { rootRef.current = el; if (typeof ref === "function") ref(el); else if (ref) ref.current = el; }}
        data-liquid-glass={glass.mode}
        className={cn("relative isolate inline-flex cursor-pointer select-none items-center justify-center gap-2 rounded-full border-0 bg-transparent outline-none", SIZE_CLS[size], className)}
        style={{ ...COMPONENT_THEME, boxShadow: "var(--lg-shadow)", ...style }}
        {...props}
      >
        {glass.layers}
        {children}
      </button>
    );
  }
);

