import { useEffect, useRef } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { BeeBrainRL } from "@/lib/beeBrainRL";

const BEE_GLB =
  "https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20261017_132918_e8364d8f-7df2-4788-a725-dec28ec19af8.glb";
const WING_TEX =
  "https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20261017_132814_3a56ac14-47d8-4e49-a163-94234dea5639.png";

export interface BeeCanvasProps {
  scanning: boolean;
  xray?: boolean;
  brainRef?: React.MutableRefObject<BeeBrainRL>;
  danceTrigger?: number;
  onBeeClick?: () => void;
}

export function BeeCanvas({
  scanning,
  xray = false,
  brainRef,
  danceTrigger = 0,
  onBeeClick,
}: BeeCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const scanningRef = useRef(scanning);
  scanningRef.current = scanning;
  const xrayRef = useRef(xray);
  xrayRef.current = xray;
  const onBeeClickRef = useRef(onBeeClick);
  onBeeClickRef.current = onBeeClick;

  const fallbackBrainRef = useRef(new BeeBrainRL());
  const activeBrainRef = brainRef ?? fallbackBrainRef;

  const danceTimerRef = useRef(0);
  const prevTriggerRef = useRef(danceTrigger);
  if (danceTrigger !== prevTriggerRef.current) {
    prevTriggerRef.current = danceTrigger;
    danceTimerRef.current = 1.25;
  }

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

    const camera = new THREE.PerspectiveCamera(30, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 0, 10);

    const onResize = () => {
      renderer.setSize(window.innerWidth, window.innerHeight, false);
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
    };
    window.addEventListener("resize", onResize);

    scene.add(new THREE.HemisphereLight(0xf2eeff, 0x7a62c9, 1.3));
    const key = new THREE.DirectionalLight(0xfff1d6, 2.6);
    key.position.set(3, 5, 6);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0xc8b8ff, 2.2);
    rim.position.set(-5, 2, -4);
    scene.add(rim);

    const flight = new THREE.Group();
    const beeRoot = new THREE.Group();
    flight.add(beeRoot);
    scene.add(flight);

    // ─── 3D Neural Network Brain Inside the Bee ────────────────────
    const brainGroup = new THREE.Group();
    brainGroup.position.set(0.06, 0.04, 0);
    beeRoot.add(brainGroup);

    const auraGeo = new THREE.SphereGeometry(0.18, 20, 20);
    const auraMat = new THREE.MeshBasicMaterial({
      color: 0x7c5dfa,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    });
    const auraMesh = new THREE.Mesh(auraGeo, auraMat);
    brainGroup.add(auraMesh);

    const inputPos: THREE.Vector3[] = [-0.075, -0.025, 0.025, 0.075].map(
      (z, idx) => new THREE.Vector3(0.11, (idx % 2 === 0 ? 0.035 : -0.035), z)
    );
    const hiddenPos: THREE.Vector3[] = Array.from({ length: 6 }, (_, i) => {
      const a = (i / 6) * Math.PI * 2;
      return new THREE.Vector3(0.0, Math.sin(a) * 0.065, Math.cos(a) * 0.075);
    });
    const outputPos: THREE.Vector3[] = [
      new THREE.Vector3(-0.1, 0.03, 0.04),
      new THREE.Vector3(-0.1, -0.03, -0.04),
    ];

    const neuronGeo = new THREE.SphereGeometry(0.017, 12, 12);
    const inputMeshes: THREE.Mesh[] = [];
    const hiddenMeshes: THREE.Mesh[] = [];
    const outputMeshes: THREE.Mesh[] = [];

    for (const p of inputPos) {
      const m = new THREE.Mesh(
        neuronGeo,
        new THREE.MeshBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.9 })
      );
      m.position.copy(p);
      brainGroup.add(m);
      inputMeshes.push(m);
    }
    for (const p of hiddenPos) {
      const m = new THREE.Mesh(
        neuronGeo,
        new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.9 })
      );
      m.position.copy(p);
      brainGroup.add(m);
      hiddenMeshes.push(m);
    }
    for (const [k, p] of outputPos.entries()) {
      const m = new THREE.Mesh(
        neuronGeo,
        new THREE.MeshBasicMaterial({
          color: k === 0 ? 0x34d399 : 0xf87171,
          transparent: true,
          opacity: 0.95,
        })
      );
      m.position.copy(p);
      m.scale.setScalar(1.25);
      brainGroup.add(m);
      outputMeshes.push(m);
    }

    // 4*6 + 6*2 = 36 synaptic connections
    const synCount = 36;
    const synPositions = new Float32Array(synCount * 2 * 3);
    const synColors = new Float32Array(synCount * 2 * 3);
    let ptr = 0;
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 6; j++) {
        synPositions.set([inputPos[i].x, inputPos[i].y, inputPos[i].z], ptr * 3);
        synPositions.set([hiddenPos[j].x, hiddenPos[j].y, hiddenPos[j].z], (ptr + 1) * 3);
        ptr += 2;
      }
    }
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 2; k++) {
        synPositions.set([hiddenPos[j].x, hiddenPos[j].y, hiddenPos[j].z], ptr * 3);
        synPositions.set([outputPos[k].x, outputPos[k].y, outputPos[k].z], (ptr + 1) * 3);
        ptr += 2;
      }
    }
    const synGeo = new THREE.BufferGeometry();
    synGeo.setAttribute("position", new THREE.BufferAttribute(synPositions, 3));
    synGeo.setAttribute("color", new THREE.BufferAttribute(synColors, 3));
    const synMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const synLines = new THREE.LineSegments(synGeo, synMat);
    brainGroup.add(synLines);

    // ─── Synaptic Spark Particles Around the Bee ───────────────────
    const sparkCount = 28;
    const sparkPos = new Float32Array(sparkCount * 3);
    const sparkVel = Array.from({ length: sparkCount }, () => new THREE.Vector3());
    const sparkGeo = new THREE.BufferGeometry();
    sparkGeo.setAttribute("position", new THREE.BufferAttribute(sparkPos, 3));
    const sparkMat = new THREE.PointsMaterial({
      color: 0xfbbf24,
      size: 0.045,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const sparkPoints = new THREE.Points(sparkGeo, sparkMat);
    beeRoot.add(sparkPoints);

    const triggerSparks = () => {
      sparkMat.opacity = 1.0;
      for (let i = 0; i < sparkCount; i++) {
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        const spd = 0.55 + Math.random() * 0.9;
        sparkPos[i * 3] = 0;
        sparkPos[i * 3 + 1] = 0;
        sparkPos[i * 3 + 2] = 0;
        sparkVel[i].set(
          Math.sin(phi) * Math.cos(theta) * spd,
          Math.cos(phi) * spd,
          Math.sin(phi) * Math.sin(theta) * spd
        );
      }
      sparkGeo.attributes.position.needsUpdate = true;
    };

    const bodyMaterials: THREE.Material[] = [];
    const flapGroups: THREE.Group[] = [];
    let beeLoaded = false;
    let dead = false;

    // ─── Web Audio API Bee Flying & Wing-Flutter Sound ─────────────
    let audioCtx: AudioContext | null = null;
    let buzzGain: GainNode | null = null;
    let buzzOsc1: OscillatorNode | null = null;
    let buzzOsc2: OscillatorNode | null = null;
    let buzzPanner: StereoPannerNode | null = null;

    const ensureAudio = () => {
      if (audioCtx) {
        if (audioCtx.state === "suspended") void audioCtx.resume();
        return;
      }
      const AC = window.AudioContext || (window as any).webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();

      buzzOsc1 = audioCtx.createOscillator();
      buzzOsc1.type = "sawtooth";
      buzzOsc1.frequency.value = 185;

      buzzOsc2 = audioCtx.createOscillator();
      buzzOsc2.type = "triangle";
      buzzOsc2.frequency.value = 370;

      const lfo = audioCtx.createOscillator();
      lfo.type = "sine";
      lfo.frequency.value = 22; // wing-beat flutter modulation
      const lfoGain = audioCtx.createGain();
      lfoGain.gain.value = 14;
      lfo.connect(lfoGain);
      lfoGain.connect(buzzOsc1.frequency);

      const filter = audioCtx.createBiquadFilter();
      filter.type = "bandpass";
      filter.frequency.value = 310;
      filter.Q.value = 1.6;

      buzzGain = audioCtx.createGain();
      buzzGain.gain.value = 0;

      buzzPanner = audioCtx.createStereoPanner ? audioCtx.createStereoPanner() : null;

      buzzOsc1.connect(filter);
      buzzOsc2.connect(filter);
      filter.connect(buzzGain);
      if (buzzPanner) {
        buzzGain.connect(buzzPanner);
        buzzPanner.connect(audioCtx.destination);
      } else {
        buzzGain.connect(audioCtx.destination);
      }

      buzzOsc1.start();
      buzzOsc2.start();
      lfo.start();
    };

    function createWingTexture(): Promise<THREE.CanvasTexture | null> {
      return new Promise((resolve) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
          const c = document.createElement("canvas");
          c.width = 1024;
          c.height = 576;
          const cx = c.getContext("2d");
          if (!cx) return resolve(null);
          cx.drawImage(img, 0, 0, 1024, 576);
          const id = cx.getImageData(0, 0, 1024, 576);
          const d = id.data;
          for (let i = 0; i < d.length; i += 4) {
            const r = d[i], g = d[i + 1], b = d[i + 2];
            const l = (r * 0.3 + g * 0.59 + b * 0.11) / 255;
            const alpha = Math.max(0, Math.min(1, (l - 0.035) * 4.2)) * 255;
            d[i] = Math.min(255, r * 1.5 + 30);
            d[i + 1] = Math.min(255, g * 1.5 + 30);
            d[i + 2] = Math.min(255, b * 1.5 + 40);
            d[i + 3] = alpha;
          }
          cx.putImageData(id, 0, 0);
          const tex = new THREE.CanvasTexture(c);
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.needsUpdate = true;
          resolve(tex);
        };
        img.onerror = () => resolve(null);
        img.src = WING_TEX;
      });
    }

    function attachWings(anchor: THREE.Vector3, tex: THREE.CanvasTexture | null) {
      if (!tex) return;
      const specs = [
        { span: 0.72, sweep: -0.42, phase: 0, lift: 0.02 },
        { span: 0.52, sweep: -0.95, phase: -0.5, lift: -0.01 },
      ];
      const offsets = [
        { off: 0, op: 0.95 },
        { off: 0.55, op: 0.28 },
        { off: -0.55, op: 0.28 },
      ];
      for (const side of [1, -1]) {
        const sideGroup = new THREE.Group();
        sideGroup.position.copy(anchor);
        if (side === -1) sideGroup.scale.z = -1;
        beeRoot.add(sideGroup);
        for (const w of specs) {
          const sweepGroup = new THREE.Group();
          sweepGroup.rotation.y = w.sweep;
          sweepGroup.position.y = w.lift;
          sideGroup.add(sweepGroup);
          const geo = new THREE.PlaneGeometry(w.span, (w.span * 9) / 16);
          geo.translate(w.span / 2 - w.span * 0.03, 0, 0);
          geo.rotateX(-Math.PI / 2);
          geo.rotateY(-Math.PI / 2);
          for (const o of offsets) {
            const fg = new THREE.Group();
            const mat = new THREE.MeshBasicMaterial({
              map: tex,
              transparent: true,
              opacity: o.op,
              side: THREE.DoubleSide,
              depthWrite: false,
              color: 0xffffff,
            });
            fg.add(new THREE.Mesh(geo, mat));
            fg.userData.phase = w.phase + o.off;
            sweepGroup.add(fg);
            flapGroups.push(fg);
          }
        }
      }
    }

    const loader = new GLTFLoader();
    Promise.all([
      new Promise<any>((res, rej) => loader.load(BEE_GLB, res, undefined, rej)),
      createWingTexture(),
    ])
      .then(([gltf, wingTex]) => {
        if (dead) return;
        const model = gltf.scene;
        model.traverse((o: any) => {
          if (o.isMesh) {
            o.frustumCulled = false;
            if (o.material) {
              o.material.envMapIntensity = 0.7;
              bodyMaterials.push(o.material);
            }
          }
        });
        const holder = new THREE.Group();
        holder.add(model);
        model.rotation.set(0, Math.PI / 2, 0);
        const box = new THREE.Box3().setFromObject(holder);
        const size = new THREE.Vector3();
        box.getSize(size);
        model.scale.multiplyScalar(1 / Math.max(size.x, size.y, size.z));
        box.setFromObject(holder);
        const center = new THREE.Vector3();
        box.getCenter(center);
        model.position.sub(center);
        box.setFromObject(holder);
        beeRoot.add(holder);

        const anchor = new THREE.Vector3(
          box.min.x + (box.max.x - box.min.x) * 0.66,
          box.max.y * 0.86,
          (box.max.z - box.min.z) * 0.05
        );
        attachWings(anchor, wingTex);
        beeLoaded = true;
      })
      .catch(() => {});

    // ─── Real-Time Pointer Play State ──────────────────────────────
    const mouseNdc = { x: 0, y: 0 };
    const dragOffset = { x: 0, y: 0, yaw: 0, pitch: 0 };
    let isDragging = false;
    let dragStart = { x: 0, y: 0 };
    let dragMoved = false;
    let hovered = false;

    const getBeeNdc = () => {
      const p = flight.position.clone().project(camera);
      return { x: p.x, y: p.y };
    };

    const onPointerMove = (e: PointerEvent) => {
      mouseNdc.x = (e.clientX / (window.innerWidth || 1)) * 2 - 1;
      mouseNdc.y = -(e.clientY / (window.innerHeight || 1)) * 2 + 1;

      const b = getBeeNdc();
      const dist = Math.hypot(mouseNdc.x - b.x, mouseNdc.y - b.y);
      hovered = dist < 0.22;

      if (isDragging) {
        const dx = mouseNdc.x - dragStart.x;
        const dy = mouseNdc.y - dragStart.y;
        if (Math.hypot(dx, dy) > 0.015) dragMoved = true;
        dragOffset.x = dx * 0.7;
        dragOffset.y = dy * 0.7;
        dragOffset.yaw = dx * 220;
        dragOffset.pitch = -dy * 0.85;
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      ensureAudio();
      mouseNdc.x = (e.clientX / (window.innerWidth || 1)) * 2 - 1;
      mouseNdc.y = -(e.clientY / (window.innerHeight || 1)) * 2 + 1;
      const b = getBeeNdc();
      const dist = Math.hypot(mouseNdc.x - b.x, mouseNdc.y - b.y);
      if (dist < 0.24) {
        isDragging = true;
        dragMoved = false;
        dragStart = { x: mouseNdc.x, y: mouseNdc.y };
      }
    };

    const onPointerUp = () => {
      if (isDragging && !dragMoved) {
        // Clicked the bee! Give RL reward + barrel roll + synaptic burst
        activeBrainRef.current.reinforce(1);
        danceTimerRef.current = 1.25;
        triggerSparks();
        onBeeClickRef.current?.();
      }
      isDragging = false;
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("pointerdown", onPointerDown, { passive: true });
    window.addEventListener("pointerup", onPointerUp, { passive: true });

    const DESKTOP_K = [
      { x: -0.03, y: -0.12, s: 1.00, yaw: 150 },
      { x: -0.30, y: -0.04, s: 1.00, yaw: 125 },
      { x:  0.22, y: -0.30, s: 1.00, yaw: 40 },
      { x: -0.22, y:  0.02, s: 0.96, yaw: 160 },
      { x:  0.40, y:  0.34, s: 0.30, yaw: 145 },
      { x:  0.40, y:  0.34, s: 0.28, yaw: 145 },
    ];
    const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
    const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
    const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
    const lerpAng��   ���]���]���]�����       @ .�             �~        A B S D F                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          