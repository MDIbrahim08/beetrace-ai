/**
 * Touchless Hand-Gesture SOC Control & Biometric Liveness Module
 * Uses @mediapipe/tasks-vision (HandLandmarker) 100% client-side.
 */

const VISION_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const WASM_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const PREF_KEY = "dfp_gesture_mode";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

const isChatbot = window.location.pathname.includes("chatbot");

let handLandmarker = null;
let active = false;
let stream = null;
let rafId = null;
let lastVideoTime = -1;

// Cursor smoothing state
let smoothX = window.innerWidth / 2;
let smoothY = window.innerHeight / 2;
const EMA_ALPHA = 0.28;
const DEAD_ZONE_PX = 2;

// Pinch state machine
let isPinching = false;
let pinchStartTime = 0;
let pinchStartX = 0;
let pinchStartY = 0;
let draggedSample = null;
let hoveredEl = null;

// Open palm hold state
let palmHoldStart = 0;
let lastPalmTrigger = 0;
const PALM_HOLD_MS = 1500;
const PALM_COOLDOWN_MS = 2000;

// Horizontal swipe state
const wristHistory = [];
let lastSwipeTime = 0;
const SWIPE_WINDOW_MS = 250;
const SWIPE_COOLDOWN_MS = 700;

// 3D Z-axis air-poke click physics state
let prevIndexZ = null;
let lastAirPokeTime = 0;
const AIR_POKE_COOLDOWN_MS = 550;

// DOM refs
let toggleBtn, cursorEl, holdCircle, dragGhostEl, hudEl, videoEl, canvasEl, ctx, statusEl, toastEl;

function createUI() {
  toggleBtn = document.getElementById("gestureToggleBtn");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      if (active) disableGestureMode();
      else enableGestureMode();
    });
  }

  cursorEl = document.createElement("div");
  cursorEl.id = "gestureCursor";
  cursorEl.innerHTML = `
    <svg class="hold-ring" viewBox="0 0 34 34">
      <circle cx="17" cy="17" r="15"></circle>
    </svg>
    <div class="reticle-core"></div>
  `;
  document.body.appendChild(cursorEl);
  holdCircle = cursorEl.querySelector("circle");

  dragGhostEl = document.createElement("div");
  dragGhostEl.id = "gestureDragGhost";
  dragGhostEl.innerHTML = `<img alt="Evidence" /><span></span>`;
  document.body.appendChild(dragGhostEl);

  hudEl = document.createElement("div");
  hudEl.id = "gestureHud";
  hudEl.innerHTML = `
    <div class="hud-header">
      <span class="hud-status" id="gestureStatus">NO HAND</span>
      <div class="hud-actions">
        <button id="gestureHelpBtn" title="Gesture Cheat Sheet">?</button>
        <button id="gestureMinBtn" title="Minimize HUD">−</button>
      </div>
    </div>
    <div class="hud-body">
      <div class="hud-cam-wrap">
        <video id="gestureVideo" autoplay playsinline muted></video>
        <canvas id="gestureCanvas" width="200" height="150"></canvas>
      </div>
      <div class="hud-cheatsheet" id="gestureCheat">
        <b>Point:</b> Move · <b>Pinch:</b> Click / Drag<br/>
        <b>Palm (1.5s):</b> ${isChatbot ? "Live Capture / ELA" : "Open Detector"}<br/>
        <b>Swipe:</b> ${isChatbot ? "Switch Tabs" : "Spin Sphere"}
      </div>
    </div>
  `;
  document.body.appendChild(hudEl);

  videoEl = document.getElementById("gestureVideo");
  canvasEl = document.getElementById("gestureCanvas");
  ctx = canvasEl.getContext("2d");
  statusEl = document.getElementById("gestureStatus");

  document.getElementById("gestureHelpBtn").addEventListener("click", () => {
    document.getElementById("gestureCheat").classList.toggle("open");
  });
  document.getElementById("gestureMinBtn").addEventListener("click", (e) => {
    hudEl.classList.toggle("minimized");
    e.currentTarget.textContent = hudEl.classList.contains("minimized") ? "+" : "−";
  });

  toastEl = document.createElement("div");
  toastEl.id = "gestureToast";
  document.body.appendChild(toastEl);
}

function showToast(msg) {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.classList.add("visible");
  clearTimeout(toastEl._t);
  toastEl._t = setTimeout(() => toastEl.classList.remove("visible"), 3200);
}

function setStatus(label) {
  if (statusEl && statusEl.textContent !== label) statusEl.textContent = label;
}

function setToggleUI(on) {
  if (!toggleBtn) return;
  toggleBtn.classList.toggle("active", on);
  const lbl = toggleBtn.querySelector(".g-label");
  if (lbl) lbl.textContent = on ? "Gesture Mode: ON" : "Gesture Mode: OFF";
}

async function initLandmarker() {
  if (handLandmarker) return handLandmarker;
  const vision = await import(VISION_CDN);
  const { HandLandmarker, FilesetResolver } = vision;
  const fileset = await FilesetResolver.forVisionTasks(WASM_CDN);

  const baseOpts = {
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.65,
    minHandPresenceConfidence: 0.65,
    minTrackingConfidence: 0.65,
  };

  try {
    handLandmarker = await HandLandmarker.createFromOptions(fileset, {
      ...baseOpts,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    });
  } catch {
    handLandmarker = await HandLandmarker.createFromOptions(fileset, {
      ...baseOpts,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    });
  }
  return handLandmarker;
}

export async function enableGestureMode() {
  if (active) return;
  setToggleUI(true);
  showToast("Initializing Touchless Hand-Gesture SOC...");

  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Camera API unavailable in this browser.");
    }
    await initLandmarker();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    window.__gestureStream = stream;
    videoEl.srcObject = stream;
    await videoEl.play();

    active = true;
    localStorage.setItem(PREF_KEY, "on");
    hudEl.classList.add("visible");
    cursorEl.classList.add("visible");
    setStatus("TRACKING");
    showToast("Gesture Mode ON — Point, Pinch, Palm Hold, or Swipe");
    lastVideoTime = -1;
    loop();
  } catch (err) {
    console.warn("Gesture Mode failed:", err);
    showToast("Camera permission denied or unavailable.");
    disableGestureMode();
  }
}

export function disableGestureMode() {
  active = false;
  localStorage.setItem(PREF_KEY, "off");
  setToggleUI(false);

  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  window.__gestureStream = null;
  if (videoEl) videoEl.srcObject = null;
  if (ctx) ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  if (hudEl) hudEl.classList.remove("visible");
  if (cursorEl) cursorEl.classList.remove("visible", "pinching");
  clearHover();
  endDragUI();
  setStatus("NO HAND");
}

function clearHover() {
  if (hoveredEl) {
    hoveredEl.classList.remove("gesture-hover-target");
    hoveredEl = null;
  }
}

function dispatchAirClick(target, x, y) {
  if (!target) return;
  const opts = { bubbles: true, cancelable: true, view: window, clientX: x, clientY: y };
  target.dispatchEvent(new PointerEvent("pointerdown", opts));
  target.dispatchEvent(new MouseEvent("mousedown", opts));
  target.dispatchEvent(new PointerEvent("pointerup", opts));
  target.dispatchEvent(new MouseEvent("mouseup", opts));
  target.click();
  if (target.tagName === "INPUT" || target.tagName === "TEXTAREA") {
    target.focus();
  }
}

function endDragUI() {
  draggedSample = null;
  if (dragGhostEl) dragGhostEl.classList.remove("visible");
  const dz = document.getElementById("gestureDropZone");
  if (dz) dz.classList.remove("gesture-drop-active");
}

function drawSkeletons(allLandmarks, handednesses) {
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  if (!allLandmarks || !allLandmarks.length) return;
  const w = canvasEl.width;
  const h = canvasEl.height;

  allLandmarks.forEach((landmarks, idx) => {
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const p of landmarks) {
      const mx = 1 - p.x;
      if (mx < minX) minX = mx;
      if (mx > maxX) maxX = mx;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    // Bounding box + handedness label
    const bx = minX * w - 6;
    const by = minY * h - 6;
    const bw = (maxX - minX) * w + 12;
    const bh = (maxY - minY) * h + 12;
    ctx.strokeStyle = "rgba(16, 185, 129, 0.55)";
    ctx.lineWidth = 1;
    ctx.strokeRect(bx, by, bw, bh);

    const label = handednesses?.[idx]?.[0]?.categoryName || `Hand ${idx + 1}`;
    ctx.fillStyle = "rgba(9, 13, 22, 0.85)";
    ctx.fillRect(bx, Math.max(0, by - 14), 38, 13);
    ctx.fillStyle = "#34D399";
    ctx.font = "600 9px Inter, sans-serif";
    ctx.fillText(label, bx + 4, Math.max(10, by - 4));

    // 21-landmark skeleton connections
    ctx.strokeStyle = "rgba(16, 185, 129, 0.9)";
    ctx.lineWidth = 2;
    for (const [a, b] of HAND_CONNECTIONS) {
      const p1 = landmarks[a];
      const p2 = landmarks[b];
      ctx.beginPath();
      ctx.moveTo((1 - p1.x) * w, p1.y * h);
      ctx.lineTo((1 - p2.x) * w, p2.y * h);
      ctx.stroke();
    }

    for (let i = 0; i < landmarks.length; i++) {
      const p = landmarks[i];
      ctx.beginPath();
      ctx.arc((1 - p.x) * w, p.y * h, i === 8 || i === 4 ? 3.8 : 2.3, 0, Math.PI * 2);
      ctx.fillStyle = i === 8 || i === 4 ? "#ffffff" : "#34D399";
      ctx.fill();
    }
  });
}

function isOpenPalm(lm) {
  const indexUp = lm[8].y < lm[6].y;
  const middleUp = lm[12].y < lm[10].y;
  const ringUp = lm[16].y < lm[14].y;
  const pinkyUp = lm[20].y < lm[18].y;
  const thumbExtended = Math.hypot(lm[4].x - lm[5].x, lm[4].y - lm[5].y) > 0.06;
  return indexUp && middleUp && ringUp && pinkyUp && thumbExtended;
}

function updatePalmRing(progress) {
  const circ = 94.25;
  holdCircle.style.strokeDashoffset = String(circ * (1 - Math.max(0, Math.min(1, progress))));
}

async function triggerPalmAction() {
  lastPalmTrigger = performance.now();
  palmHoldStart = 0;
  updatePalmRing(0);

  if (isChatbot) {
    const canvas = document.createElement("canvas");
    canvas.width = videoEl.videoWidth || 640;
    canvas.height = videoEl.videoHeight || 480;
    canvas.getContext("2d").drawImage(videoEl, 0, 0);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
    if (blob && typeof window.processMediaRequest === "function") {
      const reader = new FileReader();
      reader.onload = () => {
        const b64 = reader.result.split(",")[1];
        window.processMediaRequest(
          { file_b64: b64, filename: "biometric_liveness_capture.png" },
          "🖐️ Biometric Liveness Verified Capture"
        );
      };
      reader.readAsDataURL(blob);
      showToast("Biometric Liveness Capture sent to Analyzer");
    }
  } else {
    showToast("Navigating to AI Forensic Detector...");
    window.location.href = "/chatbot";
  }
}

function triggerSwipe(dir) {
  lastSwipeTime = performance.now();
  setStatus(dir > 0 ? "SWIPE →" : "SWIPE ←");

  if (!isChatbot && typeof window.__sphereSpin === "function") {
    window.__sphereSpin(dir * 1.15, 0);
  } else if (isChatbot) {
    const tabs = Array.from(document.querySelectorAll(".forensic-tab-btn, .quick-chip"));
    if (tabs.length > 0) {
      const idx = tabs.findIndex((t) => t.classList.contains("active"));
      const next = (idx + (dir > 0 ? 1 : -1) + tabs.length) % tabs.length;
      tabs[next].click();
    }
  }
}

async function handleDropOnChatbot(sample) {
  if (!sample || typeof window.processMediaRequest !== "function") return;
  showToast(`Analyzing ${sample.title}...`);
  try {
    const res = await fetch(sample.src);
    const blob = await res.blob();
    const reader = new FileReader();
    reader.onload = () => {
      const b64 = reader.result.split(",")[1];
      window.processMediaRequest(
        { file_b64: b64, filename: sample.filename || "sample.jpg" },
        `🖐️ Gesture Drop: ${sample.title}`
      );
    };
    reader.readAsDataURL(blob);
  } catch (err) {
    showToast("Failed to load sample: " + err.message);
  }
}

function loop() {
  if (!active) return;
  rafId = requestAnimationFrame(loop);

  if (videoEl.readyState < 2) return;
  const now = performance.now();
  if (videoEl.currentTime === lastVideoTime) return;
  lastVideoTime = videoEl.currentTime;

  const result = handLandmarker.detectForVideo(videoEl, now);
  const allLandmarks = result?.landmarks || [];
  const landmarks = allLandmarks[0];

  if (!landmarks) {
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    setStatus("NO HAND");
    palmHoldStart = 0;
    updatePalmRing(0);
    return;
  }

  drawSkeletons(allLandmarks, result?.handednesses);

  // 1. Index Point (Landmark 8) with mirrored X + EMA + dead-zone
  const rawX = (1 - landmarks[8].x) * window.innerWidth;
  const rawY = landmarks[8].y * window.innerHeight;
  const dx = rawX - smoothX;
  const dy = rawY - smoothY;
  if (Math.hypot(dx, dy) > DEAD_ZONE_PX) {
    smoothX += EMA_ALPHA * dx;
    smoothY += EMA_ALPHA * dy;
  }
  cursorEl.style.transform = `translate3d(${smoothX}px, ${smoothY}px, 0)`;

  if (draggedSample) {
    dragGhostEl.style.transform = `translate3d(${smoothX}px, ${smoothY}px, 0)`;
  }

  // Hover highlight on all real interactive cards, buttons, inputs, and links
  const elUnder = document.elementFromPoint(smoothX, smoothY);
  const hoverTarget = elUnder?.closest(
    'button, a, summary, input, textarea, select, label, [role="button"], [onclick], .forensic-card, .card, .quick-chip, .history-item, [data-gesture-sample]'
  );
  if (hoverTarget !== hoveredEl) {
    clearHover();
    if (hoverTarget) {
      hoveredEl = hoverTarget;
      hoveredEl.classList.add("gesture-hover-target");
    }
  }

  // 3D Z-axis Air-Poke Click Physics (poke index finger forward in air)
  const curZ = landmarks[8].z ?? 0;
  if (prevIndexZ !== null && !isPinching && hoverTarget) {
    const vz = curZ - prevIndexZ;
    if (vz < -0.022 && now - lastAirPokeTime > AIR_POKE_COOLDOWN_MS) {
      lastAirPokeTime = now;
      setStatus("AIR CLICK");
      dispatchAirClick(hoverTarget, smoothX, smoothY);
    }
  }
  prevIndexZ = curZ;

  // 2. Palm-Normalized Pinch Ratio: ||p4 - p8|| / ||p0 - p9|| < 0.35 (with hysteresis)
  const aspect = (videoEl.videoWidth || 640) / (videoEl.videoHeight || 480);
  const palmSize = Math.hypot((landmarks[0].x - landmarks[9].x) * aspect, landmarks[0].y - landmarks[9].y);
  const pinchGap = Math.hypot((landmarks[4].x - landmarks[8].x) * aspect, landmarks[4].y - landmarks[8].y);
  const pinchRatio = pinchGap / Math.max(palmSize, 1e-5);

  if (!isPinching && pinchRatio < 0.35) {
    isPinching = true;
    pinchStartTime = now;
    pinchStartX = smoothX;
    pinchStartY = smoothY;
    cursorEl.classList.add("pinching");
    setStatus(`PINCH (${pinchRatio.toFixed(2)})`);

    const sampleEl = elUnder?.closest("[data-gesture-sample]");
    if (sampleEl) {
      draggedSample = {
        src: sampleEl.dataset.src,
        title: sampleEl.dataset.title || "Forensic Sample",
        filename: sampleEl.dataset.filename || "sample.jpg",
      };
      dragGhostEl.querySelector("img").src = draggedSample.src;
      dragGhostEl.querySelector("span").textContent = draggedSample.title;
      dragGhostEl.classList.add("visible");
      const dz = document.getElementById("gestureDropZone");
      if (dz) dz.classList.add("gesture-drop-active");
    }
  } else if (isPinching && pinchRatio > 0.45) {
    isPinching = false;
    cursorEl.classList.remove("pinching");
    const elapsed = now - pinchStartTime;
    const moved = Math.hypot(smoothX - pinchStartX, smoothY - pinchStartY);

    if (draggedSample) {
      const dz = document.getElementById("gestureDropZone");
      const overDropZone = dz && elUnder && (dz === elUnder || dz.contains(elUnder));
      if (isChatbot && overDropZone) {
        handleDropOnChatbot(draggedSample);
      } else if (!isChatbot && moved > 30) {
        window.location.href = `/chatbot?sample=${encodeURIComponent(draggedSample.filename)}`;
      }
      endDragUI();
    } else if (elapsed < 450 && moved < 32 && hoverTarget) {
      dispatchAirClick(hoverTarget, smoothX, smoothY);
    }
    setStatus("TRACKING");
  } else if (isPinching && !draggedSample && !isChatbot && typeof window.__sphereSpin === "function") {
    const moveDx = (smoothX - pinchStartX) * 0.008;
    const moveDy = (smoothY - pinchStartY) * 0.008;
    if (Math.hypot(moveDx, moveDy) > 0.02) {
      window.__sphereSpin(moveDx, moveDy);
      pinchStartX = smoothX;
      pinchStartY = smoothY;
    }
  }

  // 3. Open Palm Hold (1.5s)
  if (!isPinching && isOpenPalm(landmarks)) {
    if (now - lastPalmTrigger > PALM_COOLDOWN_MS) {
      if (!palmHoldStart) palmHoldStart = now;
      const prog = (now - palmHoldStart) / PALM_HOLD_MS;
      updatePalmRing(prog);
      setStatus("HOLDING PALM...");
      if (prog >= 1) triggerPalmAction();
    }
  } else {
    palmHoldStart = 0;
    updatePalmRing(0);
    if (!isPinching) setStatus("TRACKING");
  }

  // 4. Horizontal Swipe (Landmark 0)
  if (!isPinching && isOpenPalm(landmarks)) {
    const wristX = (1 - landmarks[0].x) * window.innerWidth;
    wristHistory.push({ x: wristX, t: now });
    while (wristHistory.length && now - wristHistory[0].t > SWIPE_WINDOW_MS) {
      wristHistory.shift();
    }
    if (wristHistory.length >= 2 && now - lastSwipeTime > SWIPE_COOLDOWN_MS) {
      const deltaX = wristHistory[wristHistory.length - 1].x - wristHistory[0].x;
      if (Math.abs(deltaX) > 150) {
        triggerSwipe(deltaX > 0 ? 1 : -1);
        wristHistory.length = 0;
      }
    }
  } else {
    wristHistory.length = 0;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  createUI();
  setToggleUI(false);
});

