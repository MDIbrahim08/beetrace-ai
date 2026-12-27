<div align="center">

# 🐝 BeeTrace AI

**Multimodal Deepfake Detection & Digital Forensics Suite**

*See through every synthetic frame — across Image, Audio, and Video.*

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-5b3bd1?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Forensics-Image%20%7C%20Audio%20%7C%20Video-a3e635?style=for-the-badge&labelColor=0d0f17" alt="Modalities" />
  <img src="https://img.shields.io/badge/Privacy-Zero%20Retention-10b981?style=for-the-badge&labelColor=0d0f17" alt="Privacy" />
</p>

<br />

<img src="docs/assets/beetrace-hero.gif" alt="BeeTrace AI — Nano Banana Optical Forensic Scanner" width="100%" />

<sub><i>Hero visual crafted with Gemini Nano Banana &amp; rendered with HyperFrames at 112.35 BPM</i></sub>

</div>

---

## ⚡ Inside the Forensic Engine

<div align="center">
  <img src="docs/assets/beetrace-showcase.gif" alt="BeeTrace Pipeline, Dot-Matrix Scan & X-Ray RL Honeybee Core" width="100%" />
</div>

<br />

| Module | What It Inspects | Signal Output |
|---|---|---|
| **EfficientNetV2 + ViT** | Local texture artifacts + global spatial-temporal anomalies | Grad-CAM / Grad-CAM++ attention heatmaps |
| **Audio Spectral Detector** | MFCC / LFCC & spectral consistency for TTS / voice cloning | Fake vs. Real confidence separation |
| **rPPG Pulse Verification** | Remote Photoplethysmography (BVP) from facial skin ROIs | 45–150 BPM biological pulse peak |
| **Cross-Modal AV-Sync** | Acoustic speech energy vs. Mouth Aperture Ratio (MAR) | Temporal lip-phoneme lag detection |
| **2D-FFT & ELA Fingerprinting** | Periodic GAN/diffusion upsampling & compression seams | Fourier power spectrum spikes |
| **Gemma 3 Vision Review** | Grounded visual reasoning over forensic artifacts | Explainable human-readable verdict |
| **Chain-of-Custody Report** | SHA-256 & MD5 hashing of submitted evidence | Tamper-evident Forensic Incident PDF |

---

## 📊 Verified Detection Separation

| Modality | Real Baseline | Fake Signal | Clear Margin |
|---|---:|---:|---:|
| **Image Forensics** | `15.7%` | `67.3%` | **4.3×** |
| **Audio Spectral** | `5.0%` | `79.3%` | **15.8×** |
| **Video Frame + AV-Sync** | `27.0%` | `71.2%` | **2.6×** |

---

## 🚀 Quick Start

```bash
git clone https://github.com/MDIbrahim08/beetrace-ai.git
cd beetrace-ai
pip install -r requirements.txt
streamlit run src/app/app.py
```

### Run Web Server / Forensic Suite

```bash
python src/web/server.py
```

### Run Evaluation & Robustness Stress Tests

```bash
python -m src.evaluation.benchmark_runner
python -m src.evaluation.robustness_stress_test
```

---

## 🗂️ Project Structure

```text
beetrace-ai/
├── docs/assets/                # Animated README GIFs & Nano Banana hero render
├── cinetic-launch-video/       # HyperFrames 60s launch video composition
├── src/
│   ├── vision/                 # Face ROI, EfficientNetV2+ViT, rPPG, 2D-FFT
│   ├── audio/                  # Audio extraction, Spectral detector, AV-Sync
│   ├── explainability/         # Grad-CAM++, Forensic Radar, PDF Report
│   ├── evaluation/             # Benchmark metrics & Robustness stress-testing
│   ├── utils/                  # Demo media generator & helpers
│   ├── web/                    # Interactive web UI, gestures & forensic chatbot
│   └── app/                    # Streamlit Forensic Dashboard
├── frontend/                   # Frontend UI assets
├── tests/                      # Automated tests
├── requirements.txt
└── README.md
```

---

<div align="center">
  <b>BeeTrace AI</b> — <i>Trust What You Verify.</i>
</div>
