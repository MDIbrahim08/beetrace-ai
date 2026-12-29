"""HTTP Server for Deepfake Detector Pro — Scrollable Forensic Web Platform."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import sys
import tempfile

from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

from src.audio.audio_extractor import AudioExtractor
from src.audio.av_sync import AVSyncAnalyzer
from src.audio.spectral_detector import SpectralAudioDetector
from src.evaluation.benchmark_runner import evaluate_models
from src.evaluation.robustness_stress_test import (
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    run_robustness_matrix,
)
from src.explainability.forensic_report import build_forensic_verdict, export_forensic_pdf
from src.explainability.llm_analyst import chat_with_forensic_context, inspect_image_with_gemma
from src.utils.sample_generator import ensure_demo_samples
from src.vision.face_extractor import FaceExtractor
from src.vision.frequency_analyzer import FrequencyAnalyzer
from src.vision.metadata_ela import analyze_metadata_and_ela
from src.vision.rppg_estimator import RPPGEstimator

LIGHTWEIGHT_MODE = os.environ.get("LIGHTWEIGHT_MODE", "0").strip().lower() in {"1", "true", "yes"}

import gc

SAMPLES_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
SAMPLE_PATHS: dict = {}

# Lazy-loaded forensic detectors (keeps boot RAM ~35 MB so Render starts cleanly on 512 MB)
FACE_EXT = None
VIS_DET = None
RPPG_EST = None
FREQ_AN = None
AUD_EXT = None
AUD_DET = None
AV_SYNC = None
GRADCAM = None


def _ensure_detectors(media_type: str = "image"):
    global SAMPLE_PATHS, FACE_EXT, VIS_DET, RPPG_EST, FREQ_AN, AUD_EXT, AUD_DET, AV_SYNC, GRADCAM
    if not SAMPLE_PATHS:
        SAMPLE_PATHS = ensure_demo_samples(SAMPLES_DIR)
    if media_type in ("image", "video"):
        if FACE_EXT is None:
            FACE_EXT = FaceExtractor()
        if FREQ_AN is None:
            FREQ_AN = FrequencyAnalyzer()
        if not LIGHTWEIGHT_MODE:
            if VIS_DET is None:
                from src.vision.visual_detector import VisualDeepfakeDetector
                VIS_DET = VisualDeepfakeDetector(use_pretrained=False)
            if GRADCAM is None:
                from src.explainability.gradcam import ForensicGradCAM
                GRADCAM = ForensicGradCAM(hybrid_model=VIS_DET.model, device=VIS_DET.device)
    if media_type == "video" and RPPG_EST is None:
        RPPG_EST = RPPGEstimator()
    if media_type in ("audio", "video"):
        if AUD_EXT is None:
            AUD_EXT = AudioExtractor()
        if AUD_DET is None:
            AUD_DET = SpectralAudioDetector()
        if media_type == "video" and AV_SYNC is None:
            AV_SYNC = AVSyncAnalyzer()


def _img_to_b64(rgb_or_gray: np.ndarray) -> str:
    if rgb_or_gray.ndim == 2:
        bgr = cv2.cvtColor(rgb_or_gray, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _frames_to_gif_b64(frames: list) -> str:
    if not frames:
        return ""
    step = max(1, len(frames) // 16)
    pil_frames = []
    for f in frames[::step][:16]:
        arr = getattr(f, "face_crop", None)
        if arr is not None:
            pil_frames.append(Image.fromarray(arr).resize((192, 192)))
    if not pil_frames:
        return ""
    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=110,
        loop=0,
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _perturb(rgb: np.ndarray, jpeg_q: int, blur_k: int, noise_sigma: float) -> np.ndarray:
    out = rgb.copy()
    if jpeg_q < 100:
        out = apply_jpeg_compression(out, jpeg_q)
    if blur_k > 1:
        out = apply_gaussian_blur(out, blur_k)
    if noise_sigma > 0:
        out = apply_gaussian_noise(out, noise_sigma)
    return out


MAX_UPLOAD_BYTES = 50 * 1024 * 1024


ALLOWED_ORIGIN = "https://beetrace-ai.netlify.app"


class ForensicHandler(BaseHTTPRequestHandler):
    def _add_cors_headers(self):
        origin = self.headers.get("Origin", "")
        if origin == ALLOWED_ORIGIN or origin.startswith("http://localhost:") or origin.startswith("http://127.0.0.1:"):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self):
        self.send_response(204)
        self._add_cors_headers()
        self.end_headers()

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self._add_cors_headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise ValueError("Invalid Content-Length header")
        if length <= 0:
            return {}
        if length > MAX_UPLOAD_BYTES:
            raise OverflowError("Payload exceeds 50 MB limit")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"ok": True, "service": "beetrace-ai-backend"})
            return
        if self.path == "/" or self.path == "/index.html" or self.path == "/chatbot":
            dist_index = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist", "index.html"))
            local_index = os.path.join(os.path.dirname(__file__), "index.html")
            html_path = dist_index if os.path.isfile(dist_index) else local_index
            if not os.path.isfile(html_path):
                self._send_json({"ok": True, "service": "beetrace-ai-backend"})
                return
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/chatbot":
            html_path = os.path.join(os.path.dirname(__file__), "chatbot.html")
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/assets/"):
            rel = os.path.basename(self.path.split("?")[0])
            dist_asset = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist", "assets", rel))
            asset_path = dist_asset if os.path.isfile(dist_asset) else os.path.join(os.path.dirname(__file__), "assets", rel)
            if not os.path.isfile(asset_path):
                self.send_error(404)
                return
            ext = os.path.splitext(rel)[1].lower()
            ctype = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
                ".mp4": "video/mp4",
                ".js": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
            }.get(ext, "application/octet-stream")
            with open(asset_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/samples/"):
            rel = os.path.basename(self.path.split("?")[0])
            sample_path = os.path.realpath(os.path.join(SAMPLES_DIR, rel))
            if not sample_path.startswith(os.path.realpath(SAMPLES_DIR)) or not os.path.isfile(sample_path):
                self.send_error(404)
                return
            ext = os.path.splitext(rel)[1].lower()
            ctype = {
                ".png": "image/png",
                ".wav": "audio/wav",
                ".avi": "video/x-msvideo",
                ".mp4": "video/mp4",
            }.get(ext, "application/octet-stream")
            with open(sample_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/benchmark":
            res = evaluate_models(n_per_class=20)
            clean = {
                k: {
                    "accuracy": v["accuracy"],
                    "precision": v["precision"],
                    "recall": v["recall"],
                    "f1": v["f1"],
                    "roc_auc": v["roc_auc"],
                    "eer": v["eer"],
                }
                for k, v in res.items()
            }
            self._send_json({"benchmark": clean})
        elif self.path == "/api/robustness":
            rows = run_robustness_matrix(n_per_class=15)
            self._send_json({"robustness": rows})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/chat":
            try:
                payload = self._read_json_body()
                reply, provider = chat_with_forensic_context(
                    user_message=payload.get("message", ""),
                    history=payload.get("history", []),
                    active_scan=payload.get("active_scan") or {},
                )
                self._send_json({"reply": reply, "llm_provider": provider})
            except OverflowError as exc:
                self._send_json({"error": str(exc)}, status=413)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": f"Invalid request: {exc}"}, status=400)
            except Exception as exc:
                self._send_json({"error": f"Chat failed: {exc}"}, status=500)
            return

        if self.path != "/api/analyze":
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            payload = self._read_json_body()
        except OverflowError as exc:
            self._send_json({"error": str(exc)}, status=413)
            return
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid request: {exc}"}, status=400)
            return

        demo_key = payload.get("demo_key")
        jpeg_q = int(payload.get("jpeg_q", 100))
        blur_k = int(payload.get("blur_k", 1))
        noise_sigma = float(payload.get("noise_sigma", 0.0))
        use_resilience = bool(payload.get("resilience", True))

        cleanup = False
        if demo_key:
            global SAMPLE_PATHS
            if not SAMPLE_PATHS:
                SAMPLE_PATHS = ensure_demo_samples(SAMPLES_DIR)
        if demo_key and demo_key in SAMPLE_PATHS:
            target_path = SAMPLE_PATHS[demo_key]
        else:
            b64_data = payload.get("file_b64", "")
            if not b64_data:
                self._send_json({"error": "No media file or demo_key provided."}, status=400)
                return
            if "," in b64_data and b64_data.startswith("data:"):
                b64_data = b64_data.split(",", 1)[1]
            filename = os.path.basename(payload.get("filename", "upload.png")) or "upload.png"
            ext = os.path.splitext(filename)[1] or ".png"
            try:
                raw_bytes = base64.b64decode(b64_data)
            except Exception:
                self._send_json({"error": "Invalid base64 media payload."}, status=400)
                return
            tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
            tmp.write(raw_bytes)
            tmp.close()
            target_path = tmp.name
            cleanup = True

        try:
            ext = os.path.splitext(target_path)[1].lower()
            if ext in {".png", ".jpg", ".jpeg", ".webp"}:
                media_type = "image"
            elif ext in {".wav", ".mp3", ".flac", ".ogg"}:
                media_type = "audio"
            else:
                media_type = "video"

            _ensure_detectors(media_type)

            evidence = []
            gradcam_img = None
            face_img = None
            fft_img = None
            ela_img = None
            timeline = []
            peak_window = None
            rppg_wave = []
            rppg_bpm = None
            vis_pred = freq_res = rppg_res = aud_res = sync_res = None

            if media_type == "image":
                bgr = cv2.imread(target_path)
                if bgr is None or bgr.size == 0:
                    self._send_json({"error": "Unreadable or corrupted image file."}, status=400)
                    return
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = _perturb(rgb, jpeg_q, blur_k, noise_sigma)
                fd = FACE_EXT.extract_from_image(rgb)
                face_img = fd.face_crop
                freq_res = FREQ_AN.analyze_face(fd.face_crop)
                ela_res = analyze_metadata_and_ela(target_path, rgb)
                ela_img = ela_res.ela_heatmap_rgb
                fft_img = freq_res.spectrum_image
                if not fd.face_detected:
                    evidence.append("Warning: No clear human face detected — analyzed center region (reduced biometric confidence).")
                if VIS_DET is not None and GRADCAM is not None:
                    vis_pred = VIS_DET.predict_frames([fd.face_crop], apply_resilience=use_resilience)
                    gradcam_img = GRADCAM.generate_heatmap(fd.face_crop)
                    evidence.append(f"CNN: {vis_pred.cnn_fake_prob*100:.1f}% | ViT: {vis_pred.vit_fake_prob*100:.1f}%")
                else:
                    evidence.append("Lightweight spectral + ELA forensic mode active (2D-FFT, ELA splicing, metadata).")
                evidence.append(freq_res.explanation)
                evidence.append(ela_res.explanation)
            elif media_type == "audio":
                wave, sr = AUD_EXT.load_audio(target_path)
                if wave is None or len(wave) == 0:
                    self._send_json({"error": "Unreadable or empty audio file."}, status=400)
                    return
                aud_res = AUD_DET.analyze(wave, sr)
                evidence.append(aud_res.explanation)
            else:
                va = FACE_EXT.extract_from_video(target_path, max_frames=30 if LIGHTWEIGHT_MODE else 75)
                if not va.frames:
                    self._send_json({"error": "Video contains 0 readable frames."}, status=400)
                    return
                crops = [_perturb(f.face_crop, jpeg_q, blur_k, noise_sigma) for f in va.frames]
                face_img = crops[0]
                mid = crops[len(crops) // 2]
                freq_res = FREQ_AN.analyze_face(mid)
                ela_res = analyze_metadata_and_ela(target_path, mid)
                ela_img = ela_res.ela_heatmap_rgb
                fft_img = freq_res.spectrum_image

                if VIS_DET is not None and GRADCAM is not None:
                    vis_pred = VIS_DET.predict_frames(crops, apply_resilience=use_resilience)
                    gradcam_img = GRADCAM.generate_heatmap(mid)
                    if vis_pred.frame_scores and va.timestamps:
                        idxs = np.linspace(0, len(va.timestamps) - 1, len(vis_pred.frame_scores), dtype=int)
                        timeline = [
                            {"t": round(float(va.timestamps[i]), 2), "risk": round(float(s) * 100.0, 1)}
                            for i, s in zip(idxs, vis_pred.frame_scores)
                        ]
                        peak_pt = max(timeline, key=lambda pt: pt["risk"])
                        peak_window = f"{peak_pt['t']:.2f}s ({peak_pt['risk']:.1f}% risk)"

                rppg_res = RPPG_EST.analyze_sequence(
                    [f.forehead_roi for f in va.frames],
                    [f.cheek_roi for f in va.frames],
                    fps=va.fps,
                )
                rppg_wave = rppg_res.bvp_waveform.tolist()
                rppg_bpm = round(rppg_res.estimated_bpm, 1)

                wave, sr = AUD_EXT.load_audio(target_path)
                if wave is None and target_path == SAMPLE_PATHS["real_video"]:
                    wave, sr = AUD_EXT.load_audio(SAMPLE_PATHS["real_audio"])
                elif wave is None and target_path == SAMPLE_PATHS["fake_video"]:
                    wave, sr = AUD_EXT.load_audio(SAMPLE_PATHS["fake_audio"])

                if wave is not None:
                    aud_res = AUD_DET.analyze(wave, sr)
                    sync_res = AV_SYNC.analyze(va.mouth_open_series, va.timestamps, wave, sr)
                    evidence.append(aud_res.explanation)
                    evidence.append(sync_res.explanation)
                else:
                    evidence.append("No audio track present — Audio Synthesis & AV Lip-Sync not measured.")

                if va.face_detected_ratio < 0.3:
                    evidence.append(f"Warning: Face detected in only {va.face_detected_ratio*100:.0f}% of frames.")
                if VIS_DET is not None:
                    evidence.append(f"CNN: {vis_pred.cnn_fake_prob*100:.1f}% | ViT: {vis_pred.vit_fake_prob*100:.1f}% | Blinks: {va.blink_count}")
                else:
                    evidence.append(f"Lightweight forensic mode active | Blinks: {va.blink_count} (rPPG, 2D-FFT, ELA, audio)")
                if peak_window:
                    evidence.append(f"Peak Temporal Anomaly Window: {peak_window}")
                evidence.append(rppg_res.explanation)
                evidence.append(freq_res.explanation)
                evidence.append(ela_res.explanation)

            verdict = build_forensic_verdict(
                file_path=target_path,
                media_type=media_type,
                visual_fake_prob=vis_pred.ensemble_fake_prob if vis_pred else None,
                rppg_fake_prob=rppg_res.fake_probability if rppg_res else None,
                audio_fake_prob=aud_res.fake_probability if aud_res else None,
                av_sync_fake_prob=sync_res.fake_probability if sync_res else None,
                freq_fake_prob=freq_res.fake_probability if freq_res else None,
                evidence_notes=evidence,
            )

            risk_pct = round(verdict.overall_fake_prob * 100.0, 1)
            ai_summary = (
                f"{verdict.verdict_label} (Risk {risk_pct:.1f}% | Severity: {verdict.threat_severity}). "
                f"{verdict.recommended_action}"
            )

            media_url = None
            audio_url = None
            if demo_key and demo_key in SAMPLE_PATHS:
                media_url = f"/api/sample/{demo_key}"
                if demo_key == "real_video":
                    audio_url = "/api/sample/real_audio"
                elif demo_key == "fake_video":
                    audio_url = "/api/sample/fake_audio"

            preview_gif_b64 = None
            if media_type == "video" and crops:
                preview_gif_b64 = _frames_to_gif_b64(crops[:12])

            resp = {
                "filename": os.path.basename(target_path),
                "media_type": media_type,
                "media_url": media_url,
                "audio_url": audio_url,
                "preview_gif_b64": preview_gif_b64,
                "verdict": verdict.verdict_label,
                "risk_pct": risk_pct,
                "severity": verdict.threat_severity,
                "recommended_action": verdict.recommended_action,
                "radar": verdict.radar_scores,
                "sha256": verdict.sha256,
                "md5": verdict.md5,
                "ai_summary": ai_summary,
                "evidence": evidence,
                "timeline": timeline,
                "peak_window": peak_window,
                "rppg_wave": rppg_wave,
                "rppg_bpm": rppg_bpm,
                "face_b64": _img_to_b64(face_img) if face_img is not None else None,
                "gradcam_b64": _img_to_b64(gradcam_img) if gradcam_img is not None else None,
                "fft_b64": _img_to_b64(fft_img) if fft_img is not None else None,
                "ela_b64": _img_to_b64(ela_img) if ela_img is not None else None,
            }
            self._send_json(resp)
        except Exception as exc:
            self._send_json({"error": f"Analysis failed: {exc}"}, status=500)
        finally:
            if cleanup and os.path.exists(target_path):
                try:
                    os.remove(target_path)
                except OSError:
                    pass


def main():
    port = int(os.environ.get("PORT", "8502"))
    host = os.environ.get("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), ForensicHandler)
    print(f"BeeTrace Forensic HTTP Server listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
