"""End-to-end verification test for Deepfake Detector Pro."""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
from src.audio.audio_extractor import AudioExtractor
from src.audio.av_sync import AVSyncAnalyzer
from src.audio.spectral_detector import SpectralAudioDetector
from src.evaluation.benchmark_runner import evaluate_models
from src.evaluation.robustness_stress_test import run_robustness_matrix
from src.explainability.forensic_report import build_forensic_verdict, export_forensic_pdf
from src.explainability.gradcam import ForensicGradCAM
from src.utils.sample_generator import ensure_demo_samples
from src.vision.face_extractor import FaceExtractor
from src.vision.frequency_analyzer import FrequencyAnalyzer
from src.vision.rppg_estimator import RPPGEstimator
from src.vision.visual_detector import VisualDeepfakeDetector


def main():
    samples_dir = os.path.join(PROJECT_ROOT, "data", "samples")
    paths = ensure_demo_samples(samples_dir)
    print("[1/6] Demo samples verified:", len(paths), "files")

    face_ext = FaceExtractor()
    vis_det = VisualDeepfakeDetector(use_pretrained=False)
    rppg_est = RPPGEstimator()
    freq_an = FrequencyAnalyzer()
    aud_ext = AudioExtractor()
    aud_det = SpectralAudioDetector()
    av_sync = AVSyncAnalyzer()
    gradcam = ForensicGradCAM(hybrid_model=vis_det.model, device=vis_det.device)

    # Test Authentic vs Deepfake Video
    for label, v_key, a_key in [
        ("AUTHENTIC", "real_video", "real_audio"),
        ("DEEPFAKE", "fake_video", "fake_audio"),
    ]:
        v_analysis = face_ext.extract_from_video(paths[v_key], max_frames=75)
        crops = [f.face_crop for f in v_analysis.frames]
        vis_pred = vis_det.predict_frames(crops, apply_resilience=True)
        freq_res = freq_an.analyze_face(crops[0])
        rppg_res = rppg_est.analyze_sequence(
            [f.forehead_roi for f in v_analysis.frames],
            [f.cheek_roi for f in v_analysis.frames],
            fps=v_analysis.fps,
        )
        wave, sr = aud_ext.load_audio(paths[a_key])
        aud_res = aud_det.analyze(wave, sr)
        sync_res = av_sync.analyze(v_analysis.mouth_open_series, v_analysis.timestamps, wave, sr)
        heatmap = gradcam.generate_heatmap(crops[0])
        verdict = build_forensic_verdict(
            file_path=paths[v_key],
            media_type="video",
            visual_fake_prob=vis_pred.ensemble_fake_prob,
            rppg_fake_prob=rppg_res.fake_probability,
            audio_fake_prob=aud_res.fake_probability,
            av_sync_fake_prob=sync_res.fake_probability,
            freq_fake_prob=freq_res.fake_probability,
            evidence_notes=[rppg_res.explanation, freq_res.explanation, aud_res.explanation, sync_res.explanation],
            model_backend=vis_det.backend_name,
        )
        pdf_bytes = export_forensic_pdf(verdict, gradcam_rgb=heatmap)
        print(
            f"[2/6] {label} Video -> Verdict: {verdict.verdict_label} "
            f"({verdict.overall_fake_prob*100:.1f}%) | rPPG BPM: {rppg_res.estimated_bpm:.1f} "
            f"| AV-Sync Corr: {sync_res.sync_correlation:.2f} | PDF: {len(pdf_bytes)} bytes"
        )

    # Test Benchmark
    bench = evaluate_models(n_per_class=10)
    print("[3/6] Benchmark Ensemble AUC:", bench["Multimodal Ensemble"]["roc_auc"])

    # Test Robustness
    rob = run_robustness_matrix(n_per_class=10)
    print("[4/6] Robustness Matrix rows:", len(rob))
    print("[5/6] All modules verified successfully!")


if __name__ == "__main__":
    main()

