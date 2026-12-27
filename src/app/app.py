"""Deepfake Detector Pro — Interactive Forensic Cybersecurity Dashboard."""

import os
import sys
import tempfile

# Ensure project root is on sys.path when launched via `streamlit run src/app/app.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
from src.explainability.forensic_report import (
    build_forensic_verdict,
    export_forensic_pdf,
)
from src.explainability.gradcam import ForensicGradCAM
from src.utils.sample_generator import ensure_demo_samples
from src.vision.face_extractor import FaceExtractor
from src.vision.frequency_analyzer import FrequencyAnalyzer
from src.vision.rppg_estimator import RPPGEstimator
from src.vision.visual_detector import VisualDeepfakeDetector

st.set_page_config(
    page_title="Deepfake Detector Pro | Multimodal Forensics",
    page_icon="🛡️",
    layout="wide",
)

SAMPLES_DIR = os.path.join(PROJECT_ROOT, "data", "samples")


@st.cache_resource
def load_engines():
    face_ext = FaceExtractor()
    vis_det = VisualDeepfakeDetector(use_pretrained=False)
    rppg = RPPGEstimator()
    freq = FrequencyAnalyzer()
    aud_ext = AudioExtractor()
    aud_det = SpectralAudioDetector()
    av_sync = AVSyncAnalyzer()
    gradcam = ForensicGradCAM(hybrid_model=vis_det.model, device=vis_det.device)
    return face_ext, vis_det, rppg, freq, aud_ext, aud_det, av_sync, gradcam


def apply_live_perturbation(rgb: np.ndarray, jpeg_q: int, blur_k: int, noise_sigma: float) -> np.ndarray:
    out = rgb.copy()
    if jpeg_q < 100:
        out = apply_jpeg_compression(out, jpeg_q)
    if blur_k > 1:
        out = apply_gaussian_blur(out, blur_k)
    if noise_sigma > 0:
        out = apply_gaussian_noise(out, noise_sigma)
    return out


def plot_radar(radar_scores: dict) -> go.Figure:
    categories = list(radar_scores.keys())
    values = list(radar_scores.values())
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values_closed,
                theta=categories_closed,
                fill="toself",
                line=dict(color="#ef4444", width=2.5),
                fillcolor="rgba(239, 68, 68, 0.25)",
                name="Manipulation Risk (%)",
            )
        ]
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=340,
        margin=dict(l=45, r=45, t=30, b=30),
    )
    return fig


def main():
    st.title("🛡️ Deepfake Detector Pro — Multimodal Forensic Suite")
    st.caption(
        "Hybrid EfficientNetV2 + Vision Transformer | Biological rPPG Pulse | "
        "2D-FFT GAN Fingerprinting | Cross-Modal AV-Sync | Cryptographic PDF Audit"
    )

    face_ext, vis_det, rppg_est, freq_an, aud_ext, aud_det, av_sync, gradcam = load_engines()
    sample_paths = ensure_demo_samples(SAMPLES_DIR)

    # Sidebar Controls: Live Evasion / Perturbation Simulator
    with st.sidebar:
        st.header("⚙️ Forensic & Evasion Controls")
        use_resilience = st.toggle(
            "Adaptive Quality Resilience Engine",
            value=True,
            help="Automatically detects JPEG/H.264 compression & applies edge-preserving restoration.",
        )
        st.subheader("🧪 Live Perturbation Simulator")
        jpeg_q = st.slider("JPEG Compression Quality (Q)", 20, 100, 100, step=5)
        blur_k = st.select_slider("Gaussian Blur Kernel", options=[1, 3, 5, 7], value=1)
        noise_sigma = st.slider("Additive Gaussian Noise (σ)", 0.0, 25.0, 0.0, step=2.5)
        st.divider()
        st.info(f"**Active Vision Backend:**\n{vis_det.backend_name}")

    tab_analyze, tab_bench, tab_robust = st.tabs([
        "🔍 Forensic Media Analyzer",
        "📊 Model Benchmark (CNN vs ViT)",
        "🛡️ Robustness Stress-Test",
    ])

    # =========================================================================
    # TAB 1: FORENSIC MEDIA ANALYZER
    # =========================================================================
    with tab_analyze:
        col_src1, col_src2 = st.columns([2, 1])
        with col_src1:
            uploaded = st.file_uploader(
                "Upload Image, Video, or Audio for Forensic Inspection",
                type=["png", "jpg", "jpeg", "webp", "mp4", "avi", "mov", "wav", "mp3"],
            )
        with col_src2:
            demo_choice = st.selectbox(
                "Or Load Built-in Demo Sample",
                [
                    "None (Use Uploaded File)",
                    "Authentic Video (72 BPM rPPG + Synced)",
                    "Deepfake Video (No Pulse + Lip Lag + GAN Grid)",
                    "Authentic Image",
                    "Deepfake Image (GAN Artifacts)",
                    "Authentic Voice (WAV)",
                    "Cloned Voice (TTS Vocoder WAV)",
                ],
            )

        target_path = None
        cleanup_temp = False

        if demo_choice != "None (Use Uploaded File)":
            mapping = {
                "Authentic Video (72 BPM rPPG + Synced)": sample_paths["real_video"],
                "Deepfake Video (No Pulse + Lip Lag + GAN Grid)": sample_paths["fake_video"],
                "Authentic Image": sample_paths["real_image"],
                "Deepfake Image (GAN Artifacts)": sample_paths["fake_image"],
                "Authentic Voice (WAV)": sample_paths["real_audio"],
                "Cloned Voice (TTS Vocoder WAV)": sample_paths["fake_audio"],
            }
            target_path = mapping[demo_choice]
        elif uploaded is not None:
            suffix = os.path.splitext(uploaded.name)[1]
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            tmp.write(uploaded.read())
            tmp.close()
            target_path = tmp.name
            cleanup_temp = True

        if target_path is None:
            st.info("Upload a media file above or select a built-in demo sample to run the multimodal forensic pipeline.")
        else:
            ext = os.path.splitext(target_path)[1].lower()
            if ext in {".png", ".jpg", ".jpeg", ".webp"}:
                media_type = "image"
            elif ext in {".wav", ".mp3", ".flac", ".ogg"}:
                media_type = "audio"
            else:
                media_type = "video"

            with st.spinner("Running Multimodal Forensic Pipeline (CNN + ViT + rPPG + 2D-FFT + Spectral)..."):
                evidence_notes = []
                gradcam_overlay = None
                vis_pred = None
                freq_res = None
                rppg_res = None
                aud_res = None
                sync_res = None
                face_preview = None

                if media_type == "image":
                    bgr = cv2.imread(target_path)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb = apply_live_perturbation(rgb, jpeg_q, blur_k, noise_sigma)
                    face_data = face_ext.extract_from_image(rgb)
                    face_preview = face_data.face_crop
                    vis_pred = vis_det.predict_frames([face_data.face_crop], apply_resilience=use_resilience)
                    freq_res = freq_an.analyze_face(face_data.face_crop)
                    gradcam_overlay = gradcam.generate_heatmap(face_data.face_crop)

                    evidence_notes.append(
                        f"CNN (EfficientNetV2): {vis_pred.cnn_fake_prob*100:.1f}% | "
                        f"Transformer (ViT): {vis_pred.vit_fake_prob*100:.1f}%"
                    )
                    evidence_notes.append(
                        f"Estimated Input Quality Q={vis_pred.quality_metrics.estimated_quality_factor} "
                        f"(Adaptive Resilience: {'ACTIVE' if vis_pred.quality_metrics.resilience_applied else 'STANDBY'})"
                    )
                    evidence_notes.append(freq_res.explanation)

                elif media_type == "audio":
                    wave, sr = aud_ext.load_audio(target_path)
                    aud_res = aud_det.analyze(wave, sr)
                    evidence_notes.append(aud_res.explanation)

                else:  # video
                    v_analysis = face_ext.extract_from_video(target_path, max_frames=75)
                    perturbed_crops = [
                        apply_live_perturbation(f.face_crop, jpeg_q, blur_k, noise_sigma)
                        for f in v_analysis.frames
                    ]
                    face_preview = perturbed_crops[0] if perturbed_crops else None
                    vis_pred = vis_det.predict_frames(perturbed_crops, apply_resilience=use_resilience)
                    freq_res = freq_an.analyze_face(perturbed_crops[len(perturbed_crops) // 2])
                    gradcam_overlay = gradcam.generate_heatmap(perturbed_crops[len(perturbed_crops) // 2])

                    rppg_res = rppg_est.analyze_sequence(
                        [f.forehead_roi for f in v_analysis.frames],
                        [f.cheek_roi for f in v_analysis.frames],
                        fps=v_analysis.fps,
                    )

                    # Load paired audio (or matching demo wav if AVI has no muxed audio track)
                    wave, sr = aud_ext.load_audio(target_path)
                    if wave is None and target_path == sample_paths["real_video"]:
                        wave, sr = aud_ext.load_audio(sample_paths["real_audio"])
                    elif wave is None and target_path == sample_paths["fake_video"]:
                        wave, sr = aud_ext.load_audio(sample_paths["fake_audio"])

                    if wave is not None:
                        aud_res = aud_det.analyze(wave, sr)
                        sync_res = av_sync.analyze(
                            v_analysis.mouth_open_series, v_analysis.timestamps, wave, sr
                        )
                        evidence_notes.append(aud_res.explanation)
                        evidence_notes.append(sync_res.explanation)

                    evidence_notes.append(
                        f"CNN: {vis_pred.cnn_fake_prob*100:.1f}% | ViT: {vis_pred.vit_fake_prob*100:.1f}% | "
                        f"Blinks: {v_analysis.blink_count} ({v_analysis.blink_rate_per_min:.1f}/min)"
                    )
                    evidence_notes.append(rppg_res.explanation)
                    evidence_notes.append(freq_res.explanation)

                verdict = build_forensic_verdict(
                    file_path=target_path,
                    media_type=media_type,
                    visual_fake_prob=vis_pred.ensemble_fake_prob if vis_pred else None,
                    rppg_fake_prob=rppg_res.fake_probability if rppg_res else None,
                    audio_fake_prob=aud_res.fake_probability if aud_res else None,
                    av_sync_fake_prob=sync_res.fake_probability if sync_res else None,
                    freq_fake_prob=freq_res.fake_probability if freq_res else None,
                    evidence_notes=evidence_notes,
                    model_backend=vis_det.backend_name,
                )

            # Display the model output as a screening estimate, not a factual verdict.
            if verdict.overall_fake_prob >= 0.50:
                st.error(
                    f"⚠️ **AUTOMATED SCREENING: {verdict.verdict_label}** — Estimated manipulation risk: "
                    f"**{verdict.overall_fake_prob*100:.1f}%**"
                )
            else:
                st.info(
                    f"ℹ️ **AUTOMATED SCREENING: {verdict.verdict_label}** — Estimated manipulation risk: "
                    f"**{verdict.overall_fake_prob*100:.1f}%**"
                )
            st.caption(
                "This score is an automated estimate, not proof of manipulation or authenticity. "
                "Original recordings can receive false positives; compare the source file and review the measured evidence."
            )

            # Chain-of-custody & PDF Export row
            c_hash, c_pdf = st.columns([3, 1])
            with c_hash:
                st.code(
                    f"SHA-256: {verdict.sha256}\nMD5    : {verdict.md5}  |  Timestamp: {verdict.analyzed_at_utc}",
                    language="text",
                )
            with c_pdf:
                pdf_bytes = export_forensic_pdf(verdict, gradcam_rgb=gradcam_overlay)
                st.download_button(
                    label="📄 Download Forensic PDF Report",
                    data=pdf_bytes,
                    file_name=f"forensic_report_{verdict.filename}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

            # Main Visuals: Radar + Evidence Notes + Grad-CAM / FFT
            c1, c2 = st.columns([1, 1])
            with c1:
                st.subheader("🕸️ 5-Axis Forensic Radar")
                st.plotly_chart(plot_radar(verdict.radar_scores), use_container_width=True)
            with c2:
                st.subheader("🔎 Explainability Findings")
                for note in verdict.evidence_summary:
                    st.markdown(f"- {note}")

            if face_preview is not None and gradcam_overlay is not None and freq_res is not None:
                st.subheader("🧠 Spatial Grad-CAM++ & 2D-FFT Frequency Fingerprinting")
                ic1, ic2, ic3, ic4 = st.columns(4)
                ic1.image(face_preview, caption="Analyzed Face ROI", use_container_width=True)
                ic2.image(gradcam_overlay, caption="Grad-CAM++ Attribution", use_container_width=True)
                ic3.image(freq_res.spectrum_image, caption="2D-FFT Log Magnitude", use_container_width=True)
                with ic4:
                    fig_rad = go.Figure()
                    fig_rad.add_trace(go.Scatter(y=freq_res.radial_profile, mode="lines", name="Azimuthal Power"))
                    fig_rad.update_layout(
                        title="1D Azimuthal Decay", height=220,
                        margin=dict(l=20, r=10, t=35, b=20),
                        xaxis_title="Spatial Freq", yaxis_title="Log Mag"
                    )
                    st.plotly_chart(fig_rad, use_container_width=True)

            if rppg_res is not None:
                st.subheader("💓 Biological 'Pulse of Life' (rPPG Cardiac Waveform)")
                rc1, rc2 = st.columns(2)
                with rc1:
                    fig_bvp = go.Figure()
                    fig_bvp.add_trace(go.Scatter(y=rppg_res.bvp_waveform, mode="lines", line=dict(color="#10b981")))
                    fig_bvp.update_layout(
                        title=f"Extracted BVP Signal (Est. {rppg_res.estimated_bpm:.1f} BPM)",
                        height=250, margin=dict(l=30, r=20, t=40, b=25),
                    )
                    st.plotly_chart(fig_bvp, use_container_width=True)
                with rc2:
                    mask = (rppg_res.freqs_hz >= 0.4) & (rppg_res.freqs_hz <= 3.5)
                    fig_psd = go.Figure()
                    fig_psd.add_trace(
                        go.Scatter(
                            x=rppg_res.freqs_hz[mask] * 60.0,
                            y=rppg_res.power_spectrum[mask],
                            mode="lines",
                            fill="tozeroy",
                            line=dict(color="#3b82f6"),
                        )
                    )
                    fig_psd.update_layout(
                        title=f"Cardiac Power Spectrum (SNR: {rppg_res.pulse_snr_db:.2f} dB)",
                        xaxis_title="Heart Rate (BPM)", height=250,
                        margin=dict(l=30, r=20, t=40, b=25),
                    )
                    st.plotly_chart(fig_psd, use_container_width=True)

            if vis_pred is not None and len(vis_pred.frame_scores) > 1:
                st.subheader("⏱️ Temporal Frame-by-Frame Anomaly & AV-Sync Timeline")
                fig_t = go.Figure()
                fig_t.add_trace(
                    go.Scatter(
                        y=[s * 100 for s in vis_pred.frame_scores],
                        mode="lines", name="Frame Manipulation Risk (%)",
                        line=dict(color="#ef4444"),
                    )
                )
                if sync_res is not None:
                    fig_t.add_trace(
                        go.Scatter(
                            y=(sync_res.mouth_envelope * 15 + 50),
                            mode="lines", name="Mouth Aperture (norm)",
                            line=dict(color="#f59e0b", dash="dot"),
                        )
                    )
                    fig_t.add_trace(
                        go.Scatter(
                            y=(sync_res.audio_envelope * 15 + 50),
                            mode="lines", name="Audio Speech Envelope (norm)",
                            line=dict(color="#06b6d4", dash="dash"),
                        )
                    )
                fig_t.update_layout(height=280, xaxis_title="Frame Index", yaxis_title="Score / Amplitude")
                st.plotly_chart(fig_t, use_container_width=True)

            if aud_res is not None:
                st.subheader("🎙️ Audio STFT Spectrogram")
                fig_spec = go.Figure(data=go.Heatmap(z=aud_res.spectrogram_db, colorscale="Magma"))
                fig_spec.update_layout(height=260, xaxis_title="Time Frame", yaxis_title="Frequency Bin")
                st.plotly_chart(fig_spec, use_container_width=True)

            if cleanup_temp and target_path and os.path.exists(target_path):
                try:
                    os.remove(target_path)
                except OSError:
                    pass

    # =========================================================================
    # TAB 2: MODEL ARCHITECTURE BENCHMARK
    # =========================================================================
    with tab_bench:
        st.subheader("Comparative Evaluation: CNN vs. Vision Transformer vs. Ensemble")
        if st.button("▶️ Run Labeled Benchmark Evaluation", type="primary"):
            with st.spinner("Evaluating architectures on labeled test set..."):
                results = evaluate_models(n_per_class=25)
            df = pd.DataFrame([
                {
                    "Architecture": k,
                    "Accuracy": v["accuracy"],
                    "Precision": v["precision"],
                    "Recall": v["recall"],
                    "F1-Score": v["f1"],
                    "ROC-AUC": v["roc_auc"],
                    "EER (Lower=Better)": v["eer"],
                }
                for k, v in results.items()
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)

            fig_roc = go.Figure()
            for name, v in results.items():
                fig_roc.add_trace(go.Scatter(x=v["fpr"], y=v["tpr"], mode="lines", name=f"{name} (AUC={v['roc_auc']:.3f})"))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
            fig_roc.update_layout(
                title="ROC Curves Across Model Architectures",
                xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=400,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

    # =========================================================================
    # TAB 3: ROBUSTNESS STRESS-TEST MATRIX
    # =========================================================================
    with tab_robust:
        st.subheader("Evasion Robustness: Compression, Blur & Noise Stress-Test")
        if st.button("▶️ Run Robustness Stress-Test Matrix", type="primary"):
            with st.spinner("Running perturbations (JPEG Q=80/50/25, Blur, Noise)..."):
                rows = run_robustness_matrix(n_per_class=18)
            df_rob = pd.DataFrame(rows)
            st.dataframe(df_rob, use_container_width=True, hide_index=True)

            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(x=df_rob["Perturbation"], y=df_rob["AUC (Baseline)"], name="Baseline (Resilience OFF)"))
            fig_bar.add_trace(go.Bar(x=df_rob["Perturbation"], y=df_rob["AUC (With Resilience)"], name="With Adaptive Resilience ON"))
            fig_bar.update_layout(
                barmode="group",
                title="ROC-AUC Under Evasion Perturbations",
                yaxis_title="ROC-AUC",
                yaxis=dict(range=[0, 1.05]),
                height=400,
            )
            st.plotly_chart(fig_bar, use_container_width=True)


if __name__ == "__main__":
    main()

