"""5-Axis Forensic Radar & Cryptographic Chain-of-Custody PDF Report Generator."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
import tempfile
from typing import Dict, List, Optional
import cv2
import numpy as np

try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False


@dataclass
class ForensicVerdict:
    """Unified multimodal forensic assessment with chain-of-custody metadata."""
    filename: str
    media_type: str                   # "image", "video", or "audio"
    sha256: str
    md5: str
    analyzed_at_utc: str
    verdict_label: str                # A screening band; never a proof of authenticity or manipulation
    overall_fake_prob: float          # [0.0, 1.0]
    radar_scores: Dict[str, float]    # 5 forensic dimensions [0, 100]
    evidence_summary: List[str]
    model_backend: str
    threat_severity: str = "LOW"      # "LOW", "ELEVATED", or "CRITICAL"
    recommended_action: str = ""      # SOC / Newsroom incident playbook action


def compute_file_hashes(file_path: str) -> Dict[str, str]:
    """Compute SHA-256 and MD5 cryptographic hashes for chain-of-custody."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
            md5.update(chunk)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def build_forensic_verdict(
    file_path: str,
    media_type: str,
    visual_fake_prob: Optional[float] = None,
    rppg_fake_prob: Optional[float] = None,
    audio_fake_prob: Optional[float] = None,
    av_sync_fake_prob: Optional[float] = None,
    freq_fake_prob: Optional[float] = None,
    evidence_notes: Optional[List[str]] = None,
    model_backend: str = "EfficientNetV2-S + ViT-B/16 + Spectral",
) -> ForensicVerdict:
    """Aggregate multimodal signals into a 5-axis Forensic Radar and verdict without fabricating missing modalities."""
    hashes = compute_file_hashes(file_path)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if media_type == "image":
        if visual_fake_prob is not None and freq_fake_prob is not None:
            overall = 0.60 * float(visual_fake_prob) + 0.40 * float(freq_fake_prob)
        elif freq_fake_prob is not None:
            overall = float(freq_fake_prob)
        elif visual_fake_prob is not None:
            overall = float(visual_fake_prob)
        else:
            overall = 0.0
    elif media_type == "audio":
        overall = float(audio_fake_prob) if audio_fake_prob is not None else 0.0
    else:
        # Dynamically normalize weights strictly over measured video modalities
        modal_weights = [
            (visual_fake_prob, 0.30),
            (freq_fake_prob, 0.22),
            (rppg_fake_prob, 0.20),
            (audio_fake_prob, 0.14),
            (av_sync_fake_prob, 0.14),
        ]
        active = [(float(s), w) for s, w in modal_weights if s is not None]
        if active:
            w_sum = sum(w for _, w in active)
            weighted = sum(s * (w / w_sum) for s, w in active)
            peak_anomaly = max(s for s, _ in active)
            overall = max(weighted, 0.72 * peak_anomaly) if peak_anomaly >= 0.70 else weighted
        else:
            overall = 0.0

    overall = float(np.clip(overall, 0.01, 0.99))
    label = "POTENTIAL MANIPULATION SIGNAL - REVIEW REQUIRED" if overall >= 0.50 else "NO STRONG SIGNAL - NOT PROOF OF AUTHENTICITY"

    if overall >= 0.70:
        severity = "CRITICAL"
    elif overall >= 0.50:
        severity = "ELEVATED"
    else:
        severity = "LOW"

    if severity == "LOW":
        action = (
            "No strong indicators crossed the configured thresholds. This automated result cannot confirm authenticity; "
            "compare with the original source and review the available evidence."
        )
    elif media_type == "audio":
        action = (
            "HOLD financial/identity requests immediately. Escalate to SOC vishing team and "
            "verify speaker identity via an independent out-of-band callback."
        )
    elif media_type == "video":
        action = (
            "HOLD video for secondary review before publication or KYC approval. Inspect flagged temporal window "
            "and compare with source media, cryptographic provenance (C2PA), or a live liveness re-check."
        )
    else:
        action = (
            "FLAG image for manual forensic review. Cross-check ELA splicing regions, EXIF/C2PA "
            "provenance, and reverse-image source before trusting."
        )

    radar = {
        "Visual Artifacts": round(float(visual_fake_prob) * 100.0, 1) if visual_fake_prob is not None else 0.0,
        "Biometric Liveness (rPPG)": round(float(rppg_fake_prob) * 100.0, 1) if rppg_fake_prob is not None else 0.0,
        "Audio Synthesis": round(float(audio_fake_prob) * 100.0, 1) if audio_fake_prob is not None else 0.0,
        "AV Lip-Sync": round(float(av_sync_fake_prob) * 100.0, 1) if av_sync_fake_prob is not None else 0.0,
        "2D-FFT Frequency": round(float(freq_fake_prob) * 100.0, 1) if freq_fake_prob is not None else 0.0,
    }

    return ForensicVerdict(
        filename=os.path.basename(file_path),
        media_type=media_type,
        sha256=hashes["sha256"],
        md5=hashes["md5"],
        analyzed_at_utc=ts,
        verdict_label=label,
        overall_fake_prob=overall,
        radar_scores=radar,
        evidence_summary=evidence_notes or [],
        model_backend=model_backend,
        threat_severity=severity,
        recommended_action=action,
    )


def export_forensic_pdf(
    verdict: ForensicVerdict,
    gradcam_rgb: Optional[np.ndarray] = None,
) -> bytes:
    """Generate a downloadable Forensic Audit PDF with SHA-256 integrity metadata."""
    if not FPDF_AVAILABLE:
        # Fallback plain-text forensic certificate encoded as minimal PDF bytes
        lines = [
            "DEEPFAKE DETECTOR PRO - SCREENING REPORT",
            f"File: {verdict.filename} ({verdict.media_type})",
            f"Timestamp: {verdict.analyzed_at_utc}",
            f"SHA-256: {verdict.sha256}",
            f"Screening result: {verdict.verdict_label} ({verdict.overall_fake_prob*100:.1f}% estimated risk)",
        ]
        return "\n".join(lines).encode("utf-8")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_fill_color(18, 28, 48)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(10, 8)
    pdf.cell(0, 8, "DEEPFAKE DETECTOR PRO - SCREENING REPORT", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(10)
    pdf.cell(0, 6, f"Generated: {verdict.analyzed_at_utc}  |  Engine: {verdict.model_backend}", ln=True)

    pdf.ln(12)
    pdf.set_text_color(20, 20, 20)

    # Verdict Banner
    is_fake = verdict.overall_fake_prob >= 0.50
    if is_fake:
        pdf.set_fill_color(220, 53, 69)
    else:
        pdf.set_fill_color(25, 135, 84)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(
        0, 11,
        f"  SCREENING RESULT: {verdict.verdict_label}   (Estimated Manipulation Risk: {verdict.overall_fake_prob*100:.1f}%)",
        ln=True, fill=True
    )

    pdf.ln(6)
    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Cryptographic Chain-of-Custody", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, f"Artifact Name : {verdict.filename}", ln=True)
    pdf.cell(0, 5, f"Media Type    : {verdict.media_type.upper()}", ln=True)
    pdf.cell(0, 5, f"Threat Tier   : {verdict.threat_severity}", ln=True)
    pdf.cell(0, 5, f"SHA-256 Hash  : {verdict.sha256}", ln=True)
    pdf.cell(0, 5, f"MD5 Hash      : {verdict.md5}", ln=True)
    if verdict.recommended_action:
        safe_act = verdict.recommended_action.encode("latin-1", "replace").decode("latin-1")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, f"SOC Playbook  : {safe_act}")

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "2. Five-Axis Forensic Radar Breakdown (0-100 Risk)", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for axis, val in verdict.radar_scores.items():
        pdf.cell(0, 5, f"  - {axis:<28}: {val:.1f}%", ln=True)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. Technical Evidence & Explainability Findings", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for note in verdict.evidence_summary:
        # Replace non-latin1 characters safely for FPDF standard fonts
        safe_note = note.encode("latin-1", "replace").decode("latin-1")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, f"* {safe_note}")

    if gradcam_rgb is not None:
        tmp_img = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
        try:
            cv2.imwrite(tmp_img, cv2.cvtColor(gradcam_rgb, cv2.COLOR_RGB2BGR))
            pdf.ln(5)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, "4. Spatial Grad-CAM++ Attribution Evidence", ln=True)
            pdf.image(tmp_img, x=15, w=70)
        finally:
            if os.path.exists(tmp_img):
                try:
                    os.remove(tmp_img)
                except OSError:
                    pass

    return bytes(pdf.output())

