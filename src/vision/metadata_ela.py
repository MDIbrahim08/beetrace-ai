"""EXIF / XMP / C2PA Provenance Scanner and Error Level Analysis (ELA) Forensics."""

from dataclasses import dataclass
import io
from typing import Dict, List, Optional
import cv2
import numpy as np
from PIL import ExifTags, Image


@dataclass
class MetadataELAResult:
    """Structured provenance metadata and JPEG Error Level Analysis output."""
    ela_heatmap_rgb: np.ndarray
    ela_anomaly_score: float         # [0.0, 1.0] regional compression mismatch
    c2pa_present: bool
    camera_make_model: Optional[str]
    software_tag: Optional[str]
    ai_signature_hits: List[str]
    explanation: str


_AI_TOOL_SIGNATURES = (
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "midjourney",
    "dall-e",
    "dall·e",
    "imagen",
    "firefly",
    "elevenlabs",
    "faceswap",
    "deepfacelab",
    "photoshop",
    "trainedalgorithmicmedia",
    "digitalcapture",
)


def _scan_raw_provenance(file_path: str) -> Dict[str, object]:
    """Scan binary headers (XMP / JUMBF / C2PA) and PIL EXIF/PNG info without guessing."""
    c2pa_present = False
    ai_hits: List[str] = []
    camera_make_model: Optional[str] = None
    software_tag: Optional[str] = None

    try:
        with open(file_path, "rb") as f:
            head_bytes = f.read(262144)  # First 256 KB covers APP1/XMP/JUMBF/PNG chunks
        lower_blob = head_bytes.decode("latin-1", errors="ignore").lower()
        if "c2pa" in lower_blob or "jumb" in lower_blob or "digitalsourcetype" in lower_blob:
            c2pa_present = True
        for sig in _AI_TOOL_SIGNATURES:
            if sig in lower_blob and sig not in ai_hits:
                ai_hits.append(sig)
    except OSError:
        pass

    try:
        with Image.open(file_path) as pil_img:
            info = pil_img.info or {}
            for k, v in info.items():
                val_str = str(v)
                low = val_str.lower()
                if k.lower() in ("software", "parameters", "comment", "description"):
                    if not software_tag:
                        software_tag = f"{k}: {val_str[:80]}"
                for sig in _AI_TOOL_SIGNATURES:
                    if sig in low and sig not in ai_hits:
                        ai_hits.append(sig)

            exif = pil_img.getexif()
            if exif:
                make = None
                model = None
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if tag_name == "Make":
                        make = str(val).strip()
                    elif tag_name == "Model":
                        model = str(val).strip()
                    elif tag_name == "Software":
                        software_tag = str(val).strip()[:80]
                if make or model:
                    camera_make_model = " ".join(p for p in (make, model) if p)
    except Exception:
        pass

    return {
        "c2pa_present": c2pa_present,
        "camera_make_model": camera_make_model,
        "software_tag": software_tag,
        "ai_hits": ai_hits,
    }


def analyze_metadata_and_ela(file_path: str, rgb_image: Optional[np.ndarray] = None) -> MetadataELAResult:
    """Inspect file provenance metadata and compute Error Level Analysis (ELA) residuals."""
    prov = _scan_raw_provenance(file_path)

    if rgb_image is None or rgb_image.size == 0:
        empty_map = np.zeros((128, 128, 3), dtype=np.uint8)
        return MetadataELAResult(
            ela_heatmap_rgb=empty_map,
            ela_anomaly_score=0.0,
            c2pa_present=bool(prov["c2pa_present"]),
            camera_make_model=prov["camera_make_model"],
            software_tag=prov["software_tag"],
            ai_signature_hits=list(prov["ai_hits"]),
            explanation="Metadata scan completed (no RGB frame for ELA).",
        )

    # Compute Error Level Analysis via Q=90 JPEG re-compression residual
    pil_orig = Image.fromarray(rgb_image.astype(np.uint8))
    buf = io.BytesIO()
    pil_orig.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    pil_recomp = Image.open(buf).convert("RGB")

    diff = np.abs(np.asarray(pil_orig, dtype=np.float32) - np.asarray(pil_recomp, dtype=np.float32))
    # Amplify residuals for visual inspection and normalize
    ela_vis = np.clip(diff * 12.0, 0, 255).astype(np.uint8)
    ela_gray = np.mean(diff, axis=2)

    # Measure spatial variance across 4x4 grid blocks to spot localized splicing
    h, w = ela_gray.shape
    bh, bw = max(8, h // 4), max(8, w // 4)
    block_means = [
        float(np.mean(ela_gray[r:r + bh, c:c + bw]))
        for r in range(0, h - bh + 1, bh)
        for c in range(0, w - bw + 1, bw)
    ]
    if len(block_means) >= 4:
        spread = float(np.std(block_means) / (np.mean(block_means) + 1e-4))
    else:
        spread = 0.0
    ela_score = float(np.clip((spread - 0.25) / 0.85, 0.0, 1.0))

    notes = []
    if prov["c2pa_present"]:
        notes.append("C2PA/JUMBF Content Credentials marker present")
    else:
        notes.append("No C2PA Content Credentials found")
    if prov["camera_make_model"]:
        notes.append(f"Camera EXIF: {prov['camera_make_model']}")
    else:
        notes.append("No camera Maker/Model EXIF")
    if prov["software_tag"]:
        notes.append(f"Software tag: {prov['software_tag']}")
    if prov["ai_hits"]:
        notes.append(f"Generator/editor markers: {', '.join(prov['ai_hits'])}")
    notes.append(f"ELA block-mismatch score: {ela_score*100:.1f}%")

    return MetadataELAResult(
        ela_heatmap_rgb=ela_vis,
        ela_anomaly_score=ela_score,
        c2pa_present=bool(prov["c2pa_present"]),
        camera_make_model=prov["camera_make_model"],
        software_tag=prov["software_tag"],
        ai_signature_hits=list(prov["ai_hits"]),
        explanation=" | ".join(notes),
    )

