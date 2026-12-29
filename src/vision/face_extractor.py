"""Face extraction, ROI localization, and facial dynamics module."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class FaceFrameData:
    """Structured biometric and spatial data extracted from a single frame."""
    frame_index: int
    timestamp_sec: float
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    face_crop: np.ndarray            # RGB cropped face (224x224)
    forehead_roi: np.ndarray         # RGB forehead skin patch for rPPG
    cheek_roi: np.ndarray            # RGB cheek skin patch for rPPG
    mouth_aperture_ratio: float      # Proxy for lip opening (0.0 - 1.0)
    eye_openness_ratio: float        # Proxy for blink detection (0.0 - 1.0)
    face_detected: bool = True       # True if Haar cascade found a face; False on center-crop fallback


@dataclass
class VideoFaceAnalysis:
    """Aggregated facial extraction results across a video or image."""
    frames: List[FaceFrameData] = field(default_factory=list)
    fps: float = 25.0
    total_frames: int = 0
    blink_count: int = 0
    blink_rate_per_min: float = 0.0
    mouth_open_series: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    face_detected_ratio: float = 1.0


class FaceExtractor:
    """Extracts aligned faces, skin ROIs (for rPPG), and lip/eye dynamics."""

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        if hasattr(cv2, "CascadeClassifier") and cascade_dir:
            self.face_cascade = cv2.CascadeClassifier(
                cascade_dir + "haarcascade_frontalface_default.xml"
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cascade_dir + "haarcascade_eye.xml"
            )
        else:
            self.face_cascade = None
            self.eye_cascade = None

    def _detect_primary_face(self, gray: np.ndarray) -> Tuple[int, int, int, int, bool]:
        """Detect the largest face in grayscale frame; fallback to center crop."""
        h, w = gray.shape[:2]
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48)
            )
            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                return int(x), int(y), int(fw), int(fh), True

        side = max(1, int(min(h, w) * 0.6))
        x = max(0, (w - side) // 2)
        y = max(0, (h - side) // 2)
        return x, y, side, side, False

    def _compute_mouth_aperture(self, face_gray: np.ndarray) -> float:
        """
        Estimate normalized mouth opening from the lower-third facial region
        using vertical gradient & dark cavity intensity ratio.
        """
        fh, fw = face_gray.shape[:2]
        mouth_roi = face_gray[int(fh * 0.62):int(fh * 0.88), int(fw * 0.28):int(fw * 0.72)]
        if mouth_roi.size == 0:
            return 0.0
        # Dark pixels inside mouth cavity relative to surrounding skin
        mean_val = float(np.mean(mouth_roi))
        dark_ratio = float(np.mean(mouth_roi < max(20.0, mean_val * 0.65)))
        # Vertical edge energy indicates lip separation
        sobel_y = cv2.Sobel(mouth_roi, cv2.CV_64F, 0, 1, ksize=3)
        edge_strength = float(np.mean(np.abs(sobel_y))) / 255.0
        return float(np.clip(dark_ratio * 1.5 + edge_strength * 0.8, 0.0, 1.0))

    def _compute_eye_openness(self, face_gray: np.ndarray) -> float:
        """Estimate eye openness using upper-half eye detection & contrast."""
        fh, fw = face_gray.shape[:2]
        upper_face = face_gray[int(fh * 0.18):int(fh * 0.52), int(fw * 0.12):int(fw * 0.88)]
        if upper_face.size == 0:
            return 0.5
        eyes = self.eye_cascade.detectMultiScale(
            upper_face, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12)
        )
        if len(eyes) >= 2:
            return 0.85
        elif len(eyes) == 1:
            return 0.55
        # Fallback intensity variance check
        std_val = float(np.std(upper_face)) / 64.0
        return float(np.clip(std_val, 0.1, 0.75))

    def extract_from_image(self, rgb_image: np.ndarray) -> FaceFrameData:
        """Extract face & ROIs from a single RGB image."""
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        x, y, fw, fh, detected = self._detect_primary_face(gray)
        face_rgb = rgb_image[y:y + fh, x:x + fw]
        if face_rgb.size == 0:
            face_rgb = rgb_image
        face_resized = cv2.resize(face_rgb, self.target_size, interpolation=cv2.INTER_AREA)
        face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)

        rh, rw = face_resized.shape[:2]
        forehead_roi = face_resized[int(rh * 0.08):int(rh * 0.24), int(rw * 0.30):int(rw * 0.70)]
        cheek_roi = face_resized[int(rh * 0.48):int(rh * 0.66), int(rw * 0.20):int(rw * 0.80)]

        mar = self._compute_mouth_aperture(face_gray)
        ear = self._compute_eye_openness(face_gray)

        return FaceFrameData(
            frame_index=0,
            timestamp_sec=0.0,
            bbox=(x, y, fw, fh),
            face_crop=face_resized,
            forehead_roi=forehead_roi,
            cheek_roi=cheek_roi,
            mouth_aperture_ratio=mar,
            eye_openness_ratio=ear,
            face_detected=detected,
        )

    def extract_from_video(
        self, video_path: str, max_frames: int = 120, sample_stride: int = 1
    ) -> VideoFaceAnalysis:
        """Extract face sequence and biometric time-series from a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        analysis = VideoFaceAnalysis(fps=float(fps), total_frames=total_frames)

        idx = 0
        extracted = 0
        while extracted < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if idx % sample_stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frame_data = self.extract_from_image(rgb)
                frame_data.frame_index = idx
                frame_data.timestamp_sec = idx / float(fps)
                analysis.frames.append(frame_data)
                analysis.mouth_open_series.append(frame_data.mouth_aperture_ratio)
                analysis.timestamps.append(frame_data.timestamp_sec)
                extracted += 1
            idx += 1

        cap.release()
        if analysis.frames:
            analysis.face_detected_ratio = float(
                sum(1 for f in analysis.frames if f.face_detected) / len(analysis.frames)
            )
        else:
            analysis.face_detected_ratio = 0.0

        # Count blink events (dips in eye openness below threshold)
        if len(analysis.frames) >= 3:
            ears = [f.eye_openness_ratio for f in analysis.frames]
            blinks = 0
            in_blink = False
            for val in ears:
                if val < 0.30 and not in_blink:
                    blinks += 1
                    in_blink = True
                elif val >= 0.35:
                    in_blink = False
            duration_min = max(1e-3, (analysis.timestamps[-1] - analysis.timestamps[0]) / 60.0)
            analysis.blink_count = blinks
            analysis.blink_rate_per_min = float(blinks / duration_min)

        return analysis

