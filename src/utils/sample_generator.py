"""Generates synthetic Authentic & Deepfake demo media (Image, Video, Audio)
with realistic biometric rPPG pulse, lip-audio sync, and FFT GAN artifacts
for immediate offline testing and live demonstration.
"""

import os
from typing import Tuple
import cv2
import numpy as np
from scipy.io import wavfile


def _draw_synthetic_face(
    size: int = 256,
    pulse_offset: float = 0.0,
    mouth_open: float = 0.2,
    blink: bool = False,
    is_deepfake: bool = False,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Render a clean stylized human face frame with controllable biometrics."""
    if rng is None:
        rng = np.random.default_rng(42)

    img = np.full((size, size, 3), (38, 44, 58), dtype=np.float32)

    # Skin tone with subtle physiological rPPG green-channel perfusion modulation
    skin_r = 212.0 + pulse_offset * 1.2
    skin_g = 172.0 + pulse_offset * 3.5  # Hemoglobin absorbs green strongest
    skin_b = 148.0 + pulse_offset * 0.8
    skin_color = (skin_b, skin_g, skin_r)  # BGR for cv2

    cx, cy = size // 2, size // 2
    cv2.ellipse(img, (cx, cy), (68, 88), 0, 0, 360, skin_color, -1)

    # Natural skin micro-texture
    noise = rng.normal(0, 2.2 if not is_deepfake else 0.4, (size, size, 3))
    img = np.clip(img + noise, 0, 255)

    # Eyes
    eye_y = cy - 22
    for ex in (cx - 26, cx + 26):
        if blink:
            cv2.line(img, (ex - 10, eye_y), (ex + 10, eye_y), (40, 30, 30), 2)
        else:
            cv2.ellipse(img, (ex, eye_y), (11, 6), 0, 0, 360, (245, 245, 245), -1)
            cv2.circle(img, (ex, eye_y), 4, (45, 35, 30), -1)

    # Nose
    cv2.line(img, (cx, cy - 10), (cx - 4, cy + 12), (140, 110, 95), 2)

    # Mouth (aperture driven by speech envelope)
    mouth_h = int(3 + mouth_open * 14)
    cv2.ellipse(img, (cx, cy + 36), (18, mouth_h), 0, 0, 360, (45, 25, 35), -1)
    cv2.ellipse(img, (cx, cy + 36), (19, mouth_h + 1), 0, 0, 360, (110, 60, 75), 2)

    if is_deepfake:
        # Inject GAN periodic 8x8 upsampling grid artifact + unnatural blending seam
        yy, xx = np.indices((size, size))
        grid = 5.5 * np.sin(2 * np.pi * xx / 4.0) * np.sin(2 * np.pi * yy / 4.0)
        img = np.clip(img + grid[:, :, None], 0, 255)
        # Sharp blending halo around face boundary
        cv2.ellipse(img, (cx, cy), (69, 89), 0, 0, 360, (190, 175, 165), 2)

    return img.astype(np.uint8)


def ensure_demo_samples(samples_dir: str) -> dict:
    """Create demo real & deepfake image, audio, and video samples if missing."""
    os.makedirs(samples_dir, exist_ok=True)
    paths = {
        "real_image": os.path.join(samples_dir, "authentic_sample.png"),
        "fake_image": os.path.join(samples_dir, "deepfake_sample.png"),
        "real_audio": os.path.join(samples_dir, "authentic_voice.wav"),
        "fake_audio": os.path.join(samples_dir, "cloned_voice.wav"),
        "real_video": os.path.join(samples_dir, "authentic_video.avi"),
        "fake_video": os.path.join(samples_dir, "deepfake_video.avi"),
    }

    rng = np.random.default_rng(2026)

    # 1. Images
    if not os.path.exists(paths["real_image"]):
        cv2.imwrite(paths["real_image"], _draw_synthetic_face(is_deepfake=False, rng=rng))
    if not os.path.exists(paths["fake_image"]):
        cv2.imwrite(paths["fake_image"], _draw_synthetic_face(is_deepfake=True, rng=rng))

    # 2. Audio (3.0 seconds @ 16 kHz)
    sr = 16000
    dur = 3.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    speech_env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.2 * t)

    if not os.path.exists(paths["real_audio"]):
        # Rich natural harmonics up to 7.2 kHz + natural prosody jitter
        f0 = 135.0 + 18.0 * np.sin(2 * np.pi * 1.4 * t) + rng.normal(0, 1.5, len(t))
        wave_real = np.zeros_like(t)
        for k in range(1, 25):
            wave_real += (1.0 / (k ** 1.1)) * np.sin(2 * np.pi * k * f0 * t)
        wave_real = wave_real * speech_env + rng.normal(0, 0.015, len(t))
        wave_real = np.int16(wave_real / (np.max(np.abs(wave_real)) + 1e-6) * 28000)
        wavfile.write(paths["real_audio"], sr, wave_real)

    if not os.path.exists(paths["fake_audio"]):
        # Vocoder-limited harmonics (<4 kHz) + robotic flat prosody
        f0_fake = 140.0
        wave_fake = np.zeros_like(t)
        for k in range(1, 10):
            wave_fake += (1.0 / (k ** 1.4)) * np.sin(2 * np.pi * k * f0_fake * t)
        wave_fake = wave_fake * 0.65
        wave_fake = np.int16(wave_fake / (np.max(np.abs(wave_fake)) + 1e-6) * 26000)
        wavfile.write(paths["fake_audio"], sr, wave_fake)

    # 3. Videos (75 frames @ 25 FPS = 3.0 seconds)
    fps = 25.0
    n_frames = 75
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")

    if not os.path.exists(paths["real_video"]):
        writer = cv2.VideoWriter(paths["real_video"], fourcc, fps, (256, 256))
        for i in range(n_frames):
            sec = i / fps
            # 72 BPM = 1.2 Hz biological cardiac pulse
            pulse = np.sin(2 * np.pi * 1.2 * sec)
            mouth = 0.4 + 0.45 * np.sin(2 * np.pi * 2.2 * sec)
            blink = (30 <= i <= 32)
            frame = _draw_synthetic_face(
                pulse_offset=float(pulse),
                mouth_open=float(np.clip(mouth, 0.05, 0.95)),
                blink=blink,
                is_deepfake=False,
                rng=rng,
            )
            writer.write(frame)
        writer.release()

    if not os.path.exists(paths["fake_video"]):
        writer = cv2.VideoWriter(paths["fake_video"], fourcc, fps, (256, 256))
        for i in range(n_frames):
            sec = i / fps
            # Missing/chaotic pulse + desynced mouth (phase-shifted by 1.3s) + no blinks
            pulse = rng.normal(0, 0.25)
            mouth = 0.4 + 0.45 * np.sin(2 * np.pi * 2.2 * (sec + 1.3))
            frame = _draw_synthetic_face(
                pulse_offset=float(pulse),
                mouth_open=float(np.clip(mouth, 0.05, 0.95)),
                blink=False,
                is_deepfake=True,
                rng=rng,
            )
            writer.write(frame)
        writer.release()

    return paths

