"""Cross-Modal Audio-Visual Desynchronization (Lip-Phoneme Coherence).

Detects dubbed or voice-cloned video deepfakes by cross-correlating the
visual Mouth Aperture Ratio (MAR) time-series with the acoustic RMS speech
envelope sampled at video frame timestamps.
"""

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class AVSyncResult:
    """Cross-modal audio-visual synchronization analysis."""
    sync_correlation: float       # Peak normalized cross-correlation [-1, 1]
    estimated_lag_ms: float       # Audio-visual offset in milliseconds
    fake_probability: float       # High when correlation is low or lag > 120ms
    mouth_envelope: np.ndarray    # Normalized visual lip opening curve
    audio_envelope: np.ndarray    # Normalized acoustic speech energy curve
    explanation: str


class AVSyncAnalyzer:
    """Measures temporal coherence between spoken audio and lip movement."""

    def analyze(
        self,
        mouth_open_series: List[float],
        timestamps: List[float],
        waveform: np.ndarray,
        sr: int = 16000,
    ) -> AVSyncResult:
        """Cross-correlate visual mouth aperture with frame-aligned audio RMS energy."""
        n_frames = len(mouth_open_series)
        if n_frames < 10 or waveform is None or len(waveform) < sr * 0.3:
            return AVSyncResult(
                sync_correlation=0.5,
                estimated_lag_ms=0.0,
                fake_probability=0.5,
                mouth_envelope=np.zeros(max(1, n_frames)),
                audio_envelope=np.zeros(max(1, n_frames)),
                explanation="Insufficient audio/video length for cross-modal lip-sync verification.",
            )

        mouth = np.asarray(mouth_open_series, dtype=np.float32)
        # Compute acoustic RMS energy centered around each video frame timestamp
        win_half = int(0.03 * sr)  # 60ms window
        audio_env = np.zeros(n_frames, dtype=np.float32)
        for i, t in enumerate(timestamps):
            center = int(t * sr)
            start = max(0, center - win_half)
            end = min(len(waveform), center + win_half)
            if end > start:
                audio_env[i] = float(np.sqrt(np.mean(waveform[start:end] ** 2)))

        # Zero-mean unit-variance normalization
        m_norm = (mouth - np.mean(mouth)) / (np.std(mouth) + 1e-6)
        a_norm = (audio_env - np.mean(audio_env)) / (np.std(audio_env) + 1e-6)

        # Cross-correlate across +/- 8 frames
        max_lag = min(8, n_frames // 3)
        lags = range(-max_lag, max_lag + 1)
        corrs = []
        for lag in lags:
            if lag < 0:
                c = float(np.mean(m_norm[-lag:] * a_norm[: n_frames + lag]))
            elif lag > 0:
                c = float(np.mean(m_norm[: n_frames - lag] * a_norm[lag:]))
            else:
                c = float(np.mean(m_norm * a_norm))
            corrs.append(c)

        best_idx = int(np.argmax(corrs))
        best_corr = float(corrs[best_idx])
        best_lag_frames = list(lags)[best_idx]

        dt = (timestamps[-1] - timestamps[0]) / max(1, n_frames - 1)
        lag_ms = float(best_lag_frames * dt * 1000.0)

        # Authentic synced speech has high correlation (>0.45) and near-zero lag (<100ms)
        corr_penalty = float(np.clip((0.55 - best_corr) / 0.65, 0.0, 1.0))
        lag_penalty = float(np.clip(abs(lag_ms) / 220.0, 0.0, 1.0))
        fake_prob = float(np.clip(0.65 * corr_penalty + 0.35 * lag_penalty, 0.05, 0.96))

        if fake_prob >= 0.55:
            explanation = (
                f"Audio-visual desynchronization detected (cross-correlation={best_corr:.2f}, "
                f"estimated lip-audio lag={lag_ms:+.0f} ms)."
            )
        else:
            explanation = (
                f"Phoneme-viseme alignment verified (cross-correlation={best_corr:.2f}, "
                f"lag={lag_ms:+.0f} ms)."
            )

        return AVSyncResult(
            sync_correlation=best_corr,
            estimated_lag_ms=lag_ms,
            fake_probability=fake_prob,
            mouth_envelope=m_norm,
            audio_envelope=a_norm,
            explanation=explanation,
        )

