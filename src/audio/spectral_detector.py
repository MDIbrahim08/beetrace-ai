"""Synthetic Voice & Audio Deepfake Detector (Spectral & Prosodic Forensics)."""

from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class AudioPrediction:
    """Audio deepfake detection output."""
    fake_probability: float
    high_freq_cutoff_ratio: float     # Vocoder high-frequency energy deficit
    spectral_flatness_mean: float     # Buzziness / metallic vocoder artifacts
    pitch_jitter_score: float         # Unnatural prosody / F0 smoothness
    spectrogram_db: np.ndarray        # 2D STFT log-power spectrogram for UI plot
    explanation: str


class SpectralAudioDetector:
    """Detects AI-generated speech (TTS / Voice Cloning) via spectral forensics."""

    def analyze(self, waveform: np.ndarray, sr: int = 16000) -> AudioPrediction:
        """Analyze waveform for vocoder artifacts, spectral roll-off, and prosody."""
        if waveform is None or len(waveform) < int(sr * 0.2):
            return AudioPrediction(
                fake_probability=0.5,
                high_freq_cutoff_ratio=0.0,
                spectral_flatness_mean=0.0,
                pitch_jitter_score=0.0,
                spectrogram_db=np.zeros((64, 32), dtype=np.float32),
                explanation="Audio stream missing or too short (<0.2s) for spectral forensics.",
            )

        # Compute STFT spectrogram
        nperseg = min(512, len(waveform))
        freqs, times, zxx = signal.stft(waveform, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(zxx) + 1e-8
        spec_db = 20.0 * np.log10(mag)

        # 1. High-frequency vocoder cutoff (neural vocoders often roll off >5.5 kHz)
        low_mask = (freqs >= 300) & (freqs <= 3500)
        high_mask = freqs >= 5500
        low_energy = float(np.mean(mag[low_mask, :])) if np.any(low_mask) else 1e-5
        high_energy = float(np.mean(mag[high_mask, :])) if np.any(high_mask) else 0.0
        hf_ratio = high_energy / (low_energy + 1e-6)
        hf_deficit = float(np.clip((0.18 - hf_ratio) / 0.18, 0.0, 1.0))

        # 2. Spectral flatness (geometric mean / arithmetic mean per frame)
        geo_mean = np.exp(np.mean(np.log(mag + 1e-8), axis=0))
        arith_mean = np.mean(mag, axis=0) + 1e-8
        flatness = float(np.mean(geo_mean / arith_mean))

        # 3. Frame-to-frame spectral flux / unnatural prosodic smoothness
        flux = np.sqrt(np.mean(np.diff(mag, axis=1) ** 2, axis=0))
        rel_flux = float(np.mean(flux) / (np.mean(mag) + 1e-6))
        flux_cv = float(np.std(flux) / (np.mean(flux) + 1e-6)) if np.mean(flux) > 1e-4 else 0.0
        # Overly static envelope (low relative flux) or robotic uniformity indicates synthetic TTS
        static_anomaly = float(np.clip((0.12 - rel_flux) / 0.10, 0.0, 1.0))
        prosody_anomaly = max(static_anomaly, float(np.clip((0.55 - flux_cv) / 0.50, 0.0, 1.0)) if rel_flux < 0.20 else 0.0)

        # 4. Over-tonal / missing natural breathiness (vocoders often lack organic aspiration noise)
        tonality_anomaly = float(np.clip((0.06 - flatness) / 0.06, 0.0, 1.0))

        fake_prob = float(
            np.clip(0.50 * hf_deficit + 0.30 * prosody_anomaly + 0.20 * tonality_anomaly, 0.05, 0.97)
        )

        if fake_prob >= 0.55:
            explanation = (
                f"Synthetic speech indicators detected: high-frequency vocoder roll-off "
                f"(HF ratio {hf_ratio:.3f}), spectral flatness {flatness:.3f}, "
                f"and uniform prosodic flux (CV {flux_cv:.2f})."
            )
        else:
            explanation = (
                f"Natural human vocal harmonics preserved (HF ratio {hf_ratio:.3f}, "
                f"natural prosodic variation CV {flux_cv:.2f})."
            )

        return AudioPrediction(
            fake_probability=fake_prob,
            high_freq_cutoff_ratio=hf_ratio,
            spectral_flatness_mean=flatness,
            pitch_jitter_score=flux_cv,
            spectrogram_db=spec_db,
            explanation=explanation,
        )

