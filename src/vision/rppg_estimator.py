"""Biological 'Pulse of Life' Verification via Remote Photoplethysmography (rPPG).

Implements Chrominance-based rPPG (De Haan & Jeanne, 2013) to extract subtle
sub-dermal blood volume pulse (BVP) waveforms from facial skin ROIs across video
frames. Authentic human faces exhibit a coherent cardiac peak in [0.75, 2.5] Hz
(45 - 150 BPM), whereas AI-synthesized faces fail to maintain physiological
perfusion consistency.
"""

from dataclasses import dataclass
from typing import List
import numpy as np
from scipy import signal


@dataclass
class RPPGResult:
    """Biometric pulse analysis output."""
    estimated_bpm: float
    pulse_snr_db: float
    liveness_score: float         # 0.0 (synthetic/no pulse) to 1.0 (strong biological pulse)
    fake_probability: float       # 1.0 - liveness_score
    bvp_waveform: np.ndarray      # Filtered time-domain BVP signal
    freqs_hz: np.ndarray          # Frequency axis (Hz)
    power_spectrum: np.ndarray    # FFT power spectrum
    explanation: str


class RPPGEstimator:
    """Extracts cardiac pulse signals from forehead and cheek facial ROIs."""

    def __init__(self, min_hz: float = 0.75, max_hz: float = 2.5):
        self.min_hz = min_hz  # 45 BPM
        self.max_hz = max_hz  # 150 BPM

    def analyze_sequence(
        self,
        forehead_rois: List[np.ndarray],
        cheek_rois: List[np.ndarray],
        fps: float = 25.0,
    ) -> RPPGResult:
        """Compute BVP waveform, dominant heart rate, and biological liveness score."""
        n_frames = len(forehead_rois)
        if n_frames < 15 or fps <= 1.0:
            return RPPGResult(
                estimated_bpm=0.0,
                pulse_snr_db=-10.0,
                liveness_score=0.5,
                fake_probability=0.5,
                bvp_waveform=np.zeros(max(1, n_frames)),
                freqs_hz=np.array([0.0]),
                power_spectrum=np.array([0.0]),
                explanation="Insufficient frames (<15) for physiological rPPG pulse estimation.",
            )

        # Average RGB spatially across forehead + cheek skin patches per frame
        rgb_means = []
        for fh, ck in zip(forehead_rois, cheek_rois):
            fh_mean = np.mean(fh.reshape(-1, 3), axis=0) if fh.size > 0 else np.zeros(3)
            ck_mean = np.mean(ck.reshape(-1, 3), axis=0) if ck.size > 0 else np.zeros(3)
            rgb_means.append(0.5 * fh_mean + 0.5 * ck_mean)

        rgb_ts = np.asarray(rgb_means, dtype=np.float64)  # (T, 3)

        # Normalize each channel by temporal mean to remove illumination DC offset
        eps = 1e-6
        mean_rgb = np.mean(rgb_ts, axis=0, keepdims=True) + eps
        norm_rgb = rgb_ts / mean_rgb

        r = norm_rgb[:, 0]
        g = norm_rgb[:, 1]
        b = norm_rgb[:, 2]

        # CHROM projection: X = 3R - 2G, Y = 1.5R + G - 1.5B
        x_sig = 3.0 * r - 2.0 * g
        y_sig = 1.5 * r + g - 1.5 * b

        # Bandpass filter (0.75 - 2.5 Hz) using Butterworth filter
        nyq = 0.5 * fps
        low = max(0.01, self.min_hz / nyq)
        high = min(0.95, self.max_hz / nyq)
        if low >= high:
            low, high = 0.05, 0.90

        b_coef, a_coef = signal.butter(3, [low, high], btype="band")
        padlen = min(len(x_sig) - 1, 9)
        x_filt = signal.filtfilt(b_coef, a_coef, x_sig, padlen=padlen)
        y_filt = signal.filtfilt(b_coef, a_coef, y_sig, padlen=padlen)

        alpha = np.std(x_filt) / (np.std(y_filt) + eps)
        bvp = x_filt - alpha * y_filt

        # Zero-pad FFT for smooth spectral resolution
        n_fft = max(256, 2 ** int(np.ceil(np.log2(len(bvp) * 4))))
        windowed = bvp * np.hanning(len(bvp))
        fft_vals = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)

        # Evaluate cardiac band [0.75, 2.5] Hz
        band_mask = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        if not np.any(band_mask):
            return RPPGResult(
                estimated_bpm=0.0,
                pulse_snr_db=-10.0,
                liveness_score=0.5,
                fake_probability=0.5,
                bvp_waveform=bvp,
                freqs_hz=freqs,
                power_spectrum=fft_vals,
                explanation="Sampling rate too low for cardiac frequency band.",
            )

        band_power = fft_vals[band_mask]
        band_freqs = freqs[band_mask]
        peak_idx = int(np.argmax(band_power))
        peak_freq = float(band_freqs[peak_idx])
        peak_power = float(band_power[peak_idx])
        bpm = peak_freq * 60.0

        # Signal-to-Noise Ratio: peak neighborhood (+/- 0.15 Hz) vs rest of cardiac band
        signal_mask = np.abs(band_freqs - peak_freq) <= 0.15
        sig_energy = float(np.sum(band_power[signal_mask]))
        noise_energy = float(np.sum(band_power[~signal_mask])) + eps
        snr_db = 10.0 * np.log10(sig_energy / noise_energy + eps)

        # Map SNR (typically -4 dB for synthetic noise to +6 dB for clean human pulse)
        # into [0, 1] biological liveness probability
        liveness = float(np.clip((snr_db + 2.5) / 7.5, 0.05, 0.98))
        fake_prob = 1.0 - liveness

        if liveness >= 0.60:
            explanation = (
                f"Coherent biological cardiac pulse detected at {bpm:.1f} BPM "
                f"(rPPG SNR: {snr_db:.2f} dB), consistent with live human perfusion."
            )
        else:
            explanation = (
                f"Weak or erratic physiological pulse (peak {bpm:.1f} BPM, "
                f"SNR: {snr_db:.2f} dB). Absence of stable sub-dermal blood perfusion "
                f"indicates synthetic frame generation."
            )

        return RPPGResult(
            estimated_bpm=bpm,
            pulse_snr_db=float(snr_db),
            liveness_score=liveness,
            fake_probability=fake_prob,
            bvp_waveform=bvp,
            freqs_hz=freqs,
            power_spectrum=fft_vals,
            explanation=explanation,
        )

