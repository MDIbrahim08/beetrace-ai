"""2D-FFT & Azimuthal Average Frequency-Domain GAN/Diffusion Fingerprinting.

Generative models (StyleGAN, ProGAN, Diffusion, FaceSwap) rely on transposed
convolutions or upsampling layers that leave periodic high-frequency spectral
artifacts and anomalous radial energy decay in the Fourier domain.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class FrequencyAnalysisResult:
    """Frequency-domain spectral inspection output."""
    spectrum_image: np.ndarray          # Log-magnitude 2D-FFT visualization (H, W)
    radial_profile: np.ndarray          # 1D azimuthal average power profile
    high_freq_energy_ratio: float       # Ratio of high-freq energy vs total energy
    spectral_spike_score: float         # Periodic peak deviation from 1/f natural decay
    fake_probability: float             # Estimated manipulation probability [0, 1]
    explanation: str


class FrequencyAnalyzer:
    """Detects synthetic upsampling artifacts in the 2D Fourier domain."""

    def analyze_face(self, face_rgb: np.ndarray) -> FrequencyAnalysisResult:
        """Compute 2D-FFT log magnitude, azimuthal average, and anomaly score."""
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape

        # Apply 2D Hann window to suppress boundary leakage
        win_y = np.hanning(h)
        win_x = np.hanning(w)
        window2d = np.outer(win_y, win_x)
        gray_win = (gray - np.mean(gray)) * window2d

        fft2 = np.fft.fft2(gray_win)
        fft_shift = np.fft.fftshift(fft2)
        magnitude = np.abs(fft_shift) + 1e-8
        log_mag = np.log1p(magnitude)

        # Normalize spectrum image to [0, 255] uint8 for UI rendering
        norm_spec = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Compute 1D Azimuthal (radial) average power spectrum
        cy, cx = h // 2, w // 2
        y_idx, x_idx = np.indices((h, w))
        r = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2).astype(np.int32)
        max_r = min(cx, cy)

        radial_sum = np.bincount(r.ravel(), weights=log_mag.ravel())
        radial_count = np.bincount(r.ravel())
        radial_profile = radial_sum[:max_r] / np.maximum(radial_count[:max_r], 1)

        # Natural images follow smooth 1/f decay; GANs show spikes in high frequencies (>50% radius)
        mid_idx = int(max_r * 0.45)
        high_band = radial_profile[mid_idx:]
        low_band = radial_profile[2:mid_idx] if mid_idx > 4 else radial_profile[:mid_idx]

        total_energy = float(np.sum(radial_profile[1:]) + 1e-6)
        high_energy = float(np.sum(high_band))
        high_freq_ratio = high_energy / total_energy

        # Measure sharp localized spectral spikes (1D radial + 2D checkerboard peaks)
        if len(high_band) > 5:
            diff2 = np.abs(np.diff(high_band, n=2))
            radial_spike = float(np.max(diff2) / (np.median(diff2) + 1e-4))
        else:
            radial_spike = 0.0

        hf_2d = magnitude[r > max_r * 0.35]
        if hf_2d.size > 0:
            spike_2d = float(np.max(hf_2d) / (np.median(hf_2d) + 1e-5))
        else:
            spike_2d = 1.0

        spike_score = max(radial_spike, spike_2d)
        spike_norm = float(np.clip((radial_spike - 6.0) / 14.0, 0.0, 1.0))
        spike_2d_norm = float(np.clip((spike_2d - 16.0) / 14.0, 0.0, 1.0))
        combined_spike = max(spike_norm, spike_2d_norm)
        fake_prob = float(np.clip(0.80 * combined_spike + 0.20 * np.clip((high_freq_ratio - 0.35) * 2.0, 0.0, 1.0), 0.06, 0.97))

        if fake_prob >= 0.55:
            explanation = (
                f"Elevated high-frequency spectral energy ({high_freq_ratio:.2%}) and "
                f"periodic upsampling spikes (score {spike_score:.2f}) detected in 2D-FFT."
            )
        else:
            explanation = (
                f"Natural 1/f spectral roll-off observed (high-freq ratio {high_freq_ratio:.2%}, "
                f"spike score {spike_score:.2f}), consistent with camera sensor optics."
            )

        return FrequencyAnalysisResult(
            spectrum_image=norm_spec,
            radial_profile=radial_profile,
            high_freq_energy_ratio=high_freq_ratio,
            spectral_spike_score=spike_score,
            fake_probability=fake_prob,
            explanation=explanation,
        )

