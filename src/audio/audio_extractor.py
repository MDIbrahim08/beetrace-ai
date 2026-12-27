"""Audio extraction and resampling utilities for video and audio files."""

import os
import subprocess
import tempfile
from typing import Optional, Tuple
import numpy as np
from scipy.io import wavfile
from scipy import signal

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


class AudioExtractor:
    """Extracts mono 16kHz audio waveforms from audio or video containers."""

    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr

    def load_audio(self, file_path: str) -> Tuple[Optional[np.ndarray], int]:
        """Return (mono float32 waveform in [-1, 1], sample_rate) or (None, target_sr)."""
        ext = os.path.splitext(file_path)[1].lower()

        # Direct WAV loading via scipy (fast, zero external deps)
        if ext == ".wav":
            try:
                sr, data = wavfile.read(file_path)
                waveform = self._to_mono_float(data)
                if sr != self.target_sr:
                    num_samples = int(len(waveform) * self.target_sr / sr)
                    waveform = signal.resample(waveform, max(1, num_samples))
                return waveform.astype(np.float32), self.target_sr
            except Exception:
                pass

        # Librosa fallback for MP3/FLAC/OGG
        if LIBROSA_AVAILABLE and ext in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            try:
                y, sr = librosa.load(file_path, sr=self.target_sr, mono=True)
                return y.astype(np.float32), self.target_sr
            except Exception:
                pass

        # Video container extraction via ffmpeg if available on PATH
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
            try:
                cmd = [
                    "ffmpeg", "-y", "-i", file_path,
                    "-vn", "-acodec", "pcm_s16le",
                    "-ar", str(self.target_sr), "-ac", "1", tmp_wav
                ]
                proc = subprocess.run(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15
                )
                if proc.returncode == 0 and os.path.exists(tmp_wav):
                    sr, data = wavfile.read(tmp_wav)
                    return self._to_mono_float(data), sr
            except Exception:
                pass
            finally:
                if os.path.exists(tmp_wav):
                    try:
                        os.remove(tmp_wav)
                    except OSError:
                        pass

        return None, self.target_sr

    @staticmethod
    def _to_mono_float(data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if np.issubdtype(arr.dtype, np.integer):
            max_val = float(np.iinfo(arr.dtype).max)
            arr = arr.astype(np.float32) / max_val
        else:
            arr = arr.astype(np.float32)
        peak = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
        if peak > 1.0:
            arr = arr / peak
        return arr

